"""Pure-torch Gaussian-splat localization rendering.

Replaces `fastpsf.GaussianPSFMethods.Draw` (and the wrapper in
`smlmtorch.smlm.dataset.Dataset.render`) with a pure-pytorch
implementation. Each localization is rendered as a 2D isotropic Gaussian,
integrated *exactly* over each output pixel via the error function:

    pixel(i, j) += A * 0.25 * (erf(x_high) - erf(x_low)) * (erf(y_high) - erf(y_low))

where x_low/high = (i - x0)/(σ√2) and (i + 1 - x0)/(σ√2). This is the same
formulation fastpsf uses, just vectorized in torch.

Out-of-frame spots, partial overlap with image borders, per-spot σ, and
per-spot intensities are all supported. Spots are processed in chunks so
peak memory stays bounded for large N.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor


_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _as_float_tensor(x, *, device, dtype) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def render(
    positions,
    imgshape,
    *,
    zoom: float = 1.0,
    sigma=1.0,
    intensities=None,
    footprint_radius: float = 4.0,
    chunk_size: int = 200_000,
    device: Optional[str | torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Render localizations as exact integrated Gaussian splats into an image.

    Args:
        positions: (N, 2) localizations in *input* pixel units, [x, y].
        imgshape: (H, W) image shape in input pixel units.
        zoom: super-resolution factor (>= 1). Output shape is
            (H*zoom, W*zoom). Sub-pixel positions are preserved.
        sigma: scalar or (N,) Gaussian σ in *input* pixel units.
        intensities: scalar or (N,) per-spot photon counts. Default 1.
        footprint_radius: integration extent in σ. Pixels beyond this
            are not touched (their contribution is < 1e-4 of peak at r=4σ).
        chunk_size: max spots per chunk; the actual chunk size is reduced
            adaptively if the per-spot footprint is large.
        device, dtype: where / how to compute. Defaults follow `positions`
            if it's already a tensor; otherwise CUDA-if-available / float32.

    Returns: (H_out, W_out) float tensor on `device`.
    """
    if isinstance(positions, Tensor):
        if device is None:
            device = positions.device
        positions = positions.to(device=device, dtype=dtype)
    else:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        positions = _as_float_tensor(positions, device=device, dtype=dtype)

    if positions.dim() != 2 or positions.shape[1] != 2:
        raise ValueError(
            f"render expects positions of shape (N, 2); got {tuple(positions.shape)}"
        )

    N = positions.shape[0]
    H, W = int(imgshape[0]), int(imgshape[1])
    H_out = int(round(H * zoom))
    W_out = int(round(W * zoom))

    if N == 0:
        return torch.zeros(H_out, W_out, device=device, dtype=dtype)

    # All math is done in OUTPUT pixel units.
    pos = positions * float(zoom)  # (N, 2)

    if torch.is_tensor(sigma):
        sigma_t = sigma.to(device=device, dtype=dtype) * float(zoom)
    else:
        sigma_t = torch.full((N,), float(sigma) * float(zoom), device=device, dtype=dtype)
    if sigma_t.dim() == 0:
        sigma_t = sigma_t.expand(N)
    if sigma_t.shape != (N,):
        raise ValueError(f"sigma must be scalar or (N,); got {tuple(sigma_t.shape)}")

    if intensities is None:
        amp = torch.ones(N, device=device, dtype=dtype)
    else:
        amp = _as_float_tensor(intensities, device=device, dtype=dtype)
        if amp.dim() == 0:
            amp = amp.expand(N)
        if amp.shape != (N,):
            raise ValueError(f"intensities must be scalar or (N,); got {tuple(amp.shape)}")

    # Per-image footprint half-width in OUTPUT pixels (scalar, used for
    # uniform per-chunk allocation). Actual gaussian uses per-spot σ.
    sigma_max = float(sigma_t.max().item())
    K = max(1, int(math.ceil(footprint_radius * sigma_max)))

    # Adaptive chunking: keep peak (chunk * (2K+1)^2 * 4B) under ~256 MB.
    fp = (2 * K + 1) ** 2
    bytes_per_spot = fp * 4 * 4  # Wx, Wy, weights, idx (rough)
    max_bytes = 256 * 1024 * 1024
    adaptive_cap = max(1, max_bytes // bytes_per_spot)
    chunk = min(chunk_size, adaptive_cap, N)

    img = torch.zeros(H_out * W_out, device=device, dtype=dtype)
    offsets = torch.arange(-K, K + 1, device=device)  # (2K+1,)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        cx = pos[s:e, 0]
        cy = pos[s:e, 1]
        sig = sigma_t[s:e]
        a = amp[s:e]
        M = e - s

        cx_floor = cx.floor().to(torch.int64)
        cy_floor = cy.floor().to(torch.int64)

        px = cx_floor[:, None] + offsets[None, :]  # (M, 2K+1)
        py = cy_floor[:, None] + offsets[None, :]  # (M, 2K+1)

        # 1D pixel-integrated weights via erf
        inv = (1.0 / (sig * math.sqrt(2.0)))[:, None]  # (M, 1)
        Wx = 0.5 * (
            torch.erf((px + 1 - cx[:, None]) * inv)
            - torch.erf((px - cx[:, None]) * inv)
        )  # (M, 2K+1)
        Wy = 0.5 * (
            torch.erf((py + 1 - cy[:, None]) * inv)
            - torch.erf((py - cy[:, None]) * inv)
        )

        # Outer product per spot, scaled by intensity:
        weights = a[:, None, None] * Wy[:, :, None] * Wx[:, None, :]  # (M, 2K+1, 2K+1)

        px_grid = px[:, None, :].expand(M, 2 * K + 1, -1)
        py_grid = py[:, :, None].expand(M, -1, 2 * K + 1)

        in_bounds = (px_grid >= 0) & (px_grid < W_out) & (py_grid >= 0) & (py_grid < H_out)

        flat_idx = py_grid * W_out + px_grid
        # Replace OOB indices with 0 and zero their weight so scatter_add is safe.
        flat_idx = torch.where(in_bounds, flat_idx, torch.zeros_like(flat_idx))
        weights = torch.where(in_bounds, weights, torch.zeros_like(weights))

        img.scatter_add_(0, flat_idx.reshape(-1), weights.reshape(-1))

    return img.view(H_out, W_out)


def render_figure(
    positions,
    imgshape,
    *,
    zoom: float = 1.0,
    sigma=1.0,
    intensities=None,
    pixelsize: Optional[float] = None,
    scalebar_nm: Optional[float] = 1000.0,
    scalebar_color: str = "white",
    scalebar_fontsize: int = 14,
    cmap: str = "inferno",
    title: Optional[str] = None,
    ax=None,
    clipmax: float = 1.0,
    clip_percentile: Optional[float] = None,
    transpose: bool = False,
    **render_kwargs,
):
    """Render localizations and draw them with matplotlib + a scalebar.

    Mirrors `smlmtorch.smlm.dataset.Dataset.renderFigure`, but the actual
    splatting is done by `render()` (pure torch, no fastpsf).

    Args:
        positions, imgshape, zoom, sigma, intensities, render_kwargs:
            forwarded to `render()`.
        pixelsize: nm/pixel (input units), required if `scalebar_nm` is set.
        scalebar_nm: scalebar length in nanometers; pass None to suppress.
        clipmax: fraction of max intensity to clip to (0..1].
        clip_percentile: alternative to clipmax — clip to this percentile of
            the rendered image (e.g. 99.5).
        transpose: render with axes swapped (matches fastpsf option).
        ax: matplotlib axes; one is created if None.

    Returns: the matplotlib Axes used for the image.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    img = render(
        positions, imgshape, zoom=zoom, sigma=sigma, intensities=intensities, **render_kwargs
    )
    if transpose:
        img = img.t()

    img_np = img.detach().cpu().numpy()

    if clip_percentile is not None:
        cap = float(np.percentile(img_np, clip_percentile))
    else:
        cap = float(img_np.max()) * float(clipmax)
    img_np = np.minimum(img_np, cap) if cap > 0 else img_np

    if ax is None:
        _, ax = plt.subplots()

    ax.imshow(img_np, cmap=cmap)

    if scalebar_nm is not None:
        if pixelsize is None:
            raise ValueError("scalebar_nm requires pixelsize (nm/pixel)")
        # imgshape[1] is the *input* width in pixels; the output image is wider
        # by `zoom`, but the scalebar is expressed as a fraction of the axes,
        # so the input-units width is what we want.
        scalebar_frac = float(scalebar_nm) / (imgshape[1] * float(pixelsize))
        ax.add_patch(
            Rectangle(
                xy=(0.05, 0.05),
                width=scalebar_frac,
                height=0.03,
                transform=ax.transAxes,
                color=scalebar_color,
            )
        )
        ax.text(
            0.05, 0.08, f"{int(scalebar_nm)} nm",
            transform=ax.transAxes, color=scalebar_color,
            va="bottom", fontsize=scalebar_fontsize,
        )

    ax.axis("off")
    if title is not None:
        ax.set_title(title)

    return ax
