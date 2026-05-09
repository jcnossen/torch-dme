"""Catmull-Rom spline drift representation.

The 1D Catmull-Rom spline (`CatmullRomSpline1D`, `_eval_spline_1d`) is extracted
from pytweezer/utils/splines.py (Copyright Jelmer Cnossen 2021/2022) — same
basis-matrix formulation, trimmed to just the catmull-rom 1D path needed here.

Mathematically equivalent to the C++ DME reference at
jcnossen/drift-estimation `DriftEstimation.cu` (`CatmullRomSplineWeights`,
`ComputeDriftPerFrame`, `InitializeDriftState`).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn.parameter import Parameter


def _build_catmull_rom_basis() -> np.ndarray:
    """Build the 4x4 basis matrix A such that, for c = [s^0, s^1, s^2, s^3],
    `c @ A` gives the four Catmull-Rom basis weights at fractional position s.
    """
    hermite = np.array(
        [
            [2, -2, 1, 1],
            [-3, 3, -2, -1],
            [0, 0, 1, 0],
            [1, 0, 0, 0],
        ]
    )
    catmull_rom = np.array(
        [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [-0.5, 0, 0.5, 0],
            [0, -0.5, 0, 0.5],
        ]
    )
    return ((hermite @ catmull_rom)[::-1]).copy()


_CATMULL_ROM_BASIS = _build_catmull_rom_basis()


def _basis_like(ref: Tensor) -> Tensor:
    return torch.as_tensor(_CATMULL_ROM_BASIS, device=ref.device, dtype=ref.dtype)


def _eval_spline_1d(coord: Tensor, knots: Tensor, basis: Tensor) -> Tensor:
    """Evaluate a 1D Catmull-Rom spline at `coord` (in knot-index units).

    Args:
        coord: (N,) — fractional knot-index positions, e.g. `frame / frames_per_bin`.
        knots: (B, D) — control points.
        basis: (4, 4) — Catmull-Rom basis matrix from `_build_catmull_rom_basis`.

    Returns: (N, D)

    Mirrors `Spline1D.forward` from pytweezer.utils.splines.
    """
    idx = coord.to(torch.int64)
    s = (coord - idx).clip(0.0, 1.0).to(knots.dtype)
    idx = idx - 1  # catmull-rom: knots[bin-1 .. bin+2]
    offsets = torch.arange(4, device=coord.device)
    knot_idx = (idx[:, None] + offsets[None, :]).clip(0, knots.shape[0] - 1)  # (N, 4)
    powers = torch.arange(4, device=coord.device, dtype=knots.dtype)
    c = s[:, None] ** powers[None, :]  # (N, 4)
    weights = c @ basis  # (N, 4)
    return (knots[knot_idx] * weights[:, :, None]).sum(dim=1)


def catmull_rom_weights(t: Tensor) -> Tensor:
    """Catmull-Rom basis weights at fractional position t. Output shape (..., 4)."""
    flat = t.reshape(-1).to(torch.float64 if t.dtype == torch.float64 else torch.float32)
    powers = torch.arange(4, device=t.device, dtype=flat.dtype)
    c = flat[:, None] ** powers[None, :]
    basis = torch.as_tensor(_CATMULL_ROM_BASIS, device=t.device, dtype=flat.dtype)
    w = c @ basis  # (N, 4)
    return w.reshape(*t.shape, 4)


def num_bins(num_frames: int, frames_per_bin: int) -> int:
    """Number of spline knots given total frames and frames-per-bin."""
    return (num_frames + frames_per_bin - 1) // frames_per_bin


def init_state_from_per_frame(per_frame: Tensor, frames_per_bin: int) -> Tensor:
    """Initialize spline knots as bin-windowed means of a per-frame drift array.

    Parity with C++ `SplineBasedMinEntropyDriftEstimator::InitializeDriftState`
    (DriftEstimation.cu:445-462), including the divisor being `end - start`
    (one less than the number of summed terms — the C++ has an off-by-one we
    intentionally preserve for parity).
    """
    if per_frame.dim() != 2:
        raise ValueError(f"per_frame must be (F, D); got {tuple(per_frame.shape)}")
    F, D = per_frame.shape
    B = num_bins(F, frames_per_bin)
    half = frames_per_bin // 2

    bin_idx = torch.arange(B, device=per_frame.device)
    raw_start = bin_idx * frames_per_bin - half
    end = (raw_start + frames_per_bin).clamp(max=F - 1)
    start = raw_start.clamp(min=0)

    cum = torch.zeros(F + 1, D, device=per_frame.device, dtype=per_frame.dtype)
    cum[1:] = per_frame.cumsum(0)
    window_sum = cum[end + 1] - cum[start]  # inclusive sum [start..end]
    divisor = (end - start).to(per_frame.dtype).clamp(min=1).unsqueeze(1)
    return window_sum / divisor


def evaluate(state: Tensor, num_frames: int, frames_per_bin: int) -> Tensor:
    """Evaluate the drift spline at every frame index 0..num_frames-1.

    Returns (num_frames, D). Differentiable w.r.t. `state`.
    """
    if state.dim() != 2:
        raise ValueError(f"state must be (B, D); got {tuple(state.shape)}")
    f = torch.arange(num_frames, device=state.device, dtype=state.dtype)
    coord = f / float(frames_per_bin)
    return _eval_spline_1d(coord, state, _basis_like(state))


class CatmullRomSpline1D(torch.nn.Module):
    """1D Catmull-Rom spline mapping a 1D coordinate to an N-d output.

    Knots are
    stored as an `nn.Parameter` of shape (B, D); `forward(coord)` evaluates
    at fractional knot-index positions.
    """

    def __init__(self, knots, *, device=None, dtype=torch.float32):
        super().__init__()
        if not isinstance(knots, Tensor):
            knots = torch.as_tensor(knots, dtype=dtype, device=device)
        else:
            knots = knots.to(dtype=dtype, device=device)
        if knots.dim() != 2:
            raise ValueError(f"knots must be (B, D); got {tuple(knots.shape)}")
        self.knots = Parameter(knots)
        self.register_buffer(
            "spline_basis", torch.as_tensor(_CATMULL_ROM_BASIS, dtype=dtype)
        )

    def forward(self, coord: Tensor) -> Tensor:
        return _eval_spline_1d(coord, self.knots, self.spline_basis)


class CatmullRomDriftSpline(CatmullRomSpline1D):
    """Drift spline: maps frame index → D-dim drift vector.

    Thin wrapper over `CatmullRomSpline1D` that knows about
    `num_frames` / `frames_per_bin` and exposes `forward()` (no args) to
    return drift at every frame.
    """

    def __init__(
        self,
        num_frames: int,
        frames_per_bin: int,
        ndims: int,
        *,
        device=None,
        dtype=torch.float32,
    ):
        B = num_bins(num_frames, frames_per_bin)
        super().__init__(torch.zeros(B, int(ndims)), device=device, dtype=dtype)
        self.num_frames = int(num_frames)
        self.frames_per_bin = int(frames_per_bin)
        self.ndims = int(ndims)

    @property
    def state(self) -> Parameter:
        """Alias for `knots` — matches the C++ reference's terminology."""
        return self.knots

    @property
    def num_knots(self) -> int:
        return self.knots.shape[0]

    def initialize_from_per_frame(self, per_frame: Tensor) -> None:
        """Set knots from a per-frame drift estimate (e.g. from RCC)."""
        if per_frame.shape != (self.num_frames, self.ndims):
            raise ValueError(
                f"per_frame must be ({self.num_frames}, {self.ndims}); "
                f"got {tuple(per_frame.shape)}"
            )
        with torch.no_grad():
            init = init_state_from_per_frame(
                per_frame.to(self.knots.device, self.knots.dtype),
                self.frames_per_bin,
            )
            self.knots.copy_(init)

    def forward(self) -> Tensor:  # type: ignore[override]
        return evaluate(self.knots, self.num_frames, self.frames_per_bin)
