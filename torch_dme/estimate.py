"""Top-level dme_estimate API.

API-compatible with the C++/CUDA original at
jcnossen/drift-estimation `dme/dme.py:dme_estimate`. Internally wires
the spline + neighbors + cost + adaptive-step optimizer.

v1 limitations / deferred features:
  - frames_per_bin == 1 (per-frame parameterization) — not yet supported.
    The C++ has a dedicated PerFrameMinEntropyDriftEstimator path; we
    currently require frames_per_bin >= 4 (the cubic spline regime).
  - RCC initialization is not reimplemented; pass `initializeWithRCC=False`
    and supply `initialEstimate` (or accept zero-init) for now. Later we
    can wire to the native dll for parity comparisons.
  - `display`, `pixelsize`, `traces`, `useCuda`, `useDebugLibrary` kwargs
    are accepted for signature compatibility but ignored / mapped through.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from . import cost
from . import neighbors as nb
from . import spline as sp
from .optim import AdaptiveStepGD


def _estimate_state_bytes(N: int, num_frames: int, ndims: int, frames_per_bin: int, dtype: torch.dtype) -> int:
    """Rough estimate of float-tensor memory beyond the neighbor list."""
    elem = torch.tensor([], dtype=dtype).element_size()
    B = sp.num_bins(num_frames, frames_per_bin)
    # positions, undrifted, framenum, drift_per_frame, spline state + grad + 2 prev copies, edge_index (2,E) ignored here
    return elem * (N * ndims * 2 + num_frames * ndims + B * ndims * 4) + N * 8  # framenum int64


def _as_tensor(x, *, device, dtype):
    if isinstance(x, Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


def estimate_drift_pass(
    positions: Tensor,
    framenum: Tensor,
    crlb: Tensor,
    initial_drift: Tensor,
    *,
    frames_per_bin: int,
    max_iterations: int,
    step_init: float = 1e-6,
    max_neighbors: int = -1,
    search_range_factor: float = 3.0,
    backend: nb.NeighborBackend | None = None,
    progress_cb: Callable[[int, float, Tensor], None] | None = None,
    verbose: bool = False,
    label: str = "pass",
) -> tuple[Tensor, float]:
    """Run one DME estimation pass and return (drift_per_frame, final_score).

    Equivalent to one call to the native `MinEntropyDriftEstimate`. All input
    tensors are expected to already be on the desired device/dtype.

    Args:
        positions: (N, D)
        framenum: (N,) int64
        crlb: (D,) for constant CRLB or (N, D) for per-spot.
        initial_drift: (num_frames, D) starting per-frame drift.
        frames_per_bin: spline knot spacing in frames (>= 4).
        max_iterations: hard iteration cap.
        step_init: initial gradient step size (matches C++ `step = 0.000001`).
        max_neighbors: per-spot neighbor cap; <=0 disables.
        search_range_factor: multiplier on (mean) CRLB for the neighbor radius.
        backend: spatial-neighbor backend; defaults to GridHashBackend.
        progress_cb: optional `cb(iteration, score, drift_per_frame)`.
    """
    if frames_per_bin < 4:
        raise NotImplementedError(
            "frames_per_bin < 4 (per-frame mode) is not yet supported in torch-dme; "
            "use the native lib for that case or pick frames_per_bin >= 4."
        )

    device = positions.device
    dtype = positions.dtype
    N, D = positions.shape
    num_frames = initial_drift.shape[0]
    per_spot_crlb = crlb.dim() == 2

    # Search range: 3 * mean(CRLB) per axis. Same convention as the C++ reference.
    crlb_mean = crlb.mean(dim=0) if per_spot_crlb else crlb
    search_range = search_range_factor * crlb_mean  # (D,)

    spline_module = sp.CatmullRomDriftSpline(
        num_frames, frames_per_bin, D, device=device, dtype=dtype
    )
    spline_module.initialize_from_per_frame(initial_drift.to(device=device, dtype=dtype))

    optimizer = AdaptiveStepGD(spline_module.knots, step_init=step_init)
    if backend is None:
        backend = nb.SpatialHashBackend(verbose=verbose)
    elif verbose and hasattr(backend, "verbose"):
        backend.verbose = True
    neighbor_list = nb.NeighborList(backend=backend)

    if verbose:
        sr_str = ", ".join(f"{float(v):.4g}" for v in search_range)
        print(
            f"[{label}] N={N:,}, F={num_frames:,}, D={D}, frames_per_bin={frames_per_bin}, "
            f"knots={spline_module.num_knots}, search_range=({sr_str}), "
            f"max_iter={max_iterations}, max_neighbors={max_neighbors}, device={device}"
        )

    final_score = float("nan")
    rebuild_count = 0
    t_start = time.time()
    for it in range(max_iterations):
        if optimizer.stopped:
            break

        drift_per_frame = spline_module()  # (F, D), differentiable
        undrifted = positions - drift_per_frame[framenum]  # (N, D), differentiable

        if neighbor_list.needs_rebuild(drift_per_frame.detach()):
            if verbose and rebuild_count == 0:
                print(f"[{label}] iter {it}: building neighbor list...")
            neighbor_list.build(
                undrifted.detach(),
                framenum,
                drift_per_frame.detach(),
                search_range,
                max_neighbors=max_neighbors,
            )
            rebuild_count += 1
            if verbose and rebuild_count == 1:
                print(f"[{label}] edges after filter: {neighbor_list.num_edges:,}")

        score_t = cost.entropy_score(
            undrifted, crlb, neighbor_list.edge_index, per_spot_crlb=per_spot_crlb
        )
        score_val = score_t.item()
        final_score = score_val

        compute_grad = optimizer.accept_or_reject(score_val)
        if optimizer.stopped:
            break

        if compute_grad:
            if spline_module.knots.grad is not None:
                spline_module.knots.grad.zero_()
            score_t.backward()
            optimizer.apply_step(spline_module.knots.grad)
        else:
            optimizer.apply_step()

        if progress_cb is not None:
            progress_cb(it, score_val, drift_per_frame.detach())

    if verbose:
        elapsed = time.time() - t_start
        print(
            f"[{label}] done in {elapsed:.2f}s after {it + 1} iter, "
            f"{rebuild_count} neighbor rebuild(s), final score={final_score:.6g}"
        )

    with torch.no_grad():
        return spline_module().detach(), final_score


def dme_estimate(
    positions,
    framenum,
    crlb,
    framesperbin,
    imgshape=None,
    *,
    coarseFramesPerBin=None,
    coarseSigma=None,
    perSpotCRLB=False,
    useCuda=False,  # accepted but ignored: torch handles device selection
    display=False,
    pixelsize=None,
    maxspots=None,
    initializeWithRCC=False,
    initialEstimate=None,
    rccZoom=2,  # ignored; only used for RCC
    estimatePrecision=True,
    maxNeighbors=100,
    maxIterations=2000,
    coarseMaxIterations=1000,
    useDebugLibrary=False,  # ignored
    numframes=None,
    traces=None,
    device=None,
    dtype=torch.float32,
    verbose=True,
):
    """Drift estimation by entropy minimization. Mirrors `dme.dme_estimate`.

    See the C++ reference's docstring for parameter semantics. v1 limitations:
      - `initializeWithRCC=True` is not yet supported (RCC not reimplemented).
      - `useCuda`, `pixelsize`, `display`, `traces`, `useDebugLibrary` are
        accepted but ignored. Device selection follows the `device` kwarg
        (defaults to CUDA if available, else CPU).
    """
    if initializeWithRCC:
        raise NotImplementedError(
            "RCC initialization not implemented in torch-dme yet; pass "
            "initializeWithRCC=False and supply initialEstimate or rely on zero-init."
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    positions = _as_tensor(positions, device=device, dtype=dtype)
    framenum = _as_tensor(framenum, device=device, dtype=torch.int64)
    if positions.dim() != 2:
        raise ValueError(f"positions must be (N, K); got {tuple(positions.shape)}")
    N, ndims = positions.shape

    if numframes is None:
        numframes = int(framenum.max().item()) + 1

    crlb = _as_tensor(crlb, device=device, dtype=dtype)
    if perSpotCRLB:
        if crlb.dim() != 2 or crlb.shape != (N, ndims):
            raise ValueError(
                f"perSpotCRLB=True requires crlb of shape (N, K); got {tuple(crlb.shape)}"
            )
    else:
        # Reduce per-spot to mean over spots if user passed (N, K).
        if crlb.dim() == 2:
            crlb = crlb.mean(dim=0)
        if crlb.shape != (ndims,):
            raise ValueError(
                f"perSpotCRLB=False expects crlb shape (K,) (or (N, K) to mean-reduce); "
                f"got {tuple(crlb.shape)}"
            )

    if maxspots is not None and maxspots < N:
        # Keep the brightest (i.e. lowest-product-CRLB) spots, as the native impl does.
        per_spot_crlb_for_select = (
            crlb if perSpotCRLB else _as_tensor(crlb, device=device, dtype=dtype).expand(N, ndims)
        )
        product = per_spot_crlb_for_select.prod(dim=1)
        keep_idx = torch.argsort(product, descending=False)[:maxspots]
        positions = positions[keep_idx]
        framenum = framenum[keep_idx]
        if perSpotCRLB:
            crlb = crlb[keep_idx]
        if verbose:
            print(f"[dme] maxspots={maxspots:,} -> kept brightest {N:,} -> {positions.shape[0]:,}")
        N = positions.shape[0]

    if verbose:
        crlb_str = ", ".join(
            f"{float(v):.4g}" for v in (crlb.mean(dim=0) if crlb.dim() == 2 else crlb)
        )
        state_bytes = _estimate_state_bytes(N, numframes, ndims, int(framesperbin), dtype)
        print(
            f"[dme] N={N:,}, frames={numframes:,}, dims={ndims}, device={device}, dtype={dtype}\n"
            f"[dme] framesperbin={framesperbin}, coarseFramesPerBin={coarseFramesPerBin}, "
            f"maxIter={maxIterations}, coarseMaxIter={coarseMaxIterations}, maxNeighbors={maxNeighbors}\n"
            f"[dme] crlb mean=({crlb_str}), per_spot={perSpotCRLB}, "
            f"state arrays ~{state_bytes/1e6:.0f} MB"
        )

    if initialEstimate is not None:
        initial_drift = _as_tensor(initialEstimate, device=device, dtype=dtype)
        if initial_drift.shape != (numframes, ndims):
            raise ValueError(
                f"initialEstimate must be ({numframes}, {ndims}); "
                f"got {tuple(initial_drift.shape)}"
            )
    else:
        initial_drift = torch.zeros(numframes, ndims, device=device, dtype=dtype)

    # ---- coarse pass (optional) ----
    if coarseFramesPerBin is not None:
        if coarseSigma is None:
            raise ValueError("coarseSigma is required when coarseFramesPerBin is set")
        coarse_sigma = _as_tensor(coarseSigma, device=device, dtype=dtype)
        if coarse_sigma.shape != (ndims,):
            raise ValueError(
                f"coarseSigma must be (K,); got {tuple(coarse_sigma.shape)}"
            )
        initial_drift, _ = estimate_drift_pass(
            positions, framenum, coarse_sigma, initial_drift,
            frames_per_bin=int(coarseFramesPerBin),
            max_iterations=int(coarseMaxIterations),
            max_neighbors=int(maxNeighbors),
            verbose=verbose,
            label="coarse",
        )

    # ---- main pass ----
    drift, _ = estimate_drift_pass(
        positions, framenum, crlb, initial_drift,
        frames_per_bin=int(framesperbin),
        max_iterations=int(maxIterations),
        max_neighbors=int(maxNeighbors),
        verbose=verbose,
        label="main",
    )

    drift = drift - drift.mean(dim=0, keepdim=True)

    if not estimatePrecision:
        return drift

    # ---- split-set precision estimate ----
    split_axis = int(torch.var(positions[:, :2], dim=0).argmax().item())
    split_value = positions[:, split_axis].median()
    set1 = positions[:, split_axis] > split_value
    set2 = ~set1

    drift_set1, _ = estimate_drift_pass(
        positions[set1], framenum[set1],
        crlb[set1] if perSpotCRLB else crlb,
        initial_drift,
        frames_per_bin=int(framesperbin),
        max_iterations=int(maxIterations),
        max_neighbors=int(maxNeighbors),
        verbose=verbose,
        label="set1",
    )
    drift_set2, _ = estimate_drift_pass(
        positions[set2], framenum[set2],
        crlb[set2] if perSpotCRLB else crlb,
        initial_drift,
        frames_per_bin=int(framesperbin),
        max_iterations=int(maxIterations),
        max_neighbors=int(maxNeighbors),
        verbose=verbose,
        label="set2",
    )
    drift_set1 = drift_set1 - drift_set1.mean(dim=0, keepdim=True)
    drift_set2 = drift_set2 - drift_set2.mean(dim=0, keepdim=True)

    return drift, (drift_set1, drift_set2)
