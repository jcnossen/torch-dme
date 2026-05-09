"""Speed comparison: torch-dme vs native DME on simulated nanoruler datasets.

Fixed `num_frames` (default 100k). Sweeps blink rate to vary the total number
of localizations (and thus the average number of neighbors per spot). For
each setting times native (CPU/CUDA) and torch (CPU/CUDA) where available,
then plots wall time vs avg-neighbors on log-log axes.

Examples:
    python benchmark.py                         # defaults: 100k frames, ~10k..~1M N
    python benchmark.py --rates 0.0005 0.005    # sweep just two points
    python benchmark.py --frames 30000          # smaller experiment
    python benchmark.py --skip-native --skip-cpu  # torch GPU only
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import time
import warnings
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from torch_dme import dme_estimate as torch_dme_estimate
from torch_dme import neighbors as nb
from torch_dme.sim import random_walk_drift, simulate_nanorulers

try:
    from dme.dme import dme_estimate as native_dme_estimate

    _NATIVE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NATIVE_AVAILABLE = False


@dataclass
class Result:
    blink_rate: float
    n_localizations: int
    avg_neighbors: float
    timings: dict[str, float]  # backend label -> seconds (NaN if skipped)


def _silence_native():
    """Suppress the native dll's tqdm progress chatter (printed to stderr)."""
    return contextlib.redirect_stderr(io.StringIO())


def measure_avg_neighbors(
    positions: np.ndarray,
    framenum: np.ndarray,
    crlb_per_spot: np.ndarray,
    drift_estimate: np.ndarray,
) -> float:
    """Build one neighbor list at the given drift estimate; return E / N."""
    pos = torch.from_numpy(positions)
    fnum = torch.from_numpy(framenum)
    crlb = torch.from_numpy(crlb_per_spot)
    drift = torch.from_numpy(drift_estimate.astype(np.float32))

    undrifted = pos - drift[fnum]
    search_range = 3.0 * crlb.mean(dim=0)

    nl = nb.NeighborList(backend=nb.GridHashBackend())
    nl.build(undrifted, fnum, drift, search_range, max_neighbors=-1)
    return nl.num_edges / max(pos.shape[0], 1)


def _run_torch(positions, framenum, crlb_per_spot, *, device: str, common: dict, warm_up: bool) -> float:
    """Time one torch_dme call. Optionally warm up CUDA first."""
    if device.startswith("cuda") and warm_up:
        warm = dict(common)
        warm["maxIterations"] = 5
        warm["coarseMaxIterations"] = 5
        torch_dme_estimate(positions, framenum, crlb_per_spot, device=device, **warm)
        torch.cuda.synchronize()

    t0 = time.time()
    torch_dme_estimate(positions, framenum, crlb_per_spot, device=device, **common)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.time() - t0


def _run_native(positions, framenum, crlb_per_spot, *, fov, use_cuda: bool, common: dict) -> float:
    """Time one native dme call, suppressing its progress prints."""
    native_kwargs = {k: v for k, v in common.items() if k != "verbose"}
    t0 = time.time()
    with _silence_native():
        native_dme_estimate(
            positions,
            framenum,
            crlb_per_spot,
            imgshape=fov,
            useCuda=use_cuda,
            display=False,
            **native_kwargs,
        )
    return time.time() - t0


def run_one(
    blink_rate: float,
    *,
    num_frames: int,
    num_rulers: int,
    crlb: tuple[float, ...],
    fov: tuple[float, ...],
    drift: np.ndarray,
    backends: list[str],
    common: dict,
) -> Result:
    positions, framenum, crlb_per_spot, _, _ = simulate_nanorulers(
        num_frames=num_frames,
        num_rulers=num_rulers,
        blink_rate=blink_rate,
        crlb=crlb,
        fov=fov,
        drift=drift,
        seed=42,
    )
    N = positions.shape[0]
    print(f"\nblink_rate={blink_rate}: N={N:,}")

    timings: dict[str, float] = {}
    ref_drift: np.ndarray | None = None
    for label in backends:
        try:
            if label == "native_cpu":
                t = _run_native(positions, framenum, crlb_per_spot, fov=fov, use_cuda=False, common=common)
            elif label == "native_cuda":
                t = _run_native(positions, framenum, crlb_per_spot, fov=fov, use_cuda=True, common=common)
            elif label == "torch_cpu":
                t = _run_torch(positions, framenum, crlb_per_spot, device="cpu", common=common, warm_up=False)
                # capture a reference drift on first torch run for avg-neighbor measurement
                if ref_drift is None:
                    ref_drift = torch_dme_estimate(
                        positions, framenum, crlb_per_spot, device="cpu", **common
                    ).detach().cpu().numpy()
            elif label == "torch_cuda":
                t = _run_torch(positions, framenum, crlb_per_spot, device="cuda", common=common, warm_up=True)
                if ref_drift is None:
                    ref_drift = torch_dme_estimate(
                        positions, framenum, crlb_per_spot, device="cuda", **common
                    ).detach().cpu().numpy()
            else:
                continue
            timings[label] = t
            print(f"  {label:12s} {t:8.2f}s")
        except (RuntimeError, MemoryError, torch.cuda.OutOfMemoryError) as exc:  # type: ignore[attr-defined]
            print(f"  {label:12s} SKIP ({type(exc).__name__}: {exc})")
            timings[label] = float("nan")
            if "cuda" in label:
                torch.cuda.empty_cache()

    if ref_drift is None:
        # all torch runs were skipped; fall back to a tiny torch_cpu just for avg_nb
        ref_drift = torch_dme_estimate(
            positions, framenum, crlb_per_spot, device="cpu", **{**common, "maxIterations": 50, "coarseMaxIterations": 50}
        ).detach().cpu().numpy()

    avg_nb = measure_avg_neighbors(positions, framenum, crlb_per_spot, ref_drift)
    print(f"  {'avg_nb':12s} {avg_nb:8.1f}")

    return Result(
        blink_rate=blink_rate,
        n_localizations=N,
        avg_neighbors=avg_nb,
        timings=timings,
    )


def plot_results(results: list[Result], num_frames: int, num_rulers: int, out_path: str) -> None:
    avg_nb = np.array([r.avg_neighbors for r in results])
    n_locs = np.array([r.n_localizations for r in results])

    style = {
        "native_cpu": ("o-", "C3", "native (cpu)"),
        "native_cuda": ("s-", "C1", "native (cuda)"),
        "torch_cpu": ("o-", "C0", "torch (cpu)"),
        "torch_cuda": ("s-", "C2", "torch (cuda)"),
    }

    fig, (ax_nb, ax_n) = plt.subplots(1, 2, figsize=(12, 5), dpi=110)
    for label, (marker, color, name) in style.items():
        ys = np.array([r.timings.get(label, np.nan) for r in results])
        if np.all(np.isnan(ys)):
            continue
        ax_nb.loglog(avg_nb, ys, marker, color=color, label=name)
        ax_n.loglog(n_locs, ys, marker, color=color, label=name)

    for ax, xlabel in [(ax_nb, "average neighbors per localization"), (ax_n, "number of localizations")]:
        ax.set_xlabel(xlabel)
        ax.set_ylabel("dme_estimate wall time [s]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle(
        f"DME speed comparison — {num_frames:,} frames, {num_rulers} nanorulers"
    )
    fig.tight_layout()
    fig.savefig(out_path, format="jpeg")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=100_000, help="number of frames (default 100k)")
    p.add_argument("--rulers", type=int, default=200, help="number of nanorulers (default 200)")
    p.add_argument(
        "--rates",
        type=float,
        nargs="+",
        default=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025],
        help="blink rates to sweep (default spans ~10k..~1M localizations)",
    )
    p.add_argument("--skip-native", action="store_true", help="skip the native dme runs")
    p.add_argument("--skip-cpu", action="store_true", help="skip the torch_cpu run (still includes native_cpu unless --skip-native)")
    p.add_argument("--skip-cuda", action="store_true", help="skip CUDA runs")
    p.add_argument("--max-iter", type=int, default=200, help="max iterations per pass")
    p.add_argument("--out", default="benchmark_speed.jpg", help="output JPEG path")
    args = p.parse_args()

    if not _NATIVE_AVAILABLE and not args.skip_native:
        print("native `dme` package not importable; running torch-only.")

    cuda_available = torch.cuda.is_available()
    if not cuda_available and not args.skip_cuda:
        print("CUDA not available; CUDA backends skipped.")
    skip_cuda = args.skip_cuda or not cuda_available

    backends: list[str] = []
    if _NATIVE_AVAILABLE and not args.skip_native:
        backends.append("native_cpu")
        if not skip_cuda:
            backends.append("native_cuda")
    if not args.skip_cpu:
        backends.append("torch_cpu")
    if not skip_cuda:
        backends.append("torch_cuda")

    print(f"backends: {backends}")
    print(f"frames={args.frames:,}, rulers={args.rulers}, rates={args.rates}")

    crlb = (0.012, 0.012)
    fov = (10.0, 10.0)
    drift = random_walk_drift(args.frames, dims=2, step_std=0.0015, seed=0)

    common = dict(
        framesperbin=max(20, args.frames // 1000),
        coarseFramesPerBin=max(100, args.frames // 200),
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1]], dtype=np.float32),
        coarseMaxIterations=args.max_iter,
        maxIterations=args.max_iter,
        initializeWithRCC=False,
        estimatePrecision=False,
        maxNeighbors=100,
        numframes=args.frames,
        verbose=False,
    )
    print(f"framesperbin={common['framesperbin']}, coarseFramesPerBin={common['coarseFramesPerBin']}")

    results: list[Result] = []
    for rate in args.rates:
        results.append(
            run_one(
                rate,
                num_frames=args.frames,
                num_rulers=args.rulers,
                crlb=crlb,
                fov=fov,
                drift=drift,
                backends=backends,
                common=common,
            )
        )

    plot_results(results, args.frames, args.rulers, args.out)
    print(f"\nwrote {args.out}")

    print("\nsummary:")
    header = f"{'rate':>8} {'N':>10} {'avg_nb':>8}"
    for b in backends:
        header += f" {b:>12}"
    print(header)
    for r in results:
        line = f"{r.blink_rate:>8.4f} {r.n_localizations:>10,} {r.avg_neighbors:>8.1f}"
        for b in backends:
            v = r.timings.get(b, float("nan"))
            line += f" {v:>12.2f}" if np.isfinite(v) else f" {'-':>12}"
        print(line)


if __name__ == "__main__":
    main()
