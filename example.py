"""Example: 2D drift correction on a simulated nanoruler SMLM dataset.

Generates a small DNA-origami-style nanoruler experiment (paired binding
sites, ~80 nm spacing), applies a known random-walk drift, runs torch-dme
to recover, and saves a plot of true vs recovered drift alongside an
'image' of localizations before/after correction.

Run with:
    python example.py
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

from torch_dme import dme_estimate
from torch_dme.sim import random_walk_drift, simulate_nanorulers


def main():
    # --- experiment parameters -------------------------------------------
    num_frames = 5_000
    num_rulers = 50
    sites_per_ruler = 2
    site_separation = 0.080  # μm — DNA-origami nanoruler length
    blink_rate = 0.01  # average blinks per site per frame
    crlb = (0.012, 0.012)  # μm — typical SMLM precision (~12 nm)
    fov = (5.0, 5.0)  # μm

    # --- ground truth ----------------------------------------------------
    true_drift = random_walk_drift(num_frames, dims=2, step_std=0.0015, seed=0)

    positions, framenum, crlb_per_spot, _, sites = simulate_nanorulers(
        num_frames=num_frames,
        num_rulers=num_rulers,
        sites_per_ruler=sites_per_ruler,
        site_separation=site_separation,
        blink_rate=blink_rate,
        crlb=crlb,
        fov=fov,
        drift=true_drift,
        seed=42,
    )
    N = len(positions)
    print(
        f"simulated {N:,} localizations across {num_frames} frames "
        f"({num_rulers} rulers × {sites_per_ruler} sites, blink rate {blink_rate})"
    )

    # --- drift correction ------------------------------------------------
    t0 = time.time()
    drift = dme_estimate(
        positions,
        framenum,
        crlb_per_spot,
        framesperbin=20,
        coarseFramesPerBin=100,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1]], dtype=np.float32),
        coarseMaxIterations=300,
        maxIterations=500,
        initializeWithRCC=False,
        estimatePrecision=False,
        maxNeighbors=100,
        numframes=num_frames,  # explicit so trailing empty frames don't truncate output
        device="cpu",
    )
    elapsed = time.time() - t0
    print(f"dme_estimate: {elapsed:.2f}s")

    drift_np = drift.detach().cpu().numpy()
    drift_np -= drift_np.mean(axis=0)
    truth = true_drift - true_drift.mean(axis=0)
    rmsd = np.sqrt(((drift_np - truth) ** 2).mean(axis=0))
    print(f"RMSD vs truth: X={rmsd[0]*1000:.1f} nm, Y={rmsd[1]*1000:.1f} nm  (CRLB ~ 12 nm)")

    # --- plot 1: drift trace --------------------------------------------
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5), dpi=110)
    for d, name in enumerate(["X", "Y"]):
        axes[d].plot(truth[:, d] * 1000, "k", linewidth=2.0, label="true", zorder=10)
        axes[d].plot(drift_np[:, d] * 1000, linewidth=1.4, alpha=0.85, label="recovered")
        axes[d].axhspan(-crlb[d] * 1000, crlb[d] * 1000, color="gray", alpha=0.12)
        axes[d].set_ylabel(f"drift {name} [nm]")
        axes[d].grid(alpha=0.3)
        if d == 0:
            axes[d].legend(loc="upper right")
    axes[-1].set_xlabel("frame")
    fig.suptitle(
        f"2D nanoruler drift correction. RMSD: X={rmsd[0]*1000:.1f} nm, "
        f"Y={rmsd[1]*1000:.1f} nm  (elapsed {elapsed:.1f}s)"
    )
    fig.tight_layout()
    fig.savefig("example_drift_trace.jpg", format="jpeg")
    print("wrote example_drift_trace.jpg")

    # --- plot 2: localization image, before vs after ---------------------
    corrected = positions - drift_np[framenum]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), dpi=110, sharex=True, sharey=True)
    s_marker = max(0.4, min(2.0, 50_000 / max(N, 1)))
    axes[0].scatter(positions[:, 0], positions[:, 1], s=s_marker, alpha=0.4, color="C3")
    axes[0].set_title("uncorrected")
    axes[0].set_xlabel("x [μm]")
    axes[0].set_ylabel("y [μm]")
    axes[1].scatter(corrected[:, 0], corrected[:, 1], s=s_marker, alpha=0.4, color="C0")
    axes[1].scatter(sites[:, 0], sites[:, 1], s=24, marker="x", color="black", linewidths=0.8, label="true sites")
    axes[1].set_title("corrected")
    axes[1].set_xlabel("x [μm]")
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
    fig.suptitle("Localization map: before vs after drift correction")
    fig.tight_layout()
    fig.savefig("example_localizations.jpg", format="jpeg")
    print("wrote example_localizations.jpg")

    plt.show()


if __name__ == "__main__":
    main()
