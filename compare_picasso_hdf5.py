"""Compare native DME vs torch-dme on a Picasso HDF5 nanoruler dataset.

Loads the same gattaquant 80nm RY HDF5 used by `example_picasso_hdf5.py`,
runs both implementations with matching parameters, and overlays the
recovered X/Y drift traces side-by-side. Reports wall time and the RMSD
between the two estimates.

Note: torch-dme does not yet implement RCC initialization. The torch run
substitutes a coarse pass; native uses its default RCC. Drift shapes
should still align very closely if both methods converge.
"""
from __future__ import annotations

import os
import time
from contextlib import redirect_stderr
from io import StringIO

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from dme.dme import dme_estimate as native_dme_estimate
from torch_dme import dme_estimate as torch_dme_estimate

INPUT_FILE = r"C:/dev/dme/example_data/gattaquant 80nm RY.hdf5"
PIXELSIZE_NM = 108.3
FRAMES_PER_BIN = 10
MAX_SPOTS = 500_000


def load_picasso_hdf5(path: str):
    with h5py.File(path, "r") as f:
        locs = f["locs"][:]
    positions = np.stack([locs["x"], locs["y"]], axis=1).astype(np.float32)
    framenum = locs["frame"].astype(np.int64)
    crlb = np.stack([locs["lpx"], locs["lpy"]], axis=1).astype(np.float32)

    yaml_path = os.path.splitext(path)[0] + ".yaml"
    num_frames = int(framenum.max()) + 1
    imgshape = None
    if os.path.exists(yaml_path):
        meta = yaml.safe_load(open(yaml_path).read())
        if isinstance(meta, dict):
            num_frames = int(meta.get("Frames", num_frames))
            if "Height" in meta and "Width" in meta:
                imgshape = (int(meta["Height"]), int(meta["Width"]))
    return positions, framenum, crlb, num_frames, imgshape


def main() -> None:
    positions, framenum, crlb, num_frames, imgshape = load_picasso_hdf5(INPUT_FILE)
    print(
        f"loaded {len(positions):,} localizations across {num_frames} frames; "
        f"imgshape={imgshape}, pixelsize={PIXELSIZE_NM} nm"
    )

    crlb_mean = crlb.mean(axis=0)

    # ----- native DME (uses RCC init by default) ----------------------
    print("\nrunning native DME (RCC + entropy minimization)...")
    t0 = time.time()
    with redirect_stderr(StringIO()):  # silence native tqdm chatter
        native_drift, _ = native_dme_estimate(
            positions, framenum, crlb,
            framesperbin=FRAMES_PER_BIN,
            imgshape=imgshape,
            useCuda=True,
            display=False,
            pixelsize=PIXELSIZE_NM,
            maxspots=MAX_SPOTS,
            estimatePrecision=True,
            perSpotCRLB=True,
            initializeWithRCC=10,
        )
    t_native = time.time() - t0
    print(f"native dme_estimate: {t_native:.2f}s")

    # ----- torch-dme (coarse pass, no RCC) -----------------------------
    print("\nrunning torch-dme (coarse pass init + entropy minimization)...")
    t0 = time.time()
    torch_drift, _ = torch_dme_estimate(
        positions, framenum, crlb,
        framesperbin=FRAMES_PER_BIN,
        imgshape=imgshape,
        maxspots=MAX_SPOTS,
        pixelsize=PIXELSIZE_NM,
        coarseFramesPerBin=max(FRAMES_PER_BIN * 5, 50),
        coarseSigma=(4.0 * crlb_mean).astype(np.float32),
        coarseMaxIterations=300,
        maxIterations=500,
        initializeWithRCC=False,
        estimatePrecision=True,
        perSpotCRLB=True,
        maxNeighbors=100,
        numframes=num_frames,
    )
    t_torch = time.time() - t0
    print(f"torch dme_estimate: {t_torch:.2f}s")

    native_np = np.asarray(native_drift)
    torch_np = torch_drift.detach().cpu().numpy()

    # Center both traces so the comparison is on shape, not absolute offset.
    native_np = native_np - native_np.mean(axis=0)
    torch_np = torch_np - torch_np.mean(axis=0)

    diff = (native_np - torch_np) * PIXELSIZE_NM
    rmsd = np.sqrt((diff ** 2).mean(axis=0))
    print(
        f"\nbetween-implementation RMSD: X={rmsd[0]:.2f} nm, Y={rmsd[1]:.2f} nm "
        f"(speedup torch / native: {t_native / t_torch:.2f}x)"
    )

    # ----- plot ---------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, dpi=110)
    for i, name in enumerate(["X", "Y"]):
        ax[i].plot(native_np[:, i] * PIXELSIZE_NM, color="C3", linewidth=1.6,
                   alpha=0.85, label=f"native ({t_native:.1f}s)")
        ax[i].plot(torch_np[:, i] * PIXELSIZE_NM, color="C0", linewidth=1.2,
                   alpha=0.85, label=f"torch-dme ({t_torch:.1f}s)")
        ax[i].set_title(f"{name} drift")
        ax[i].set_ylabel("Drift [nm]")
        ax[i].grid(alpha=0.3)
        if i == 0:
            ax[i].legend(loc="upper right")
    ax[1].set_xlabel("Frame")
    fig.suptitle(
        f"{os.path.basename(INPUT_FILE)}  -  native vs torch-dme  "
        f"(RMSD X={rmsd[0]:.2f} nm, Y={rmsd[1]:.2f} nm)"
    )
    fig.tight_layout()
    fig.savefig("compare_picasso_drift.jpg", format="jpeg")
    print("wrote compare_picasso_drift.jpg")

    plt.show()


if __name__ == "__main__":
    main()
