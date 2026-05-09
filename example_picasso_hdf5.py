"""Apply torch-dme to a Picasso-format HDF5 localization file.

Port of `dme/dme_example_picasso_hdf5.py` (which uses photonpy.Dataset).
This version reads the HDF5 directly with h5py — no photonpy dependency
— and writes a drift-corrected HDF5 next to the original.
"""
from __future__ import annotations

import os
import shutil
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from torch_dme import dme_estimate, render_figure

INPUT_FILE = r"C:/dev/dme/example_data/gattaquant 80nm RY.hdf5"
PIXELSIZE_NM = 108.3
FRAMES_PER_BIN = 10
MAX_SPOTS = 500_000


def load_picasso_hdf5(path: str):
    """Read a Picasso HDF5 + companion .yaml. Returns (positions, framenum,
    crlb, num_frames, imgshape, raw_locs)."""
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
    return positions, framenum, crlb, num_frames, imgshape, locs


def save_corrected_hdf5(in_path: str, out_path: str, raw_locs: np.ndarray, drift_per_frame: np.ndarray) -> None:
    """Subtract per-frame drift from x/y and write a new HDF5 + copied .yaml."""
    out_locs = raw_locs.copy()
    out_locs["x"] = raw_locs["x"] - drift_per_frame[raw_locs["frame"], 0].astype(raw_locs["x"].dtype)
    out_locs["y"] = raw_locs["y"] - drift_per_frame[raw_locs["frame"], 1].astype(raw_locs["y"].dtype)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("locs", data=out_locs)

    in_yaml = os.path.splitext(in_path)[0] + ".yaml"
    out_yaml = os.path.splitext(out_path)[0] + ".yaml"
    if os.path.exists(in_yaml):
        shutil.copyfile(in_yaml, out_yaml)


def main() -> None:
    positions, framenum, crlb, num_frames, imgshape, raw_locs = load_picasso_hdf5(INPUT_FILE)
    print(
        f"loaded {len(positions):,} localizations across {num_frames} frames; "
        f"imgshape={imgshape}, pixelsize={PIXELSIZE_NM} nm"
    )

    crlb_mean = crlb.mean(axis=0)
    t0 = time.time()
    drift_trace, (drift_set1, drift_set2) = dme_estimate(
        positions, framenum, crlb,
        framesperbin=FRAMES_PER_BIN,
        imgshape=imgshape,
        maxspots=MAX_SPOTS,
        pixelsize=PIXELSIZE_NM,
        # Coarse pass with inflated sigma: needed because we're not using
        # RCC to initialize (zero-init otherwise).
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
    elapsed = time.time() - t0
    print(f"dme_estimate: {elapsed:.2f}s")

    drift_np = drift_trace.detach().cpu().numpy()
    set1_np = drift_set1.detach().cpu().numpy()
    set2_np = drift_set2.detach().cpu().numpy()
    set_diff = set1_np - set2_np
    precision_nm = np.std(set_diff, axis=0) / np.sqrt(2.0) * PIXELSIZE_NM
    print(
        f"split-set precision: X={precision_nm[0]:.2f} nm, Y={precision_nm[1]:.2f} nm"
    )

    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, dpi=110)
    for i, name in enumerate(["X", "Y"]):
        ax[i].plot(drift_np[:, i] * PIXELSIZE_NM, label="estimated drift", color="C0")
        ax[i].plot(set1_np[:, i] * PIXELSIZE_NM, alpha=0.4, color="C1", label="set1")
        ax[i].plot(set2_np[:, i] * PIXELSIZE_NM, alpha=0.4, color="C2", label="set2")
        ax[i].set_title(f"{name} drift")
        ax[i].set_ylabel("Drift [nm]")
        ax[i].grid(alpha=0.3)
        if i == 0:
            ax[i].legend(loc="upper right")
    ax[1].set_xlabel("Frame")
    fig.suptitle(
        f"{os.path.basename(INPUT_FILE)}  —  precision X={precision_nm[0]:.2f} nm, "
        f"Y={precision_nm[1]:.2f} nm  (elapsed {elapsed:.1f}s)"
    )
    fig.tight_layout()
    fig.savefig("example_picasso_drift.jpg", format="jpeg")
    print("wrote example_picasso_drift.jpg")

    out_path = os.path.splitext(INPUT_FILE)[0] + "-drift-corrected.hdf5"
    save_corrected_hdf5(INPUT_FILE, out_path, raw_locs, drift_np)
    print(f"wrote {out_path}")

    # ----- super-resolution render before vs after drift correction -----
    print("rendering super-resolution images (torch-based)...")
    corrected = positions - drift_np[framenum]
    render_zoom = 8
    render_sigma = float(np.median(crlb))  # in input pixels

    fig_render, ax_render = plt.subplots(1, 2, figsize=(11, 5.5), dpi=110)
    render_figure(
        positions,
        imgshape,
        zoom=render_zoom,
        sigma=render_sigma,
        pixelsize=PIXELSIZE_NM,
        scalebar_nm=1000,
        clip_percentile=99.5,
        ax=ax_render[0],
        title="uncorrected",
    )
    render_figure(
        corrected,
        imgshape,
        zoom=render_zoom,
        sigma=render_sigma,
        pixelsize=PIXELSIZE_NM,
        scalebar_nm=1000,
        clip_percentile=99.5,
        ax=ax_render[1],
        title="drift-corrected",
    )
    fig_render.tight_layout()
    fig_render.savefig("example_picasso_render.jpg", format="jpeg")
    print("wrote example_picasso_render.jpg")

    plt.show()


if __name__ == "__main__":
    main()
