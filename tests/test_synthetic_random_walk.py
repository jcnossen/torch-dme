"""End-to-end test: recover known random-walk drift from synthetic SMLM data.

We run torch-dme without RCC (zero-init), with a coarse pass (inflated CRLB)
followed by a fine pass, and assert the recovered drift is close to ground
truth in RMSD.
"""
from __future__ import annotations

import numpy as np
import pytest

from torch_dme import dme_estimate

from tests._data import drift_rmsd as _drift_rmsd
from tests._data import simulate_random_walk as _simulate
from tests._plot_utils import save_drift_comparison


@pytest.mark.timeout(60)
@pytest.mark.parametrize("seed", [0, 1])
def test_recover_2d_random_walk_drift(seed):
    crlb = (0.05, 0.05)
    positions, framenum, crlb_per_spot, true_drift = _simulate(
        num_frames=200,
        num_sites=50,
        drift_step_std=0.02,
        crlb=crlb,
        fov=(20.0, 20.0),
        seed=seed,
    )

    drift = dme_estimate(
        positions,
        framenum,
        crlb=np.array(crlb, dtype=np.float32),
        framesperbin=10,
        coarseFramesPerBin=20,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1]], dtype=np.float32),
        coarseMaxIterations=200,
        maxIterations=300,
        initializeWithRCC=False,
        estimatePrecision=False,
        device="cpu",
    )

    rmsd = _drift_rmsd(drift, true_drift)
    save_drift_comparison(
        f"synthetic_2d_seed{seed}",
        true_drift,
        [("torch_dme", drift.detach().cpu().numpy())],
        crlb=crlb,
        title=f"2D random-walk recovery, seed={seed}, RMSD={rmsd}",
    )
    # Recovery within ~0.7 * CRLB on each axis.
    assert (rmsd < 0.7 * np.array(crlb)).all(), f"rmsd={rmsd}, crlb={crlb}"


@pytest.mark.timeout(90)
def test_recover_3d_random_walk_drift():
    crlb = (0.05, 0.05, 0.03)
    positions, framenum, crlb_per_spot, true_drift = _simulate(
        num_frames=200,
        num_sites=50,
        drift_step_std=0.015,
        crlb=crlb,
        fov=(20.0, 20.0, 5.0),
        seed=42,
    )

    drift = dme_estimate(
        positions,
        framenum,
        crlb=np.array(crlb, dtype=np.float32),
        framesperbin=10,
        coarseFramesPerBin=20,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1], 4 * crlb[2]], dtype=np.float32),
        coarseMaxIterations=200,
        maxIterations=300,
        initializeWithRCC=False,
        estimatePrecision=False,
        device="cpu",
    )

    rmsd = _drift_rmsd(drift, true_drift)
    save_drift_comparison(
        "synthetic_3d",
        true_drift,
        [("torch_dme", drift.detach().cpu().numpy())],
        crlb=crlb,
        title=f"3D random-walk recovery, RMSD={rmsd}",
    )
    assert (rmsd < 0.7 * np.array(crlb)).all(), f"rmsd={rmsd}, crlb={crlb}"


@pytest.mark.timeout(120)
def test_split_precision_returns_two_traces():
    crlb = (0.05, 0.05)
    positions, framenum, crlb_per_spot, true_drift = _simulate(
        num_frames=150, num_sites=40, drift_step_std=0.02, crlb=crlb, fov=(20.0, 20.0)
    )
    drift, (set1, set2) = dme_estimate(
        positions, framenum, np.array(crlb, dtype=np.float32),
        framesperbin=10,
        coarseFramesPerBin=20,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1]], dtype=np.float32),
        coarseMaxIterations=150,
        maxIterations=200,
        initializeWithRCC=False,
        estimatePrecision=True,
        device="cpu",
    )
    assert drift.shape == (150, 2)
    assert set1.shape == (150, 2)
    assert set2.shape == (150, 2)

    save_drift_comparison(
        "synthetic_2d_split",
        true_drift,
        [
            ("full", drift.detach().cpu().numpy()),
            ("set1", set1.detach().cpu().numpy()),
            ("set2", set2.detach().cpu().numpy()),
        ],
        crlb=crlb,
        title="2D split-set precision check",
    )
