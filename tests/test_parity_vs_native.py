"""Parity test: torch-dme vs native DME (jcnossen/drift-estimation) on the same input.

Both implementations should converge close to ground truth and close to each
other. We don't expect bit-exact agreement — adaptive-step trajectories
diverge after small float32 noise compounds — but we do expect:
  * each of the two recovered traces to be within ~half a CRLB of the truth,
  * the two recovered traces to agree within ~one CRLB of each other.

Skipped automatically when the native `dme` package is not importable.
"""
from __future__ import annotations

import numpy as np
import pytest

from torch_dme import dme_estimate as torch_dme_estimate

try:
    from dme.dme import dme_estimate as native_dme_estimate
    _NATIVE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _NATIVE_AVAILABLE = False

from tests._data import drift_rmsd, simulate_random_walk
from tests._plot_utils import save_drift_comparison


pytestmark = pytest.mark.skipif(
    not _NATIVE_AVAILABLE, reason="native `dme` package not installed in this env"
)


@pytest.mark.timeout(240)
def test_parity_2d_against_native():
    crlb = (0.05, 0.05)
    positions, framenum, crlb_per_spot, true_drift = simulate_random_walk(
        num_frames=200,
        num_sites=50,
        drift_step_std=0.02,
        crlb=crlb,
        fov=(20.0, 20.0),
        seed=0,
    )

    common = dict(
        framesperbin=10,
        coarseFramesPerBin=20,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1]], dtype=np.float32),
        coarseMaxIterations=200,
        maxIterations=300,
        initializeWithRCC=False,
        estimatePrecision=False,
        maxNeighbors=200,
    )

    native_drift = native_dme_estimate(
        positions, framenum, crlb_per_spot,
        imgshape=(20, 20),  # only used for RCC, which we've disabled
        useCuda=False,
        display=False,
        **common,
    )
    torch_drift_t = torch_dme_estimate(
        positions, framenum, crlb_per_spot,
        device="cpu",
        **common,
    )
    torch_drift = torch_drift_t.detach().cpu().numpy()

    rmsd_native = drift_rmsd(native_drift, true_drift)
    rmsd_torch = drift_rmsd(torch_drift, true_drift)

    diff = (torch_drift - torch_drift.mean(axis=0)) - (native_drift - native_drift.mean(axis=0))
    rmsd_pair = np.sqrt((diff ** 2).mean(axis=0))

    save_drift_comparison(
        "parity_2d",
        true_drift,
        [("native", native_drift), ("torch_dme", torch_drift)],
        crlb=crlb,
        title=(
            f"2D parity. RMSD vs truth: native={rmsd_native}, torch={rmsd_torch}. "
            f"native↔torch RMSD={rmsd_pair}"
        ),
    )

    crlb_arr = np.array(crlb)
    assert (rmsd_native < 0.5 * crlb_arr).all(), f"native rmsd={rmsd_native}"
    assert (rmsd_torch < 0.5 * crlb_arr).all(), f"torch rmsd={rmsd_torch}"
    assert (rmsd_pair < crlb_arr).all(), f"native-vs-torch rmsd={rmsd_pair}"


@pytest.mark.timeout(240)
def test_parity_3d_against_native():
    crlb = (0.05, 0.05, 0.03)
    positions, framenum, crlb_per_spot, true_drift = simulate_random_walk(
        num_frames=200,
        num_sites=50,
        drift_step_std=0.015,
        crlb=crlb,
        fov=(20.0, 20.0, 5.0),
        seed=42,
    )

    common = dict(
        framesperbin=10,
        coarseFramesPerBin=20,
        coarseSigma=np.array([4 * crlb[0], 4 * crlb[1], 4 * crlb[2]], dtype=np.float32),
        coarseMaxIterations=200,
        maxIterations=300,
        initializeWithRCC=False,
        estimatePrecision=False,
        maxNeighbors=200,
    )

    native_drift = native_dme_estimate(
        positions, framenum, crlb_per_spot,
        imgshape=(20, 20),  # 2D imgshape; RCC disabled so unused
        useCuda=False,
        display=False,
        **common,
    )
    torch_drift_t = torch_dme_estimate(
        positions, framenum, crlb_per_spot,
        device="cpu",
        **common,
    )
    torch_drift = torch_drift_t.detach().cpu().numpy()

    rmsd_native = drift_rmsd(native_drift, true_drift)
    rmsd_torch = drift_rmsd(torch_drift, true_drift)
    diff = (torch_drift - torch_drift.mean(axis=0)) - (native_drift - native_drift.mean(axis=0))
    rmsd_pair = np.sqrt((diff ** 2).mean(axis=0))

    save_drift_comparison(
        "parity_3d",
        true_drift,
        [("native", native_drift), ("torch_dme", torch_drift)],
        crlb=crlb,
        title=(
            f"3D parity. RMSD vs truth: native={rmsd_native}, torch={rmsd_torch}. "
            f"native↔torch RMSD={rmsd_pair}"
        ),
    )

    crlb_arr = np.array(crlb)
    assert (rmsd_native < 0.7 * crlb_arr).all(), f"native rmsd={rmsd_native}"
    assert (rmsd_torch < 0.7 * crlb_arr).all(), f"torch rmsd={rmsd_torch}"
    assert (rmsd_pair < crlb_arr).all(), f"native-vs-torch rmsd={rmsd_pair}"
