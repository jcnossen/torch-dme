"""Parity tests for torch_dme.spline against the C++ reference math.

The C++ reference lives in jcnossen/drift-estimation `DriftEstimation.cu`. We
re-encode the exact loops here and compare element-wise. This is cheaper and
more deterministic than calling into the compiled DLL for spline-only checks.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from torch_dme import spline as sp


# -- C++ reference re-encoded in plain numpy ------------------------------


def cpp_catmull_rom_weights(t: float) -> np.ndarray:
    t2 = t * t
    t3 = t2 * t
    return 0.5 * np.array(
        [
            -t3 + 2.0 * t2 - t,
            3.0 * t3 - 5.0 * t2 + 2.0,
            -3.0 * t3 + 4.0 * t2 + t,
            t3 - t2,
        ],
        dtype=np.float64,
    )


def cpp_evaluate(state: np.ndarray, num_frames: int, frames_per_bin: int) -> np.ndarray:
    B = state.shape[0]
    out = np.zeros((num_frames, state.shape[1]), dtype=np.float64)
    for f in range(num_frames):
        t = f / float(frames_per_bin)
        bin_idx = int(np.floor(t))
        t -= bin_idx
        w = cpp_catmull_rom_weights(t)
        for j in range(4):
            knot = min(max(0, bin_idx + j - 1), B - 1)
            out[f] += state[knot] * w[j]
    return out


def cpp_init(per_frame: np.ndarray, frames_per_bin: int) -> np.ndarray:
    F, D = per_frame.shape
    B = (F + frames_per_bin - 1) // frames_per_bin
    state = np.zeros((B, D), dtype=np.float64)
    for i in range(B):
        start = i * frames_per_bin - frames_per_bin // 2
        end = start + frames_per_bin
        if start < 0:
            start = 0
        if end >= F:
            end = F - 1
        s = np.zeros(D, dtype=np.float64)
        for j in range(start, end + 1):
            s += per_frame[j]
        state[i] = s / max(end - start, 1)
    return state


# -- tests ---------------------------------------------------------------


@pytest.mark.parametrize("ndims", [1, 2, 3])
@pytest.mark.parametrize("frames_per_bin", [4, 7, 20, 50])
def test_evaluate_matches_cpp(ndims: int, frames_per_bin: int):
    rng = np.random.default_rng(42)
    num_frames = 237
    B = sp.num_bins(num_frames, frames_per_bin)
    state_np = rng.standard_normal((B, ndims)).astype(np.float64)

    expected = cpp_evaluate(state_np, num_frames, frames_per_bin)

    state_t = torch.from_numpy(state_np).to(torch.float64)
    got = sp.evaluate(state_t, num_frames, frames_per_bin).numpy()

    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("frames_per_bin", [4, 7, 20])
def test_init_matches_cpp(frames_per_bin: int):
    rng = np.random.default_rng(7)
    num_frames = 119
    ndims = 3
    per_frame = rng.standard_normal((num_frames, ndims)).astype(np.float64)

    expected = cpp_init(per_frame, frames_per_bin)
    got = sp.init_state_from_per_frame(
        torch.from_numpy(per_frame).to(torch.float64), frames_per_bin
    ).numpy()

    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)


def test_module_parameter_and_init_roundtrip():
    rng = np.random.default_rng(0)
    num_frames = 200
    frames_per_bin = 10
    ndims = 2

    spline = sp.CatmullRomDriftSpline(num_frames, frames_per_bin, ndims, dtype=torch.float64)
    assert spline.num_knots == sp.num_bins(num_frames, frames_per_bin)
    assert spline.state.shape == (spline.num_knots, ndims)

    per_frame = torch.from_numpy(rng.standard_normal((num_frames, ndims))).to(torch.float64)
    spline.initialize_from_per_frame(per_frame)

    drift = spline()
    assert drift.shape == (num_frames, ndims)

    expected = sp.evaluate(spline.state.detach(), num_frames, frames_per_bin)
    np.testing.assert_allclose(drift.detach().numpy(), expected.numpy(), atol=1e-12)


def test_evaluate_is_differentiable_wrt_state():
    num_frames = 30
    frames_per_bin = 5
    ndims = 2
    state = torch.randn(sp.num_bins(num_frames, frames_per_bin), ndims, requires_grad=True)
    drift = sp.evaluate(state, num_frames, frames_per_bin)
    drift.sum().backward()
    assert state.grad is not None
    assert state.grad.shape == state.shape
    # Every knot should receive non-zero gradient through some frame:
    assert (state.grad.abs().sum(dim=1) > 0).all()


def test_catmull_rom_spline_1d_matches_evaluate():
    """The standalone Spline1D (extracted from pytweezer) must produce the
    same output as the helper `evaluate` for matching coords."""
    torch.manual_seed(0)
    knots = torch.randn(12, 2, dtype=torch.float64)
    coord = torch.linspace(0.0, 11.0, 73, dtype=torch.float64)

    spl = sp.CatmullRomSpline1D(knots, dtype=torch.float64)
    via_module = spl(coord)

    via_helper = sp._eval_spline_1d(coord, knots, sp._basis_like(knots))
    np.testing.assert_allclose(via_module.detach().numpy(), via_helper.numpy(), atol=1e-12)


def test_catmull_rom_weights_partition_of_unity_at_t_zero_and_one():
    # At t=0, the basis selects the knot at offset 0 (weight 1), others 0.
    w = sp.catmull_rom_weights(torch.tensor(0.0))
    assert torch.allclose(w, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    # At t=1, the basis selects the knot at offset +1.
    w = sp.catmull_rom_weights(torch.tensor(1.0))
    assert torch.allclose(w, torch.tensor([0.0, 0.0, 1.0, 0.0]))
