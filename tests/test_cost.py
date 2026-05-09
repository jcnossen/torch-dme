"""Tests for the entropy-bound cost function.

Strategy:
- Compare against a naive O(N^2) numpy reference.
- Validate autograd via finite differences.
- Spot-check edge cases (degenerate / dense-cluster / per-spot CRLB).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from torch_dme import cost
from torch_dme import neighbors as nb


def _naive_score(
    undrifted: np.ndarray, sigma: np.ndarray, framenum: np.ndarray, search_range: np.ndarray,
    *, per_spot: bool,
) -> float:
    """Reference score using O(N^2) numpy. Mirrors the C++ inner loop."""
    N = undrifted.shape[0]
    Z = np.ones(N)
    for i in range(N):
        for j in range(N):
            if i == j or framenum[i] == framenum[j]:
                continue
            d = undrifted[i] - undrifted[j]
            # search-range filter (axis-rescaled Euclidean ball, radius=1)
            if (((d / search_range) ** 2).sum()) > 1.0:
                continue
            if per_spot:
                si = sigma[i]; sj = sigma[j]
                ratio2 = (si / sj) ** 2
                d_kl = 0.5 * (ratio2.sum() - np.log(ratio2.prod()) + ((d / sj) ** 2).sum() - len(d))
            else:
                d_kl = 0.5 * ((d / sigma) ** 2).sum()
            Z[i] += np.exp(-d_kl)
    return float(np.log(Z).sum())


def _build_setup(N=24, D=2, num_frames=4, seed=0, per_spot=False):
    rng = np.random.default_rng(seed)
    undrifted = rng.uniform(-2.0, 2.0, size=(N, D))
    framenum = rng.integers(0, num_frames, size=N)
    if per_spot:
        sigma = rng.uniform(0.5, 1.5, size=(N, D))
    else:
        sigma = rng.uniform(0.5, 1.5, size=(D,))
    search_range = np.full(D, 3.0 * (sigma.mean(axis=0) if per_spot else sigma).mean())
    return undrifted, framenum, sigma, search_range


def _build_neighbors(undrifted, framenum, search_range):
    nl = nb.NeighborList()
    nl.build(
        torch.from_numpy(undrifted),
        torch.from_numpy(framenum),
        torch.zeros(int(framenum.max()) + 1, undrifted.shape[1]),
        torch.from_numpy(search_range),
    )
    return nl.edge_index


# ---------------------------------------------------------------------


def test_const_crlb_matches_naive():
    undrifted, framenum, sigma, search_range = _build_setup(N=30, D=2)
    edge_index = _build_neighbors(undrifted, framenum, search_range)

    expected = _naive_score(undrifted, sigma, framenum, search_range, per_spot=False)
    got = cost.entropy_score(
        torch.from_numpy(undrifted), torch.from_numpy(sigma), edge_index,
    ).item()
    assert abs(got - expected) < 1e-10


def test_per_spot_crlb_matches_naive():
    undrifted, framenum, sigma, search_range = _build_setup(N=30, D=3, num_frames=5, per_spot=True)
    edge_index = _build_neighbors(undrifted, framenum, search_range)

    expected = _naive_score(undrifted, sigma, framenum, search_range, per_spot=True)
    got = cost.entropy_score(
        torch.from_numpy(undrifted), torch.from_numpy(sigma), edge_index,
        per_spot_crlb=True,
    ).item()
    assert abs(got - expected) < 1e-10


def test_score_is_n_log_n_when_all_positions_identical():
    """If every spot is at the origin and every pair is in range, Z_i = N and score = N*log(N)."""
    N = 8
    undrifted = torch.zeros(N, 2, dtype=torch.float64)
    framenum = torch.arange(N)  # all in different frames so |N(i)| = N - 1
    sigma = torch.tensor([1.0, 1.0], dtype=torch.float64)
    edge_index = _build_neighbors(
        undrifted.numpy(), framenum.numpy(), np.array([10.0, 10.0])  # huge range, everyone is a neighbor
    )

    score = cost.entropy_score(undrifted, sigma, edge_index).item()
    assert abs(score - float(N * np.log(N))) < 1e-12


def test_autograd_matches_finite_difference_const_crlb():
    """Gradient check: backward-mode autograd should match a forward FD estimate."""
    torch.manual_seed(0)
    N, D = 12, 2
    undrifted_np, framenum_np, sigma_np, search_range_np = _build_setup(N=N, D=D, num_frames=3)
    edge_index = _build_neighbors(undrifted_np, framenum_np, search_range_np)

    undrifted = torch.from_numpy(undrifted_np).clone().requires_grad_(True)
    sigma = torch.from_numpy(sigma_np)

    score = cost.entropy_score(undrifted, sigma, edge_index)
    score.backward()
    grad_autograd = undrifted.grad.clone()

    # Numerical gradient
    eps = 1e-5
    grad_num = torch.zeros_like(undrifted)
    base = cost.entropy_score(undrifted.detach(), sigma, edge_index).item()
    for i in range(N):
        for d in range(D):
            perturbed = undrifted.detach().clone()
            perturbed[i, d] += eps
            forward = cost.entropy_score(perturbed, sigma, edge_index).item()
            grad_num[i, d] = (forward - base) / eps

    assert torch.allclose(grad_autograd, grad_num, atol=1e-4, rtol=1e-3)


def test_autograd_through_drift_spline():
    """End-to-end: gradient flows from score back to spline knots."""
    from torch_dme import spline as sp

    torch.manual_seed(1)
    num_frames = 30
    frames_per_bin = 5
    D = 2
    N = 40

    rng = np.random.default_rng(7)
    pos_np = rng.uniform(-2, 2, size=(N, D)).astype(np.float64)
    framenum_np = rng.integers(0, num_frames, size=N).astype(np.int64)
    sigma_np = np.array([1.0, 1.0])
    search_range = np.array([3.0, 3.0])

    drift_spline = sp.CatmullRomDriftSpline(num_frames, frames_per_bin, D, dtype=torch.float64)
    drift_spline.knots.data.normal_(std=0.1)

    pos = torch.from_numpy(pos_np)
    framenum = torch.from_numpy(framenum_np)
    sigma = torch.from_numpy(sigma_np)

    # Build neighbor list with current drift (using initial drift_spline output)
    drift_per_frame = drift_spline()
    undrifted = pos - drift_per_frame[framenum]
    edge_index = _build_neighbors(undrifted.detach().numpy(), framenum_np, search_range)

    # Compute score and backprop
    score = cost.entropy_score(undrifted, sigma, edge_index)
    score.backward()
    assert drift_spline.knots.grad is not None
    assert drift_spline.knots.grad.shape == drift_spline.knots.shape
    assert drift_spline.knots.grad.abs().sum() > 0  # non-trivial gradient


def test_zero_edges_returns_zero_score():
    """With an empty edge list, all Z_i = 1 and log(Z_i) = 0."""
    undrifted = torch.randn(5, 2, dtype=torch.float64)
    sigma = torch.ones(2, dtype=torch.float64)
    empty = torch.empty(2, 0, dtype=torch.long)
    score = cost.entropy_score(undrifted, sigma, empty).item()
    assert score == 0.0
