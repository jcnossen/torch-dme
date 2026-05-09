"""Tests for the neighbor backends and NeighborList wrapper.

Strategy: build a tiny ground-truth set via O(N^2) numpy and compare. Both
backends must produce the same set of (i, j) pairs (order-independent).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from torch_dme import neighbors as nb


def _naive_pairs(coords: np.ndarray, max_neighbors: int = -1) -> set[tuple[int, int]]:
    """All (i, j) with i != j and ||coords[i] - coords[j]||_2 <= 1.

    If `max_neighbors > 0`, only the closest `max_neighbors` per source are kept.
    """
    N = coords.shape[0]
    pairs: list[tuple[int, int, float]] = []
    for i in range(N):
        d2 = ((coords[i] - coords) ** 2).sum(-1)
        d2[i] = np.inf
        idx = np.where(d2 <= 1.0)[0]
        if 0 < max_neighbors < N:
            idx = idx[np.argsort(d2[idx])[:max_neighbors]]
        for j in idx:
            pairs.append((i, int(j), float(d2[j])))
    return {(i, j) for (i, j, _) in pairs}


def _edges_to_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
    return {(int(i), int(j)) for i, j in edge_index.t().tolist()}


@pytest.fixture(params=[2, 3])
def dim(request):
    return request.param


@pytest.fixture(params=["bf", "grid", "hash"])
def backend(request):
    if request.param == "bf":
        return nb.BruteForceBackend(chunk_size=64)
    if request.param == "grid":
        return nb.GridHashBackend()
    return nb.SpatialHashBackend(num_buckets=128)


def _random_coords(N: int, D: int, seed: int = 0, scale: float = 5.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-scale, scale, size=(N, D)).astype(np.float64)


# ---------------------------------------------------------------------
# Backend correctness
# ---------------------------------------------------------------------


def test_brute_force_matches_naive(dim):
    coords = _random_coords(80, dim, seed=1)
    expected = _naive_pairs(coords)
    edges = nb.BruteForceBackend(chunk_size=17).query(torch.from_numpy(coords))
    assert _edges_to_set(edges) == expected


def test_grid_hash_matches_naive(dim):
    coords = _random_coords(80, dim, seed=2)
    expected = _naive_pairs(coords)
    edges = nb.GridHashBackend().query(torch.from_numpy(coords))
    assert _edges_to_set(edges) == expected


def test_backends_agree(dim, backend):
    coords = _random_coords(150, dim, seed=3)
    bf = nb.BruteForceBackend().query(torch.from_numpy(coords))
    other = backend.query(torch.from_numpy(coords))
    assert _edges_to_set(bf) == _edges_to_set(other)


def test_max_neighbors_cap_brute_force(dim):
    # Pack points densely so most have many neighbors; verify the cap.
    coords = _random_coords(60, dim, seed=4, scale=2.0)
    cap = 3
    edges = nb.BruteForceBackend().query(torch.from_numpy(coords), max_neighbors=cap)
    rows = edges[0].tolist()
    counts = {i: rows.count(i) for i in set(rows)}
    assert max(counts.values(), default=0) <= cap

    expected = _naive_pairs(coords, max_neighbors=cap)
    assert _edges_to_set(edges) == expected


def test_max_neighbors_cap_grid_hash(dim):
    coords = _random_coords(60, dim, seed=5, scale=2.0)
    cap = 3
    edges = nb.GridHashBackend().query(torch.from_numpy(coords), max_neighbors=cap)
    expected = _naive_pairs(coords, max_neighbors=cap)
    assert _edges_to_set(edges) == expected


def test_spatial_hash_matches_naive(dim):
    coords = _random_coords(80, dim, seed=6)
    expected = _naive_pairs(coords)
    edges = nb.SpatialHashBackend(num_buckets=64).query(torch.from_numpy(coords))
    assert _edges_to_set(edges) == expected


def test_spatial_hash_max_neighbors_cap(dim):
    coords = _random_coords(60, dim, seed=7, scale=2.0)
    cap = 3
    edges = nb.SpatialHashBackend(num_buckets=128).query(
        torch.from_numpy(coords), max_neighbors=cap
    )
    expected = _naive_pairs(coords, max_neighbors=cap)
    assert _edges_to_set(edges) == expected


def test_spatial_hash_collision_rejection(dim):
    """With a tiny bucket count almost every cell collides; collision check
    must still produce the correct pair set."""
    coords = _random_coords(120, dim, seed=8, scale=3.0)
    expected = _naive_pairs(coords)
    edges = nb.SpatialHashBackend(num_buckets=4).query(torch.from_numpy(coords))
    assert _edges_to_set(edges) == expected


def test_spatial_hash_rejects_non_power_of_two_buckets():
    with pytest.raises(ValueError):
        nb.SpatialHashBackend(num_buckets=100)


def test_empty_input(dim, backend):
    coords = torch.zeros(0, dim)
    edges = backend.query(coords)
    assert edges.shape == (2, 0)


# ---------------------------------------------------------------------
# NeighborList: same-frame filter + rebuild trigger
# ---------------------------------------------------------------------


def test_neighbor_list_filters_same_frame():
    # 4 points, two frames: spots 0,1 in frame 0; 2,3 in frame 1.
    # All pairwise distances < 1 in scaled space, so naively every i!=j pair is a neighbor.
    coords = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [0.1, 0.1]])
    framenum = torch.tensor([0, 0, 1, 1])
    drift = torch.zeros(2, 2)
    search_range = torch.tensor([1.0, 1.0])

    nl = nb.NeighborList()
    nl.build(coords, framenum, drift, search_range)
    pairs = _edges_to_set(nl.edge_index)

    # Only cross-frame pairs should remain
    expected = set()
    for i, j in itertools.permutations(range(4), 2):
        if framenum[i] != framenum[j]:
            expected.add((i, j))
    assert pairs == expected


def test_needs_rebuild_trigger():
    coords = torch.randn(10, 2)
    framenum = torch.arange(10) % 3
    drift = torch.zeros(3, 2)
    search_range = torch.tensor([1.0, 1.0])

    nl = nb.NeighborList()
    assert nl.needs_rebuild(drift) is True  # no list built yet

    nl.build(coords, framenum, drift, search_range)
    # No drift change -> no rebuild
    assert nl.needs_rebuild(drift) is False
    # Small change well below half-range -> still no rebuild
    assert nl.needs_rebuild(drift + 0.4) is False
    # Change above half-range -> rebuild needed
    assert nl.needs_rebuild(drift + 0.51) is True


def test_anisotropic_search_range_rescales_correctly():
    # Points stretched along x; with isotropic radius=1 most are out of range,
    # but with search_range = (5, 1) the same points become near-neighbors.
    coords = torch.tensor([[0.0, 0.0], [3.0, 0.0], [0.0, 0.5]])
    framenum = torch.tensor([0, 1, 2])
    drift = torch.zeros(3, 2)

    iso = nb.NeighborList()
    iso.build(coords, framenum, drift, torch.tensor([1.0, 1.0]))
    iso_pairs = _edges_to_set(iso.edge_index)

    aniso = nb.NeighborList()
    aniso.build(coords, framenum, drift, torch.tensor([5.0, 1.0]))
    aniso_pairs = _edges_to_set(aniso.edge_index)

    # Iso: only (0,2)/(2,0) are within radius 1 of each other.
    assert iso_pairs == {(0, 2), (2, 0)}
    # Aniso (rescaling by (5,1)): (0,1) becomes (0.6, 0), so |.|=0.6 -> in range. So all pairs match.
    assert aniso_pairs == {
        (0, 1), (1, 0),
        (0, 2), (2, 0),
        (1, 2), (2, 1),
    }
