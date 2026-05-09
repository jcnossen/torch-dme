"""Spatial-neighbor search backends and NeighborList wrapper for DME.

Two pure-PyTorch backends (no external deps):
  - BruteForceBackend: chunked cdist. For tests and small N.
  - GridHashBackend: uniform grid cell-list. Production path.

The C++ reference (`KDTree.h::AddPointsInEllipsoidToList`) tests
`((p_i - p_j) / radius).sqLength() <= 1`, i.e. an axis-rescaled Euclidean ball.
Both backends here adopt the same convention: callers pre-divide coordinates
by the per-axis search range, and the backends query unit Euclidean radius.

Same-frame pairs are filtered out at build time, matching
`NeighborList::Build` in the C++ which passes `framenum[i] != framenum[j]`
as the construction-time filter.
"""
from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor


class NeighborBackend(Protocol):
    """Backend that returns (i, j) pairs within unit Euclidean radius.

    `coords_scaled` is already divided by the per-axis search range.
    Returns a COO-style edge tensor of shape (2, E) with i != j on every column.
    `max_neighbors > 0` caps each source to its closest k neighbors; <= 0 disables.
    """

    def query(self, coords_scaled: Tensor, max_neighbors: int = -1) -> Tensor: ...


# ----------------------------------------------------------------------
# Brute-force backend
# ----------------------------------------------------------------------


class BruteForceBackend:
    """Chunked-cdist neighbor search. Memory: chunk_size * N * 4 bytes per chunk."""

    def __init__(self, chunk_size: int = 4096):
        self.chunk_size = int(chunk_size)

    def query(self, coords_scaled: Tensor, max_neighbors: int = -1) -> Tensor:
        N = coords_scaled.shape[0]
        if N == 0:
            return torch.empty(2, 0, dtype=torch.long, device=coords_scaled.device)
        device = coords_scaled.device

        rows_list, cols_list = [], []
        for s in range(0, N, self.chunk_size):
            e = min(s + self.chunk_size, N)
            chunk = coords_scaled[s:e]
            d2 = torch.cdist(chunk, coords_scaled, p=2).pow(2)  # (M, N)

            # exclude self-pairs by setting diagonal entries to +inf
            m = e - s
            local_rows = torch.arange(m, device=device)
            global_rows = local_rows + s
            d2[local_rows, global_rows] = float("inf")

            if 0 < max_neighbors < N:
                topk_d2, topk_idx = d2.topk(max_neighbors, dim=1, largest=False)
                mask = topk_d2 <= 1.0
                lr, kpos = mask.nonzero(as_tuple=True)
                rows_list.append(lr + s)
                cols_list.append(topk_idx[lr, kpos])
            else:
                mask = d2 <= 1.0
                lr, cols = mask.nonzero(as_tuple=True)
                rows_list.append(lr + s)
                cols_list.append(cols)

        rows = torch.cat(rows_list) if rows_list else torch.empty(0, dtype=torch.long, device=device)
        cols = torch.cat(cols_list) if cols_list else torch.empty(0, dtype=torch.long, device=device)
        return torch.stack([rows, cols])


# ----------------------------------------------------------------------
# Grid-hash backend (uniform cell-list)
# ----------------------------------------------------------------------


class GridHashBackend:
    """Uniform grid cell-list. In rescaled coords (radius=1) cells have edge 1,
    so candidate neighbors are in the 3^D cells centered on each query point.
    """

    def query(self, coords_scaled: Tensor, max_neighbors: int = -1) -> Tensor:
        N, D = coords_scaled.shape
        device = coords_scaled.device
        if N == 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)

        # 1) Cell coord per point (shifted so all non-negative)
        cell = coords_scaled.floor().to(torch.int64)
        cell -= cell.min(dim=0).values
        grid = (cell.max(dim=0).values + 1).clamp(min=1)  # cells per axis (D,)

        # 2) Strides for raveling D-dim cell coords to a flat index
        strides_list = []
        s = 1
        for d in range(D - 1, -1, -1):
            strides_list.append(s)
            s *= int(grid[d].item())
        strides = torch.tensor(list(reversed(strides_list)), device=device, dtype=torch.int64)
        total_cells = s

        cell_flat = (cell * strides).sum(-1)  # (N,)

        # 3) Sort points by cell, build per-cell start pointers
        sort_idx = cell_flat.argsort()
        sorted_cell = cell_flat[sort_idx]
        cell_starts = torch.searchsorted(
            sorted_cell, torch.arange(total_cells + 1, device=device, dtype=torch.int64)
        )  # (total_cells + 1,)

        # 4) For each point, gather the 3^D neighbor cells
        offsets = torch.cartesian_prod(
            *[torch.arange(-1, 2, device=device, dtype=torch.int64) for _ in range(D)]
        )  # (3^D, D); for D==1 the result is (3,) — reshape to (3, 1)
        if offsets.dim() == 1:
            offsets = offsets.unsqueeze(-1)
        K = offsets.shape[0]

        nb_cell = cell.unsqueeze(1) + offsets.unsqueeze(0)  # (N, K, D)
        in_bounds = ((nb_cell >= 0) & (nb_cell < grid)).all(dim=-1)  # (N, K)
        nb_cell_flat = (nb_cell * strides).sum(-1).clamp_(0, total_cells - 1)  # (N, K)

        starts = cell_starts[nb_cell_flat]  # (N, K)
        ends = cell_starts[nb_cell_flat + 1]
        # Zero out ranges for out-of-bounds neighbor cells
        ends = torch.where(in_bounds, ends, starts)
        lens = ends - starts  # (N, K)

        # 5) Expand the (point, cell) pairs into a flat list of candidate edges.
        flat_starts = starts.reshape(-1)
        flat_lens = lens.reshape(-1)
        total = int(flat_lens.sum().item())
        if total == 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)

        # Each (point, cell) segment expands to `len` candidates.
        # The candidate's index into the sorted array is start + within-segment offset.
        seg_starts = flat_starts.repeat_interleave(flat_lens)  # (total,)
        cum = flat_lens.cumsum(0)
        cum_starts = torch.cat([torch.zeros(1, dtype=cum.dtype, device=device), cum[:-1]])
        within = torch.arange(total, device=device, dtype=torch.int64) - cum_starts.repeat_interleave(flat_lens)
        cand_sorted_idx = seg_starts + within
        cand_j = sort_idx[cand_sorted_idx]  # back to original point index

        # Map each candidate back to its source point i.
        i_per_segment = torch.arange(N, device=device).repeat_interleave(K)  # (N*K,)
        cand_i = i_per_segment.repeat_interleave(flat_lens)  # (total,)

        # 6) Distance threshold + drop self-pairs
        diff = coords_scaled[cand_i] - coords_scaled[cand_j]
        d2 = diff.pow(2).sum(dim=-1)
        keep = (d2 <= 1.0) & (cand_i != cand_j)
        rows = cand_i[keep]
        cols = cand_j[keep]
        d2_kept = d2[keep]

        if 0 < max_neighbors < N:
            rows, cols = _apply_per_row_topk(rows, cols, d2_kept, N, max_neighbors)

        return torch.stack([rows, cols])


def _apply_per_row_topk(
    rows: Tensor, cols: Tensor, d2: Tensor, N: int, max_neighbors: int
) -> tuple[Tensor, Tensor]:
    """Keep the closest `max_neighbors` per source row. Returns reduced (rows, cols)."""
    if rows.numel() == 0:
        return rows, cols
    device = rows.device
    # Sort primarily by row, secondarily by d2 ascending.
    # Build a single key safe against d2 overflow:
    # We only need stable per-row ordering by d2; using (row, d2) lexicographic.
    order = torch.argsort(rows * (d2.max() + 1.0) + d2)
    rows_s = rows[order]
    cols_s = cols[order]
    # Per-row rank: edges with the same row are now contiguous; rank = i - first(row).
    # Find the first index per row.
    row_starts = torch.searchsorted(
        rows_s, torch.arange(N, device=device, dtype=rows_s.dtype)
    )
    edge_rank = torch.arange(rows_s.numel(), device=device) - row_starts[rows_s]
    keep = edge_rank < max_neighbors
    return rows_s[keep], cols_s[keep]


# ----------------------------------------------------------------------
# NeighborList wrapper
# ----------------------------------------------------------------------


class NeighborList:
    """Holds a built neighbor list along with the drift snapshot used to build it.

    Mirrors C++ `LocalizationDriftEstimator::nblist` + `nbListDrift` semantics.
    """

    def __init__(self, backend: NeighborBackend | None = None):
        self.backend: NeighborBackend = backend if backend is not None else BruteForceBackend()
        self.edge_index: Tensor | None = None  # (2, E) int64
        self.build_drift: Tensor | None = None  # (F, D) float, snapshot at build time
        self.search_range: Tensor | None = None  # (D,) float

    @property
    def num_edges(self) -> int:
        return 0 if self.edge_index is None else int(self.edge_index.shape[1])

    def needs_rebuild(self, drift_per_frame: Tensor) -> bool:
        """Match C++ `UpdateNeighbors` rebuild test: rebuild if max(|Δdrift| / search_range) >= 0.5."""
        if self.edge_index is None or self.build_drift is None or self.search_range is None:
            return True
        delta = (drift_per_frame - self.build_drift).abs()
        return bool(((delta / self.search_range).amax() >= 0.5).item())

    def build(
        self,
        undrifted: Tensor,
        framenum: Tensor,
        drift_per_frame: Tensor,
        search_range: Tensor,
        max_neighbors: int = -1,
    ) -> None:
        """Build (or rebuild) the neighbor list.

        Args:
            undrifted: (N, D) localizations with current drift removed.
            framenum:  (N,) int frame index per localization.
            drift_per_frame: (F, D) — snapshot stored for the rebuild trigger.
            search_range: (D,) per-axis radius (typically 3 * crlb_mean).
            max_neighbors: per-source cap; <=0 disables.
        """
        scaled = undrifted / search_range
        edges = self.backend.query(scaled, max_neighbors=max_neighbors)
        if edges.shape[1] > 0:
            i, j = edges[0], edges[1]
            keep = framenum[i] != framenum[j]
            edges = edges[:, keep]
        self.edge_index = edges
        self.build_drift = drift_per_frame.detach().clone()
        self.search_range = search_range.detach().clone()
