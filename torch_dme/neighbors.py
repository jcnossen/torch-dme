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

    def __init__(self, chunk_size: int = 4096, verbose: bool = False):
        self.chunk_size = int(chunk_size)
        self.verbose = bool(verbose)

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

    Source points are processed in chunks to keep peak memory bounded — dense
    clusters (e.g. a nanoruler binding site with thousands of co-located
    emissions) can otherwise materialize huge candidate-edge intermediates.

    Args:
        chunk_size: max source points per chunk; the actual chunk size is
            additionally capped so peak candidate count never exceeds
            `peak_candidate_budget`.
        peak_candidate_budget: hard ceiling on raw candidate edges held in a
            single chunk (each one costs ~60 bytes total across the int64 +
            float32 work arrays). Tune down on memory-tight devices.
    """

    def __init__(
        self,
        chunk_size: int = 8192,
        peak_candidate_budget: int = 20_000_000,
        verbose: bool = False,
    ):
        self.chunk_size = int(chunk_size)
        self.peak_candidate_budget = int(peak_candidate_budget)
        self.verbose = bool(verbose)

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

        offsets = torch.cartesian_prod(
            *[torch.arange(-1, 2, device=device, dtype=torch.int64) for _ in range(D)]
        )  # (3^D, D); for D==1 the result is (3,) — reshape to (3, 1)
        if offsets.dim() == 1:
            offsets = offsets.unsqueeze(-1)
        K = offsets.shape[0]

        # 4) Cheap per-source candidate count, K loop avoids materializing (N, K, D).
        src_lens = torch.zeros(N, dtype=torch.int64, device=device)
        for k_idx in range(K):
            off = offsets[k_idx]  # (D,)
            nb_cell_k = cell + off
            in_bounds_k = ((nb_cell_k >= 0) & (nb_cell_k < grid)).all(dim=-1)
            nb_flat_k = (nb_cell_k * strides).sum(-1).clamp_(0, total_cells - 1)
            lens_k = cell_starts[nb_flat_k + 1] - cell_starts[nb_flat_k]
            src_lens += torch.where(in_bounds_k, lens_k, torch.zeros_like(lens_k))

        max_per_source = int(src_lens.max().item()) if N > 0 else 0
        if max_per_source == 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)

        total_candidates = int(src_lens.sum().item())
        avg_per_source = total_candidates / max(N, 1)
        bytes_per_candidate = 8 * 6 + 4 * (D + 1) + 1  # ~6 int64 + diff(D) + d2 + keep

        # Cap chunk size so per-chunk peak candidate count stays under the budget.
        adaptive_cap = max(1, self.peak_candidate_budget // max_per_source)
        chunk = min(self.chunk_size, adaptive_cap, N)

        if self.verbose:
            peak_bytes = chunk * max_per_source * bytes_per_candidate
            est_total_bytes = total_candidates * bytes_per_candidate
            print(
                f"[neighbors] N={N:,}, total_candidates={total_candidates:,} "
                f"(avg {avg_per_source:.1f}, max {max_per_source:,}/source); "
                f"chunk={chunk:,} -> peak ~{peak_bytes/1e9:.2f} GB/chunk, "
                f"~{est_total_bytes/1e9:.2f} GB total work; "
                f"grid {tuple(int(g) for g in grid)} ({total_cells:,} cells)"
            )
        if chunk < 1:
            raise RuntimeError(
                f"GridHashBackend: a single source point has {max_per_source:,} "
                f"candidate neighbors, exceeding peak_candidate_budget="
                f"{self.peak_candidate_budget:,}. Reduce search_range, lower "
                f"maxNeighbors, or raise the budget."
            )

        # 5) Process source points in chunks
        rows_list, cols_list = [], []
        for s_start in range(0, N, chunk):
            s_end = min(s_start + chunk, N)
            M = s_end - s_start
            chunk_cell = cell[s_start:s_end]  # (M, D)

            nb_cell = chunk_cell.unsqueeze(1) + offsets.unsqueeze(0)  # (M, K, D)
            in_bounds = ((nb_cell >= 0) & (nb_cell < grid)).all(dim=-1)  # (M, K)
            nb_cell_flat = (nb_cell * strides).sum(-1).clamp_(0, total_cells - 1)

            starts = cell_starts[nb_cell_flat]  # (M, K)
            ends = cell_starts[nb_cell_flat + 1]
            ends = torch.where(in_bounds, ends, starts)
            lens = ends - starts

            flat_starts = starts.reshape(-1)
            flat_lens = lens.reshape(-1)
            total = int(flat_lens.sum().item())
            if total == 0:
                continue

            seg_starts = flat_starts.repeat_interleave(flat_lens)
            cum = flat_lens.cumsum(0)
            cum_starts = torch.cat(
                [torch.zeros(1, dtype=cum.dtype, device=device), cum[:-1]]
            )
            within = torch.arange(total, device=device, dtype=torch.int64) \
                - cum_starts.repeat_interleave(flat_lens)
            cand_j = sort_idx[seg_starts + within]

            i_per_segment = torch.arange(M, device=device).repeat_interleave(K)
            cand_i_local = i_per_segment.repeat_interleave(flat_lens)

            diff = coords_scaled[cand_i_local + s_start] - coords_scaled[cand_j]
            d2 = diff.pow(2).sum(dim=-1)
            keep = (d2 <= 1.0) & (cand_i_local + s_start != cand_j)
            local_rows = cand_i_local[keep]
            cols_kept = cand_j[keep]
            d2_kept = d2[keep]

            if 0 < max_neighbors < N:
                local_rows, cols_kept = _apply_per_row_topk(
                    local_rows, cols_kept, d2_kept, M, max_neighbors
                )

            rows_list.append(local_rows + s_start)
            cols_list.append(cols_kept)

        if not rows_list:
            return torch.empty(2, 0, dtype=torch.long, device=device)
        return torch.stack([torch.cat(rows_list), torch.cat(cols_list)])


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# ----------------------------------------------------------------------
# Spatial-hash backend (bounded buckets + collision check)
# ----------------------------------------------------------------------


class SpatialHashBackend:
    """Bounded spatial hash (Teschner et al. 2003) with per-candidate
    collision verification.

    `GridHashBackend` ravels cell coordinates into a *dense* flat index, so its
    `cell_starts` table grows with the total number of grid cells. For
    high-resolution / large-FOV / 3D data (e.g. 20 nm cells over 200 μm in 3D
    -> 10^12 cells) that table would be intractable. This backend instead
    hashes cell coordinates into a fixed-size bucket array using the classic
    primed-XOR hash:

        h(c) = (c_0 * p_0) XOR (c_1 * p_1) XOR ... XOR (c_{D-1} * p_{D-1})
        bucket = h & (num_buckets - 1)         # power-of-2 mask

    Memory is O(num_buckets + N) regardless of grid resolution. Different
    cells can hash to the same bucket; we keep a per-point dense raveled cell
    index and reject candidates whose cell index doesn't match the queried
    cell during the distance scan (the "collision check"). This mirrors the
    CUDA implementation in `vkgame/python/particlesim.py`.

    Args:
        num_buckets: hash-table size; auto-set to next_pow2(N) if None.
            Must be a power of 2.
        chunk_size, peak_candidate_budget, verbose: see GridHashBackend.
    """

    # Large odd primes; from Teschner et al. 2003. Extra entries cover D > 3
    # in case anyone wants to embed extra discriminating axes.
    _PRIMES = (73856093, 19349663, 83492791, 41202277, 12379193)

    def __init__(
        self,
        num_buckets: int | None = None,
        chunk_size: int = 8192,
        peak_candidate_budget: int = 20_000_000,
        verbose: bool = False,
    ):
        if num_buckets is not None and (num_buckets & (num_buckets - 1)):
            raise ValueError(f"num_buckets must be a power of 2; got {num_buckets}")
        self.num_buckets = num_buckets
        self.chunk_size = int(chunk_size)
        self.peak_candidate_budget = int(peak_candidate_budget)
        self.verbose = bool(verbose)

    @staticmethod
    def _hash_cells(cells: Tensor, primes: Tensor) -> Tensor:
        """Primed-XOR hash on cell coordinates. cells: (..., D), primes: (D,)."""
        h = cells[..., 0] * primes[0]
        for d in range(1, cells.shape[-1]):
            h = torch.bitwise_xor(h, cells[..., d] * primes[d])
        return h

    def query(self, coords_scaled: Tensor, max_neighbors: int = -1) -> Tensor:
        N, D = coords_scaled.shape
        device = coords_scaled.device
        if N == 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)
        if D > len(self._PRIMES):
            raise NotImplementedError(
                f"SpatialHashBackend supports up to {len(self._PRIMES)} dims; got D={D}"
            )

        nbins = self.num_buckets if self.num_buckets is not None else max(64, _next_pow2(N))
        mask = nbins - 1

        # Cell coords, shifted to non-negative so the hash is stable.
        cell = coords_scaled.floor().to(torch.int64)
        cell -= cell.min(dim=0).values

        # Dense raveled cell index — used only for the collision check.
        # int64 supports up to ~10^18 cells, enough for any practical case.
        grid = (cell.max(dim=0).values + 1).clamp(min=1)
        strides_list: list[int] = []
        s = 1
        for d in range(D - 1, -1, -1):
            strides_list.append(s)
            s *= int(grid[d].item())
        strides = torch.tensor(list(reversed(strides_list)), device=device, dtype=torch.int64)
        cell_flat = (cell * strides).sum(-1)  # (N,)

        primes = torch.tensor(self._PRIMES[:D], dtype=torch.int64, device=device)

        # Hash + sort by bucket
        bucket = self._hash_cells(cell, primes) & mask  # (N,)
        sort_idx = bucket.argsort()
        sorted_bucket = bucket[sort_idx]
        sorted_cell_flat = cell_flat[sort_idx]
        bucket_starts = torch.searchsorted(
            sorted_bucket, torch.arange(nbins + 1, device=device, dtype=torch.int64)
        )  # (nbins + 1,)

        offsets = torch.cartesian_prod(
            *[torch.arange(-1, 2, device=device, dtype=torch.int64) for _ in range(D)]
        )
        if offsets.dim() == 1:
            offsets = offsets.unsqueeze(-1)
        K = offsets.shape[0]

        # Cheap upper-bound per-source candidate count (overcounts because of
        # bucket collisions; that's fine for sizing chunks).
        src_lens = torch.zeros(N, dtype=torch.int64, device=device)
        for k_idx in range(K):
            off = offsets[k_idx]
            nb_cell_k = cell + off
            nb_bucket_k = self._hash_cells(nb_cell_k, primes) & mask
            src_lens += bucket_starts[nb_bucket_k + 1] - bucket_starts[nb_bucket_k]

        max_per_source = int(src_lens.max().item())
        if max_per_source == 0:
            return torch.empty(2, 0, dtype=torch.long, device=device)

        total_candidates = int(src_lens.sum().item())
        avg_per_source = total_candidates / max(N, 1)
        # +1 int64 for cell_flat collision-check column relative to GridHash.
        bytes_per_candidate = 8 * 7 + 4 * (D + 1) + 1

        adaptive_cap = max(1, self.peak_candidate_budget // max_per_source)
        chunk = min(self.chunk_size, adaptive_cap, N)

        if self.verbose:
            peak_bytes = chunk * max_per_source * bytes_per_candidate
            est_total_bytes = total_candidates * bytes_per_candidate
            print(
                f"[neighbors] N={N:,}, num_buckets={nbins:,}, "
                f"total_candidates={total_candidates:,} (avg {avg_per_source:.1f}, "
                f"max {max_per_source:,}/source); chunk={chunk:,} -> "
                f"peak ~{peak_bytes/1e9:.2f} GB/chunk, "
                f"~{est_total_bytes/1e9:.2f} GB total work; "
                f"grid {tuple(int(g) for g in grid)}"
            )

        rows_list, cols_list = [], []
        for s_start in range(0, N, chunk):
            s_end = min(s_start + chunk, N)
            M = s_end - s_start
            chunk_cell = cell[s_start:s_end]  # (M, D)

            nb_cell = chunk_cell.unsqueeze(1) + offsets.unsqueeze(0)  # (M, K, D)
            nb_bucket = self._hash_cells(nb_cell, primes) & mask  # (M, K)
            nb_cell_flat = (nb_cell * strides).sum(-1)  # (M, K)

            starts = bucket_starts[nb_bucket]
            ends = bucket_starts[nb_bucket + 1]
            lens = ends - starts

            flat_starts = starts.reshape(-1)
            flat_lens = lens.reshape(-1)
            flat_nb_cell_flat = nb_cell_flat.reshape(-1)

            total = int(flat_lens.sum().item())
            if total == 0:
                continue

            seg_starts = flat_starts.repeat_interleave(flat_lens)
            cum = flat_lens.cumsum(0)
            cum_starts = torch.cat(
                [torch.zeros(1, dtype=cum.dtype, device=device), cum[:-1]]
            )
            within = torch.arange(total, device=device, dtype=torch.int64) \
                - cum_starts.repeat_interleave(flat_lens)
            cand_sorted_idx = seg_starts + within
            cand_j = sort_idx[cand_sorted_idx]
            cand_cell_flat = sorted_cell_flat[cand_sorted_idx]
            expected_cell_flat = flat_nb_cell_flat.repeat_interleave(flat_lens)

            i_per_segment = torch.arange(M, device=device).repeat_interleave(K)
            cand_i_local = i_per_segment.repeat_interleave(flat_lens)

            # Collision check: candidate's actual cell must equal the queried cell.
            collision_ok = cand_cell_flat == expected_cell_flat
            diff = coords_scaled[cand_i_local + s_start] - coords_scaled[cand_j]
            d2 = diff.pow(2).sum(dim=-1)
            keep = collision_ok & (d2 <= 1.0) & (cand_i_local + s_start != cand_j)
            local_rows = cand_i_local[keep]
            cols_kept = cand_j[keep]
            d2_kept = d2[keep]

            if 0 < max_neighbors < N:
                local_rows, cols_kept = _apply_per_row_topk(
                    local_rows, cols_kept, d2_kept, M, max_neighbors
                )

            rows_list.append(local_rows + s_start)
            cols_list.append(cols_kept)

        if not rows_list:
            return torch.empty(2, 0, dtype=torch.long, device=device)
        return torch.stack([torch.cat(rows_list), torch.cat(cols_list)])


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
