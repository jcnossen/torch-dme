"""Entropy-bound cost for DME.

Mirrors the C++ reference at jcnossen/drift-estimation `DriftEstimation.cu`
(`UpdateDeltas_ConstCRLB`, `UpdateDeltas_PerSpotCRLB`). Same-frame pairs are
assumed to have already been filtered out at neighbor-list build time, so
this function just iterates the edge list directly.

Score = sum_i log(Z_i) = -entropy_bound * N (per the paper). The C++
reference accumulates the unnormalized sum so that step_init=1e-6 gives
sensible knot updates regardless of N — we match that convention here.
The optimizer ascends `score`, equivalent to descending the entropy bound.
"""
from __future__ import annotations

import torch
from torch import Tensor


def kl_divergence(
    diff: Tensor,
    sigma_i: Tensor | None,
    sigma_j: Tensor,
    *,
    per_spot: bool,
) -> Tensor:
    """Pairwise KL divergence D_KL(p_i || p_j) between Gaussians with diagonal Σ.

    Args:
        diff: (E, D) — `undrifted_i - undrifted_j`.
        sigma_i: (E, D) per-spot σ at i; ignored when `per_spot=False`.
        sigma_j: (D,) for const CRLB, or (E, D) for per-spot.
        per_spot: if True, use the asymmetric per-spot formula; else the
            constant-CRLB simplification (variance terms cancel).

    Returns: (E,) scalar KL per edge.
    """
    if per_spot:
        ratio2 = (sigma_i / sigma_j) ** 2  # (E, D)
        trace = ratio2.sum(-1)
        log_det = ratio2.prod(-1).log()
        K = diff.shape[-1]
        return 0.5 * (trace - log_det + ((diff / sigma_j) ** 2).sum(-1) - K)
    return 0.5 * ((diff / sigma_j) ** 2).sum(-1)


def entropy_score(
    undrifted: Tensor,
    sigma_or_crlb: Tensor,
    edge_index: Tensor,
    *,
    per_spot_crlb: bool = False,
) -> Tensor:
    """DME entropy-bound score: sum_i log(Z_i).

    Args:
        undrifted: (N, D) — positions with the current drift estimate removed.
            Differentiable: backprop through this (and through the drift
            spline that produced it) yields the spline-knot gradient.
        sigma_or_crlb: (D,) for constant CRLB, or (N, D) for per-spot CRLB.
        edge_index: (2, E) directed (i, j) pairs, with i != j and same-frame
            already filtered. Each undirected pair appears twice.
        per_spot_crlb: select between the constant-CRLB and per-spot KL forms.

    Returns: scalar score; gradient ascent maximizes it.
    """
    N = undrifted.shape[0]
    device = undrifted.device
    dtype = undrifted.dtype

    if edge_index.shape[1] == 0:
        return torch.zeros((), device=device, dtype=dtype)

    i = edge_index[0]
    j = edge_index[1]
    diff = undrifted[i] - undrifted[j]  # (E, D)

    if per_spot_crlb:
        if sigma_or_crlb.dim() != 2 or sigma_or_crlb.shape[0] != N:
            raise ValueError(
                f"per_spot_crlb=True requires sigma of shape (N, D); "
                f"got {tuple(sigma_or_crlb.shape)}"
            )
        sigma_i = sigma_or_crlb[i]
        sigma_j = sigma_or_crlb[j]
        d_kl = kl_divergence(diff, sigma_i, sigma_j, per_spot=True)
    else:
        if sigma_or_crlb.dim() != 1 or sigma_or_crlb.shape[0] != undrifted.shape[1]:
            raise ValueError(
                f"per_spot_crlb=False requires sigma of shape (D,); "
                f"got {tuple(sigma_or_crlb.shape)}"
            )
        d_kl = kl_divergence(diff, None, sigma_or_crlb, per_spot=False)

    contributions = (-d_kl).exp()  # (E,)

    Z = torch.ones(N, device=device, dtype=dtype)
    Z = Z.scatter_add(0, i, contributions)

    return Z.log().sum()
