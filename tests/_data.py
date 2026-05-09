"""Shared synthetic-data helpers for tests."""
from __future__ import annotations

import numpy as np
import torch


def simulate_random_walk(
    num_frames: int,
    num_sites: int,
    drift_step_std: float,
    crlb: tuple[float, ...],
    fov: tuple[float, ...],
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate localizations + a known random-walk drift trace.

    Each binding site emits in every frame; the observation is
        obs = site_pos + drift[frame] + Gaussian(0, crlb).

    Returns (positions, framenum, crlb_per_spot, true_drift).
    """
    rng = np.random.default_rng(seed)
    D = len(crlb)

    steps = rng.normal(0.0, drift_step_std, size=(num_frames, D))
    drift = np.cumsum(steps, axis=0)
    drift -= drift.mean(axis=0, keepdims=True)

    sites = rng.uniform(low=[0.0] * D, high=fov, size=(num_sites, D))
    site_idx = np.tile(np.arange(num_sites), num_frames)
    framenum = np.repeat(np.arange(num_frames), num_sites)
    true_pos = sites[site_idx]
    obs = true_pos + drift[framenum] + rng.normal(0.0, crlb, size=true_pos.shape)
    crlb_per_spot = np.tile(np.array(crlb), (obs.shape[0], 1))

    return (
        obs.astype(np.float32),
        framenum.astype(np.int64),
        crlb_per_spot.astype(np.float32),
        drift.astype(np.float32),
    )


def drift_rmsd(estimated, true_drift: np.ndarray) -> np.ndarray:
    """Per-axis RMSD between estimated and true drift, both centered to zero mean."""
    if isinstance(estimated, torch.Tensor):
        est = estimated.detach().cpu().numpy()
    else:
        est = np.asarray(estimated)
    est = est.astype(np.float64)
    est = est - est.mean(axis=0, keepdims=True)
    truth = true_drift.astype(np.float64)
    truth = truth - truth.mean(axis=0, keepdims=True)
    diff = est - truth
    return np.sqrt((diff ** 2).mean(axis=0))
