"""Synthetic SMLM dataset simulators useful for examples and benchmarks.

Two generators:

  * `random_walk_drift(num_frames, dims, step_std)` — Brownian drift trace.
  * `simulate_nanorulers(...)` — DNA-origami-style nanoruler dataset:
        a number of paired (or N-way) binding sites scattered in the FOV,
        each emitting Bernoulli-distributed blinks per frame. Each blink
        is one localization, perturbed by Gaussian CRLB noise and offset
        by the per-frame drift.
"""
from __future__ import annotations

import numpy as np


def random_walk_drift(
    num_frames: int, dims: int, step_std: float, *, seed: int = 0
) -> np.ndarray:
    """Mean-zero random-walk drift, shape (num_frames, dims)."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, step_std, size=(num_frames, dims))
    drift = np.cumsum(steps, axis=0)
    drift -= drift.mean(axis=0, keepdims=True)
    return drift.astype(np.float32)


def simulate_nanorulers(
    num_frames: int,
    num_rulers: int,
    *,
    sites_per_ruler: int = 2,
    site_separation: float = 0.08,  # same units as `crlb` and `fov`
    blink_rate: float = 0.005,  # P(blink) per (site, frame)
    crlb: tuple[float, ...] = (0.012, 0.012),
    fov: tuple[float, ...] = (10.0, 10.0),
    drift: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a nanoruler SMLM experiment.

    Each nanoruler is a line segment of `sites_per_ruler` evenly-spaced
    binding sites. Rulers are placed uniformly in `fov`, with random
    orientations. Blinks are Bernoulli per (site, frame).

    Args:
        num_frames: total frames in the experiment.
        num_rulers: number of nanorulers in the FOV.
        sites_per_ruler: emitters per ruler (2 = origami pair).
        site_separation: end-to-end ruler length.
        blink_rate: P(blink) per site per frame.
        crlb: per-axis localization precision (Gaussian σ).
        fov: per-axis field-of-view extent.
        drift: (num_frames, D) per-frame drift; zero-init if None.
        seed: rng seed.

    Returns:
        positions:     (N, D) float32 — observed localizations
        framenum:      (N,)  int64
        crlb_per_spot: (N, D) float32
        true_drift:    (num_frames, D) float32 (= input or zeros)
        sites:         (num_rulers * sites_per_ruler, D) float32 — true
                       binding-site positions (useful for visualization).
    """
    rng = np.random.default_rng(seed)
    D = len(crlb)
    if len(fov) != D:
        raise ValueError(f"fov must have {D} elements; got {fov}")
    if drift is None:
        drift = np.zeros((num_frames, D), dtype=np.float32)
    drift = np.asarray(drift, dtype=np.float32)
    if drift.shape != (num_frames, D):
        raise ValueError(f"drift must be ({num_frames}, {D}); got {drift.shape}")

    # Ruler centers and orientations
    centers = rng.uniform(low=[0.0] * D, high=fov, size=(num_rulers, D))
    if D == 2:
        angles = rng.uniform(0.0, 2.0 * np.pi, size=num_rulers)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    else:
        # Uniform on the unit sphere via normal-then-normalize.
        directions = rng.normal(size=(num_rulers, D))
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)

    if sites_per_ruler < 1:
        raise ValueError("sites_per_ruler must be >= 1")
    if sites_per_ruler == 1:
        offsets = np.zeros(1, dtype=np.float64)
    else:
        offsets = np.linspace(-site_separation / 2.0, site_separation / 2.0, sites_per_ruler)

    # (num_rulers, sites_per_ruler, D)
    sites = centers[:, None, :] + offsets[None, :, None] * directions[:, None, :]
    sites = sites.reshape(-1, D)
    num_sites = sites.shape[0]

    # Per-site blink draws. Avoids a (num_sites, num_frames) array for big inputs.
    site_chunks: list[np.ndarray] = []
    frame_chunks: list[np.ndarray] = []
    for s in range(num_sites):
        n_blinks = int(rng.binomial(num_frames, blink_rate))
        if n_blinks == 0:
            continue
        frames = rng.choice(num_frames, size=n_blinks, replace=False)
        site_chunks.append(np.full(n_blinks, s, dtype=np.int64))
        frame_chunks.append(frames.astype(np.int64))

    if not site_chunks:
        empty = np.zeros((0, D), dtype=np.float32)
        return (
            empty,
            np.zeros(0, dtype=np.int64),
            empty,
            drift.astype(np.float32),
            sites.astype(np.float32),
        )

    site_idx_all = np.concatenate(site_chunks)
    frame_idx_all = np.concatenate(frame_chunks)
    N = site_idx_all.shape[0]

    true_pos = sites[site_idx_all]
    obs = true_pos + drift[frame_idx_all] + rng.normal(0.0, crlb, size=(N, D))
    crlb_per_spot = np.tile(np.asarray(crlb, dtype=np.float32), (N, 1))

    return (
        obs.astype(np.float32),
        frame_idx_all.astype(np.int64),
        crlb_per_spot,
        drift.astype(np.float32),
        sites.astype(np.float32),
    )
