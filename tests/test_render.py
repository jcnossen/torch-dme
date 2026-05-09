"""Tests for the pure-torch Gaussian-splat renderer."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torch_dme import render
from torch_dme import render_figure


def _gauss_integral_2d(cx, cy, sigma, H, W):
    """Reference: exact pixel-integrated 2D Gaussian via erf, in numpy."""
    img = np.zeros((H, W), dtype=np.float64)
    inv = 1.0 / (sigma * math.sqrt(2.0))
    px = np.arange(W)
    py = np.arange(H)
    Wx = 0.5 * (
        np.array([math.erf(v) for v in (px + 1 - cx) * inv])
        - np.array([math.erf(v) for v in (px - cx) * inv])
    )
    Wy = 0.5 * (
        np.array([math.erf(v) for v in (py + 1 - cy) * inv])
        - np.array([math.erf(v) for v in (py - cy) * inv])
    )
    img += Wy[:, None] * Wx[None, :]
    return img


def test_single_spot_matches_erf_reference():
    cx, cy, sigma = 12.3, 8.7, 1.5
    H, W = 16, 20
    img = render(
        torch.tensor([[cx, cy]]), (H, W), sigma=sigma, footprint_radius=6.0
    ).cpu().numpy()
    expected = _gauss_integral_2d(cx, cy, sigma, H, W)
    np.testing.assert_allclose(img, expected, atol=1e-5)


def test_total_mass_per_spot_is_intensity():
    """A single spot fully inside the image should integrate to its intensity."""
    H, W = 32, 32
    rng = np.random.default_rng(0)
    pos = rng.uniform(8, 24, size=(5, 2))  # well clear of the borders
    intensities = rng.uniform(0.5, 5.0, size=5)
    img = render(
        torch.tensor(pos),
        (H, W),
        sigma=1.0,
        intensities=torch.tensor(intensities),
        footprint_radius=6.0,
    ).cpu().numpy()
    assert abs(img.sum() - intensities.sum()) < 1e-3


def test_zoom_preserves_total_mass():
    """At higher zoom the same spots should still integrate to the same total."""
    H, W = 16, 16
    pos = torch.tensor([[7.5, 6.25]])
    a = render(pos, (H, W), zoom=1, sigma=1.0).sum().item()
    b = render(pos, (H, W), zoom=4, sigma=1.0).sum().item()
    assert abs(a - b) < 1e-3


def test_per_spot_sigma():
    """Two spots well inside the image with different sigmas: each
    integrates to 1, and the image total is 2."""
    H, W = 64, 64
    pos = torch.tensor([[16.0, 16.0], [48.0, 48.0]])
    sigma = torch.tensor([1.0, 2.5])
    img = render(pos, (H, W), sigma=sigma, footprint_radius=6.0)
    assert abs(img.sum().item() - 2.0) < 1e-3
    # Each spot's footprint should contain ~1 unit; the smaller-sigma spot
    # is more localized, so its peak pixel must exceed the other's peak.
    peak_a = img[8:24, 8:24].max().item()
    peak_b = img[40:56, 40:56].max().item()
    assert peak_a > peak_b


def test_out_of_frame_spot_is_clipped():
    """A spot whose center is well outside the image contributes nothing."""
    H, W = 8, 8
    pos = torch.tensor([[100.0, 100.0]])
    img = render(pos, (H, W), sigma=1.0)
    assert img.abs().max().item() == 0


def test_partially_clipped_spot_loses_only_the_clipped_mass():
    """A spot at (-2, H/2) loses its left tail; the rest stays in image."""
    H, W = 16, 16
    pos = torch.tensor([[-2.0, 8.0]])
    img = render(pos, (H, W), sigma=1.0, footprint_radius=6.0)
    # Tail outside x<0 is large; remaining mass must be < 1, but > 0.
    s = img.sum().item()
    assert 0.0 < s < 1.0


def test_chunking_does_not_change_result():
    rng = np.random.default_rng(0)
    pos = torch.tensor(rng.uniform(2, 30, size=(500, 2)).astype(np.float32))
    big = render(pos, (32, 32), sigma=1.2, chunk_size=10_000).cpu()
    small = render(pos, (32, 32), sigma=1.2, chunk_size=37).cpu()
    torch.testing.assert_close(big, small, atol=1e-5, rtol=0)


def test_empty_input():
    img = render(torch.empty(0, 2), (10, 12))
    assert img.shape == (10, 12)
    assert img.abs().max().item() == 0


def test_render_figure_runs_with_scalebar():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = torch.tensor([[5.0, 6.0], [9.0, 12.0]])
    fig, ax = plt.subplots()
    render_figure(
        pos, (16, 16),
        zoom=4,
        sigma=1.0,
        pixelsize=100.0,
        scalebar_nm=500,
        ax=ax,
        title="test",
    )
    plt.close(fig)
