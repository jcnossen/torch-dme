"""Plot helpers for tests. Saves drift comparison figures to tests/_plots/."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt
import numpy as np


PLOT_DIR = Path(__file__).parent / "_plots"
PLOT_DIR.mkdir(exist_ok=True)


def _center(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=0, keepdims=True)


def save_drift_comparison(
    name: str,
    true_drift: np.ndarray,
    traces: Iterable[tuple[str, np.ndarray]],
    *,
    crlb: tuple[float, ...] | None = None,
    title: str | None = None,
) -> Path:
    """Plot true drift + one or more recovered traces, save as JPEG.

    Args:
        name: file stem (no extension); saved as `_plots/<name>.jpg`.
        true_drift: (F, D) ground truth.
        traces: list of (label, drift_array_FxD) tuples to overlay.
        crlb: optional per-axis CRLB to annotate ±CRLB band.
        title: optional figure title.
    """
    true_c = _center(true_drift)
    F, D = true_c.shape
    axis_names = ["X", "Y", "Z"][:D]

    fig, axes = plt.subplots(D, 1, sharex=True, figsize=(10, 2.5 * D), dpi=110)
    if D == 1:
        axes = [axes]

    for d in range(D):
        ax = axes[d]
        ax.plot(true_c[:, d], color="black", linewidth=2.0, label="true", zorder=10)
        for label, trace in traces:
            tc = _center(np.asarray(trace, dtype=np.float64))
            ax.plot(tc[:, d], linewidth=1.4, alpha=0.85, label=label)
        if crlb is not None:
            ax.axhspan(-crlb[d], crlb[d], color="gray", alpha=0.12, label="±CRLB" if d == 0 else None)
        ax.set_ylabel(f"drift {axis_names[d]}")
        ax.grid(True, alpha=0.3)
        if d == 0:
            ax.legend(loc="upper right", fontsize=9)

    axes[-1].set_xlabel("frame")
    if title:
        fig.suptitle(title)
    fig.tight_layout()

    out = PLOT_DIR / f"{name}.jpg"
    fig.savefig(out, format="jpeg")
    plt.close(fig)
    return out
