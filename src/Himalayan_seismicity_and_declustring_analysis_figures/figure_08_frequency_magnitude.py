"""Figure 8 - Frequency-magnitude distributions and b-values of the background and
triggered events (after Fig. 8 and Table 4 of the paper).

The z-score is z = (b_bg - b_aft) / sqrt(s_bg^2 + s_aft^2)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from ..magnitude_analysis import estimate_b_value
from . import _common as c


def _cum(mags: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.array([(mags >= g - 1e-9).sum() for g in grid], dtype=float)


def generate(ctx: c.Context) -> list[str]:
    d = ctx.inr
    bw = float(config.MAGNITUDE_BIN_WIDTH)
    grid = np.round(np.arange(ctx.m0, d["mag"].max() + bw / 2, bw), 2)
    stored = ctx.comparison["b_values"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), sharey=True)
    for col, key in enumerate(c.METHODS):
        ax = axes[col]
        m_all = d["mag"].to_numpy()
        ax.semilogy(grid, np.maximum(_cum(m_all, grid), 0.8), "o", ms=3, color=c.C_GREY, alpha=0.7, label="all classified events")
        fits = {}
        for sub, color, name in ((0, c.C_BG, "background"), (1, c.C_AFT, "aftershock")):
            m = d.loc[d[key] == sub, "mag"].to_numpy()
            fit = estimate_b_value(m, ctx.m0 + bw / 2, bw)
            ref = stored[key]["background" if sub == 0 else "triggered"]
            if abs(fit["b"] - ref["b"]) > 1e-6:
                print(f"  WARNING figure 8 [{key}/{name}]: b = {fit['b']:.4f} differs from comparison_summary.json ({ref['b']:.4f})")
            fits[sub] = fit
            n = _cum(m, grid)
            keep = n > 0
            ax.semilogy(grid[keep], n[keep], "s" if sub == 0 else "^", ms=4, color=color, mfc="none" if sub else color,
                        label=f"{name} (n = {m.size}):  b = {fit['b']:.2f} ± {fit['b_uncertainty']:.2f}")
            x = np.linspace(ctx.m0, grid.max(), 50)
            ax.semilogy(x, m.size * 10 ** (-fit["b"] * (x - ctx.m0)), "-", color=color, lw=1.1)
        z = (fits[0]["b"] - fits[1]["b"]) / np.hypot(fits[0]["b_uncertainty"], fits[1]["b_uncertainty"])
        ax.text(0.97, 0.62, f"Δb = b_bg − b_aft = {fits[0]['b'] - fits[1]['b']:+.2f}\nz = {z:.2f}", transform=ax.transAxes,
                ha="right", fontsize=8, bbox={"boxstyle": "round", "fc": "white", "ec": "#bbbbbb"})
        ax.set_xlabel("Magnitude, m")
        if col == 0:
            ax.set_ylabel("Cumulative number of events, N(≥ m)")
        ax.set_title(c.METHOD_TITLES[key])
        ax.legend(loc="upper right", fontsize=7)
        c.panel_label(ax, f"({'abc'[col]})")
    fig.suptitle(f"Gutenberg-Richter statistics of the declustered Area B populations (m ≥ m0 = {ctx.m0:.1f}); "
                 "|z| > 2 suggests a b-value difference beyond estimation error", fontsize=10, y=1.02)
    fig.tight_layout()
    return c.save_figure(fig, "figure_08_frequency_magnitude")
