"""Figure 2 - Nearest-neighbour distance distributions (after Fig. 2 of the paper)."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LogNorm
from scipy.stats import norm

from . import _common as c


def _marginal(ax, all_vals, inr_vals, xlabel, color):
    bins = np.linspace(np.nanmin(all_vals), np.nanmax(all_vals), 46)
    ax.hist(all_vals, bins=bins, density=True, color=color, alpha=0.55, label=f"all events (n = {len(all_vals)})")
    ax.hist(inr_vals, bins=bins, density=True, histtype="step", color="k", lw=1.2, label=f"M ≥ m0 (n = {len(inr_vals)})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend()


def generate(ctx: c.Context) -> list[str]:
    d = ctx.df[ctx.df["valid_nnd"]]
    inr = ctx.inr
    thr = ctx.threshold
    p = ctx.nnd_params
    gmm = ctx.comparison["nnd_threshold"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    hb = ax.hexbin(d["log_T"], d["log_R"], gridsize=42, cmap="viridis", norm=LogNorm(), mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Number of events (log scale)")
    cb.formatter = matplotlib.ticker.ScalarFormatter()
    cb.update_ticks()
    xs = np.array([d["log_T"].min() - 0.3, d["log_T"].max() + 0.3])
    ax.plot(xs, thr - xs, "k--", lw=1.3, label=f"log10 η0 = {thr:.2f}")
    ax.set_xlim(xs)
    ax.set_ylim(d["log_R"].min() - 0.3, d["log_R"].max() + 0.3)
    ax.set_xlabel("Rescaled time, log10 T")
    ax.set_ylabel("Rescaled distance, log10 R")
    ax.legend(loc="upper right")
    ax.set_title("Joint (T, R) distribution, first nearest neighbour")
    c.panel_label(ax, "(a)")

    ax = axes[0, 1]
    bins = np.linspace(d["log_eta"].min(), d["log_eta"].max(), 50)
    ax.hist(d["log_eta"], bins=bins, density=True, color="#9bb7d4", edgecolor="white", lw=0.4, label="all events")
    ax.hist(inr["log_eta"], bins=bins, density=True, histtype="step", color="k", lw=1.2, label="M ≥ m0")
    grid = np.linspace(bins[0], bins[-1], 400)
    total = np.zeros_like(grid)
    for k, (m, v, w) in enumerate(zip(gmm["component_means"], gmm["component_variances"], gmm["component_weights"])):
        y = w * norm.pdf(grid, m, np.sqrt(v))
        total += y
        ax.plot(grid, y, color=(c.C_AFT if k == 0 else c.C_BG), lw=1.5,
                label=f"mixture component {k+1}: mean {m:.2f}, weight {w:.2f}")
    ax.plot(grid, total, "r-", lw=1.0, alpha=0.7, label="two-component mixture")
    ax.axvline(thr, color="k", ls="--", lw=1.3, label=f"threshold {thr:.2f}")
    ax.set_xlabel("Nearest-neighbour proximity, log10 η")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7)
    ax.set_title("Proximity η distribution with Gaussian-mixture fit")
    c.panel_label(ax, "(b)")

    _marginal(axes[1, 0], d["log_T"].to_numpy(), inr["log_T"].to_numpy(), "Rescaled time, log10 T", c.C_BG)
    axes[1, 0].set_title("Temporal component T")
    c.panel_label(axes[1, 0], "(c)")
    _marginal(axes[1, 1], d["log_R"].to_numpy(), inr["log_R"].to_numpy(), "Rescaled distance, log10 R", c.C_AFT)
    axes[1, 1].set_title("Spatial component R")
    c.panel_label(axes[1, 1], "(d)")

    fig.suptitle(
        f"NND statistics of Area B  (η = t·r^df·10^(−w·b·m);  df = {p['df']:.2f}, b = {p['b_value']:.2f}, w = {p['w']:.1f}; "
        "t in days, r in km)", fontsize=10, y=1.0)
    fig.tight_layout(h_pad=2.5)
    return c.save_figure(fig, "figure_02_nnd_distributions")
