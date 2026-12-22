"""Figure 5 - Original and declustered catalogue in space and time, for the three
methods.  Uses the events with M >= m0."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .. import config
from . import _common as c


def generate(ctx: c.Context) -> list[str]:
    reg = config.STUDY_REGION
    d = ctx.inr
    years = np.arange(reg["year_start"], reg["year_end"] + 1)
    orig_counts = np.array([(np.floor(d["year"]) == y).sum() for y in years])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), gridspec_kw={"height_ratios": [1.35, 1]})
    for col, key in enumerate(c.METHODS):
        bg = d[key] == 0
        ax = axes[0, col]
        ax.scatter(d["lon"], d["lat"], s=6, color=c.C_GREY, alpha=0.5, linewidth=0)
        ax.scatter(d["lon"][bg], d["lat"][bg], s=10 + 3 * (d["mag"][bg] - ctx.m0) ** 2, color=c.C_BG, alpha=0.85,
                   linewidth=0.2, edgecolor="k")
        ax.add_patch(Rectangle((reg["lon_min"], reg["lat_min"]), reg["lon_max"] - reg["lon_min"],
                               reg["lat_max"] - reg["lat_min"], fill=False, ls="--", ec="#1f4e9c", lw=1.0))
        ax.set_xlim(reg["lon_min"] - 0.4, reg["lon_max"] + 0.4)
        ax.set_ylim(reg["lat_min"] - 0.4, reg["lat_max"] + 0.4)
        ax.set_aspect(1.0 / np.cos(np.radians(30.0)))
        ax.set_xlabel("Longitude (°E)")
        if col == 0:
            ax.set_ylabel("Latitude (°N)")
        ax.set_title(c.METHOD_TITLES[key])
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c.C_GREY, ms=4, label=f"original (n = {len(d)})"),
                           Line2D([], [], marker="o", ls="", color=c.C_BG, ms=5, label=f"declustered background (n = {bg.sum()})")],
                  loc="lower left", fontsize=7, frameon=True, framealpha=0.95, edgecolor="#cccccc")
        c.panel_label(ax, f"({'abc'[col]})")

        ax = axes[1, col]
        bg_counts = np.array([((np.floor(d["year"]) == y) & bg).sum() for y in years])
        ax.bar(years, orig_counts, width=0.85, color=c.C_GREY, alpha=0.6, label="original")
        ax.bar(years, bg_counts, width=0.55, color=c.C_BG, label="background")
        ax.set_xlabel("Year")
        if col == 0:
            ax.set_ylabel("Earthquakes per year")
        ax.set_ylim(0, max(orig_counts.max(), 1) * 1.15)
        ax.legend(loc="upper right", fontsize=7)
        c.panel_label(ax, f"({'def'[col]})")

    fig.suptitle(f"Area B: original vs declustered catalogue, M ≥ {ctx.m0:.1f} "
                 "(same events for every method)", fontsize=10, y=1.0)
    fig.tight_layout()
    return c.save_figure(fig, "figure_05_declustering_comparison")
