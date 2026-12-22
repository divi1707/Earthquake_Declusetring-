"""Figure 3 - Background and triggered events for the three methods
(after Fig. 4 of the paper).

Uses the events with M >= m0.  The first event has no earlier neighbour and is
not plotted, which leaves 853 of 854.  Stars mark events whose class differs
from the NND threshold."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import _common as c


def generate(ctx: c.Context) -> list[str]:
    d = ctx.inr
    thr = ctx.threshold
    eta_class_bg = d["log_eta"].to_numpy() > thr   # NND rule: background above threshold

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2))
    xlim = (d["log_T"].min() - 0.3, d["log_T"].max() + 0.3)
    ylim = (d["log_R"].min() - 0.3, d["log_R"].max() + 0.3)
    bins = np.linspace(d["log_eta"].min(), d["log_eta"].max(), 36)
    grid = np.linspace(bins[0], bins[-1], 300)

    for col, key in enumerate(c.METHODS):
        lab = d[key].to_numpy()
        bg, aft = lab == 0, lab == 1
        ax = axes[0, col]
        ax.scatter(d["log_T"][aft], d["log_R"][aft], s=9, color=c.C_AFT, alpha=0.75, label=f"aftershock (n = {aft.sum()})")
        ax.scatter(d["log_T"][bg], d["log_R"][bg], s=9, color=c.C_BG, alpha=0.75, label=f"background (n = {bg.sum()})")
        if key != "nnd":
            odd_bg = bg & ~eta_class_bg
            odd_aft = aft & eta_class_bg
            ax.scatter(d["log_T"][odd_bg], d["log_R"][odd_bg], marker="*", s=55, color=c.C_BG, edgecolor="k", lw=0.4,
                       label=f"background below threshold ({odd_bg.sum()})")
            ax.scatter(d["log_T"][odd_aft], d["log_R"][odd_aft], marker="*", s=55, color=c.C_AFT, edgecolor="k", lw=0.4,
                       label=f"aftershock above threshold ({odd_aft.sum()})")
        xs = np.array(xlim)
        ax.plot(xs, thr - xs, "k--", lw=1.2)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xlabel("Rescaled time, log10 T")
        if col == 0:
            ax.set_ylabel("Rescaled distance, log10 R")
        ax.set_title(c.METHOD_TITLES[key])
        ax.legend(loc="lower left", fontsize=6.5)
        c.panel_label(ax, f"({'abc'[col]})")

        ax = axes[1, col]
        for mask, color, name in ((bg, c.C_BG, "background"), (aft, c.C_AFT, "aftershock")):
            ax.hist(d["log_eta"][mask], bins=bins, density=True, color=color, alpha=0.55, label=name)
            pdf, kind = c.fit_weibull_pdf(d["log_eta"][mask].to_numpy(), grid)
            if pdf is not None:
                ax.plot(grid, pdf, color="k", lw=1.1)
        ax.axvline(thr, color="k", ls="--", lw=1.2)
        c.add_pie(ax, int(bg.sum()), int(aft.sum()))
        ax.set_xlabel("Nearest-neighbour proximity, log10 η")
        if col == 0:
            ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=7)
        c.panel_label(ax, f"({'def'[col]})")

    fig.suptitle(
        f"Background / aftershock separation of Area B events with M ≥ {ctx.m0:.1f} (n = {len(d)}). "
        f"Dashed line: NND threshold log10 η0 = {thr:.2f}; black curves: Weibull fits (reflected form for left-skewed classes); "
        "pies: population shares", fontsize=9.5, y=1.0)
    fig.tight_layout()
    return c.save_figure(fig, "figure_03_background_aftershock_separation")
