"""Figure 9 - Poisson tests of the background catalogues.

Row 1: Kolmogorov-Smirnov test, CDF of the rescaled background times.
Row 2: Brown-Zhao test, background counts in equal time bins.
Row 3: table of the test statistics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from . import _common as c
from .figure_06_cumulative_rates import poisson_tests


def generate(ctx: c.Context) -> list[str]:
    tests = poisson_tests(ctx)
    nbins = int(config.BROWN_ZHAO_BINS)
    alpha = config.SIGNIFICANCE_LEVEL

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.55])
    for col, key in enumerate(c.METHODS):
        t = np.sort(ctx.df.loc[ctx.df[key] == 0, "days"].to_numpy())
        n = t.size
        u = (t - t[0]) / (t[-1] - t[0])

        ax = fig.add_subplot(gs[0, col])
        ax.step(u, np.arange(1, n + 1) / n, where="post", color=c.C_BG, lw=1.5, label="empirical CDF")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="uniform (Poisson)")
        band = 1.358 / np.sqrt(n)
        ax.fill_between([0, 1], np.array([0, 1]) - band, np.array([0, 1]) + band, color="k", alpha=0.08, label="95% KS band")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("Rescaled time u = (t − t_min)/(t_max − t_min)")
        if col == 0:
            ax.set_ylabel("Cumulative fraction")
        ax.set_title(f"{c.METHOD_TITLES[key]}  (n = {n})")
        ax.legend(loc="upper left", fontsize=7)
        c.panel_label(ax, f"({'abc'[col]})")

        ax = fig.add_subplot(gs[1, col])
        edges = np.linspace(t[0], t[-1], nbins + 1)
        counts, _ = np.histogram(t, bins=edges)
        centres = 0.5 * (edges[:-1] + edges[1:])
        year0 = ctx.df["year"].iloc[0]
        yrs = year0 + centres / 365.25
        mean = counts.mean()
        ax.bar(yrs, counts, width=(edges[1] - edges[0]) / 365.25 * 0.9, color=c.C_BG, alpha=0.8)
        ax.axhline(mean, color="k", ls="--", lw=1, label=f"mean = {mean:.2f} per bin")
        ax.axhspan(max(mean - 2 * np.sqrt(mean), 0), mean + 2 * np.sqrt(mean), color="k", alpha=0.08, label="Poisson mean ± 2σ")
        ax.set_ylim(0, max(counts.max(), mean + 2 * np.sqrt(mean)) * 1.3)
        ax.set_xlabel("Year")
        if col == 0:
            ax.set_ylabel(f"Events per time bin ({nbins} equal bins)")
        ax.legend(loc="upper right", fontsize=7)
        c.panel_label(ax, f"({'def'[col]})")

    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    head = ["Method", "Background n", "KS statistic", "KS p", "BZ statistic (dof)", "BZ p", f"Poisson at {int(alpha*100)}%?"]
    rows = []
    for key in c.METHODS:
        t = tests[key]
        rejected = t["ks"]["reject_null"] or t["bz"]["reject_null"]
        rows.append([c.METHOD_TITLES[key], t["n"], f"{t['ks']['statistic']:.3f}", f"{t['ks']['p_value']:.3g}",
                     f"{t['bz']['statistic']:.1f} ({t['bz']['degrees_of_freedom']})", f"{t['bz']['p_value']:.3g}",
                     "rejected" if rejected else "not rejected"])
    tab = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 1.6)
    ax.set_title("Poisson tests of the background catalogues (M ≥ m0). Passing is necessary, not sufficient: "
                 "the tests see only the aggregate time distribution.", fontsize=8.5)
    fig.suptitle("Statistical validation of declustered Area B background catalogues", fontsize=10.5, y=0.995)
    fig.tight_layout()
    return c.save_figure(fig, "figure_09_statistical_validation")
