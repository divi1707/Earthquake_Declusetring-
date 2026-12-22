"""Figure 6 - Normalised cumulative rates of background and triggered events
(after Fig. 6 of the paper), with the KS and Brown-Zhao p-values."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..validation import brown_zhao_test, ks_test_uniform_rescaled
from . import _common as c


def poisson_tests(ctx: c.Context) -> dict:
    out = {}
    for key in c.METHODS:
        t = ctx.df.loc[ctx.df[key] == 0, "days"].to_numpy()
        out[key] = {"n": int(t.size), "ks": ks_test_uniform_rescaled(t), "bz": brown_zhao_test(t)}
    return out


def generate(ctx: c.Context) -> list[str]:
    d = ctx.inr
    tests = poisson_tests(ctx)
    stored = ctx.validation["poisson_tests_real_catalogue"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), sharey=True)
    for col, key in enumerate(c.METHODS):
        ax = axes[col]
        bg = d[d[key] == 0]["year"].sort_values().to_numpy()
        aft = d[d[key] == 1]["year"].sort_values().to_numpy()
        ax.step(bg, np.arange(1, bg.size + 1) / bg.size, where="post", color=c.C_BG, lw=1.5, label=f"Background rate (n = {bg.size})")
        ax.step(aft, np.arange(1, aft.size + 1) / aft.size, where="post", color=c.C_AFT, lw=1.5, label=f"Aftershock rate (n = {aft.size})")
        ax.plot([bg[0], bg[-1]], [0, 1], ":", color="k", lw=1.0, label="constant-rate reference")
        c.add_pie(ax, bg.size, aft.size, loc=(0.62, 0.04, 0.3, 0.3))
        t = tests[key]
        txt = f"KS test p-value: {t['ks']['p_value']:.3g}\nBZ test p-value: {t['bz']['p_value']:.3g}"
        if key == "nnd":
            s = stored["nnd"]
            txt += (f"\nstored result, all {s['n_background']} events incl. M<m0:\nKS {s['ks']['p_value']:.2g}, BZ {s['brown_zhao']['p_value']:.2g}")
        ax.text(0.03, 0.62, txt, transform=ax.transAxes, fontsize=7, va="top",
                bbox={"boxstyle": "round", "fc": "white", "ec": "#bbbbbb"})
        ax.set_xlabel("Date (year)")
        if col == 0:
            ax.set_ylabel("Normalised cumulative number")
        ax.set_ylim(0, 1.02)
        ax.set_title(c.METHOD_TITLES[key])
        ax.legend(loc="upper left", fontsize=7)
        c.panel_label(ax, f"({'abc'[col]})")
    fig.suptitle(f"Normalised cumulative rates, Area B (M ≥ {ctx.m0:.1f}). Poisson null: p < 0.05 rejects a homogeneous "
                 "Poisson background", fontsize=10, y=1.02)
    fig.tight_layout()
    return c.save_figure(fig, "figure_06_cumulative_rates")
