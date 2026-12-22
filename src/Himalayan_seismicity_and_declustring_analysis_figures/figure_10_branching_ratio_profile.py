"""Figure 10 - Profile likelihood of the ETAS branching ratio.

The other seven parameters are refitted at each fixed n.  The likelihood is
nearly flat above n = 0.97 (the production cap), so the asymptotic branching
ratio is not identified; the ratio within the 26-year window is.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from . import _common as c


def generate(ctx: c.Context) -> list[str]:
    rows = json.load(open(config.RESULTS_DIR / "etas_parameters.json"))["branching_ratio_profile"]
    n = np.array([r["n"] for r in rows])
    nll = np.array([r["negative_log_likelihood"] for r in rows])
    win = np.array([r["n_within_window"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    ax.plot(n, nll - nll.min(), "o-", color=c.C_BG)
    ax.axhline(1.92, color="k", ls="--", lw=1.0, label="95 % (chi-square, 1 dof)")
    ax.axvline(config.ETAS_MAX_BRANCHING_RATIO, color=c.C_AFT, ls=":", label="production cap")
    ax.set_xlabel("Branching ratio n (infinite time)")
    ax.set_ylabel("Increase in negative log-likelihood")
    ax.legend(frameon=False)
    c.panel_label(ax, "(a)")
    ax = axes[1]
    ax.plot(n, win, "s-", color=c.C_AFT)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Branching ratio n (infinite time)")
    ax.set_ylabel("Branching ratio within the 26-year window")
    c.panel_label(ax, "(b)")
    fig.tight_layout()
    return c.save_figure(fig, "figure_10_branching_ratio_profile")
