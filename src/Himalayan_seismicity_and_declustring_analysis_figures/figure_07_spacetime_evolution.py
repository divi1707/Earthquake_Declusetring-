"""Figure 7 - Space-time evolution of the full and declustered catalogue
(adapted from paper Fig. 7).  Classification: supervised ML (SML), events >= m0.
Left column: full catalogue (blue background, orange aftershock); right column:
declustered catalogue with aftershocks removed.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .. import config
from . import _common as c


def generate(ctx: c.Context) -> list[str]:
    reg = config.STUDY_REGION
    d = ctx.inr
    bg = d["ml"] == 0
    aft = d["ml"] == 1
    size = 6 + 5 * np.clip(d["mag"] - ctx.m0, 0, None) ** 2

    rows = (("lat", "Latitude (°N)", (reg["lat_min"], reg["lat_max"])),
            ("lon", "Longitude (°E)", (reg["lon_min"], reg["lon_max"])),
            ("mag", "Magnitude", (ctx.m0 - 0.2, d["mag"].max() + 0.3)))
    fig, axes = plt.subplots(3, 2, figsize=(13, 10.5), sharex=True)
    for r, (col, label, lim) in enumerate(rows):
        for k in range(2):
            ax = axes[r, k]
            if k == 0:
                ax.scatter(d["year"][aft], d[col][aft], s=size[aft], color=c.C_AFT, alpha=0.7, linewidth=0, label=f"aftershock (n = {aft.sum()})")
            ax.scatter(d["year"][bg], d[col][bg], s=size[bg], color=c.C_BG, alpha=0.85, linewidth=0, label=f"background (n = {bg.sum()})")
            ax.set_ylim(lim)
            ax.set_ylabel(label)
            if r == 0:
                ax.set_title("(a) Full catalogue (SML classification)" if k == 0 else "(b) Declustered catalogue, aftershocks removed")
            if r == 0:
                ax.legend(loc="lower right", fontsize=7.5, ncol=2)
            if r == 2:
                ax.set_xlabel("Year")
    fig.suptitle(f"Space-time evolution of Area B seismicity, M ≥ {ctx.m0:.1f}; marker size ∝ magnitude²", fontsize=10, y=0.995)
    fig.tight_layout()
    return c.save_figure(fig, "figure_07_spacetime_evolution")
