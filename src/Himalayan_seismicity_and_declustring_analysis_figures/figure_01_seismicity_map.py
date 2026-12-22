"""Figure 1 - Seismicity map (after Fig. 1 of the paper).

The smallest event in the catalogue is M 3.2.  Coastlines and faults are not drawn."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .. import config
from . import _common as c


def _size(mag):
    return 3.0 + 1.6 * np.clip(mag - 3.0, 0, None) ** 2.2


def generate(ctx: c.Context) -> list[str]:
    reg = config.STUDY_REGION
    df = ctx.df
    below = df[~df["in_range"]]
    above = df[df["in_range"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)
    for ax in axes:
        ax.add_patch(Rectangle((reg["lon_min"], reg["lat_min"]), reg["lon_max"] - reg["lon_min"],
                               reg["lat_max"] - reg["lat_min"], fill=False, ls="--", ec="#1f4e9c", lw=1.2))
        ax.set_xlim(reg["lon_min"] - 0.5, reg["lon_max"] + 0.5)
        ax.set_ylim(reg["lat_min"] - 0.5, reg["lat_max"] + 0.5)
        ax.set_aspect(1.0 / np.cos(np.radians(30.0)))
        ax.set_xlabel("Longitude (°E)")
        ax.grid(alpha=0.2, lw=0.4)
    axes[0].set_ylabel("Latitude (°N)")

    sc = axes[0].scatter(df["lon"], df["lat"], c=df["mag"], s=_size(df["mag"]), cmap="viridis",
                         edgecolor="k", linewidth=0.15, alpha=0.85)
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.02)
    cb.set_label("Magnitude")
    axes[0].set_title(f"All events, M ≥ {df['mag'].min():.1f} (n = {len(df)})")
    c.panel_label(axes[0], "(a)")

    axes[1].scatter(below["lon"], below["lat"], s=_size(below["mag"]) * 0.7, color=c.C_GREY, alpha=0.55, linewidth=0)
    sc2 = axes[1].scatter(above["lon"], above["lat"], c=above["mag"], s=_size(above["mag"]), cmap="plasma",
                          edgecolor="k", linewidth=0.15, alpha=0.9)
    big = df[df["mag"] >= 7.0]
    axes[1].scatter(big["lon"], big["lat"], marker="*", s=170, facecolor="none", edgecolor="red", linewidth=1.2)
    cb2 = fig.colorbar(sc2, ax=axes[1], fraction=0.046, pad=0.02)
    cb2.set_label("Magnitude (M ≥ m0)")
    handles = [
        Line2D([], [], marker="o", ls="", color=c.C_GREY, ms=4, label=f"M < m0 = {ctx.m0:.1f}  (n = {len(below)}, not classified)"),
        Line2D([], [], marker="o", ls="", color="#5b2a9e", ms=5, label=f"M ≥ m0  (n = {len(above)}, classified)"),
        Line2D([], [], marker="*", ls="", mfc="none", mec="red", ms=11, label=f"M ≥ 7.0  (n = {len(big)})"),
    ]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    axes[1].set_title("Completeness cut used for declustering")
    c.panel_label(axes[1], "(b)")

    fig.suptitle(
        f"Seismicity of Area B ({reg['lat_min']:.0f}–{reg['lat_max']:.0f}°N, {reg['lon_min']:.0f}–{reg['lon_max']:.0f}°E), "
        f"{reg['year_start']}–{reg['year_end']}; marker size scales with magnitude; dashed box = study region",
        fontsize=10, y=1.01)
    return c.save_figure(fig, "figure_01_seismicity_map")
