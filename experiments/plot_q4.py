"""Figure 11: the methods on synthetic catalogues from other ETAS generators."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "q4_misspecification"
FIG = ROOT / "figures" / "experiments"

ORDER = ["control", "n0.50", "n0.70", "n0.85", "p1.20", "p1.40", "c0.1", "alpha1.0", "alpha2.0",
         "D5", "D20", "bgU", "bg15", "bg60", "p1.20_n0.97"]
LABELS = {"control": "Control (fitted model)", "n0.50": "n = 0.50", "n0.70": "n = 0.70", "n0.85": "n = 0.85",
          "p1.20": "p = 1.20", "p1.40": "p = 1.40", "c0.1": "c = 0.1 d", "alpha1.0": "α = 1.0",
          "alpha2.0": "α = 2.0", "D5": "D = 5 km", "D20": "D = 20 km", "bgU": "Uniform background",
          "bg15": "15 km KDE background", "bg60": "60 km KDE background", "p1.20_n0.97": "Stress: p = 1.20, n = 0.97"}
# (key, label, colour, marker, filled): the two ETAS rules share a hue and
# differ by fill, so identity never rests on colour alone.
METHODS = [("rf", "Random Forest", "#257de0", "o", True),
           ("etas_map", "ETAS, φ ≥ 0.5 rule", "#f47230", "s", False),
           ("etas_sd", "ETAS, random thinning", "#f47230", "s", True),
           ("nnd", "NND threshold", "#00b894", "^", True)]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    data = {n: json.loads((OUT / f"{n}.json").read_text()) for n in ORDER if (OUT / f"{n}.json").exists()}
    names = [n for n in ORDER if n in data]
    ys = list(range(len(names)))[::-1]
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.42 * len(names) + 1.6), sharey=True)
    offsets = {"rf": 0.27, "etas_map": 0.09, "etas_sd": -0.09, "nnd": -0.27}
    for key, label, colour, marker, filled in METHODS:
        face = colour if filled else "white"
        y = [v + offsets[key] for v in ys]
        a1.scatter([data[n][key]["balanced_accuracy"] for n in names], y, facecolors=face, marker=marker,
                   s=30, label=label, zorder=3, edgecolors=colour if not filled else "white", linewidths=1.2)
        bias = [100 * data[n][key]["background_fraction_bias_mean"] for n in names]
        sd = [100 * data[n][key]["background_fraction_bias_sd"] for n in names]
        a2.errorbar(bias, y, xerr=sd, fmt="none", ecolor=colour, elinewidth=1.2, alpha=0.6, zorder=2)
        a2.scatter(bias, y, facecolors=face, marker=marker, s=30, zorder=3,
                   edgecolors=colour if not filled else "white", linewidths=1.2)
    a2.axvline(0, color=INK2, lw=1)
    for ax in (a1, a2):
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(axis="y", length=0)
        ax.axhline(ys[0] - 0.5, color=GRID, lw=0.8)
    a1.set_yticks(ys, [LABELS[n] for n in names])
    a1.set_xlabel("Balanced accuracy (50 catalogues per scenario)")
    a2.set_xlabel("Background share, predicted − true (points)\nmean ± 1 SD across catalogues")
    a1.legend(loc="lower left", frameon=False, bbox_to_anchor=(0, 1.0), ncol=4)
    fig.subplots_adjust(left=0.2, right=0.98, wspace=0.08, top=0.92, bottom=0.1)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figure_11_misspecification.{ext}", dpi=180)
    print("saved", FIG / "figure_11_misspecification.png")


if __name__ == "__main__":
    main()
