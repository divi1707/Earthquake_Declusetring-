"""Figure 4 - The three methods on the synthetic test catalogues, against the true
labels (after Fig. 3 of the paper).

The predictions for each event are computed here, saved as
synthetic_test_predictions.npz and compared with validation_summary.json."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from .. import config
from ..declustering import nnd_labels_per_catalogue
from ..nnd_features import load_feature_file
from ..random_forest_model import load_trained_model
from ..validation import _stochastic_labels_per_catalogue
from . import _common as c

CACHE = c.PAPER_CACHE_DIR / "synthetic_test_predictions.npz"


def _predictions(ctx: c.Context, test: dict) -> dict:
    n = len(test["y"])
    if CACHE.exists():
        cached = np.load(CACHE)
        if int(cached["n"]) == n:
            return {k: cached[k] for k in ("ml", "nnd", "sd")}
    print("  figure 4: computing per-event predictions on the synthetic test catalogues (cached afterwards)...")
    model, _ = load_trained_model()
    X = np.asarray(test["X"], dtype=float)
    ml = (model.predict_proba(X)[:, 1] >= 0.5).astype(int)
    nnd = nnd_labels_per_catalogue(np.asarray(test["log_eta1"], dtype=float), np.asarray(test["catalogue_id"]))
    sd = _stochastic_labels_per_catalogue(
        test, ctx.m0, float(ctx.magnitude["b_value"]), ctx.etas["parameters"], seed=config.RANDOM_SEED + 11)
    c.PAPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, n=n, ml=ml, nnd=nnd, sd=sd)
    return {"ml": ml, "nnd": nnd, "sd": sd}


def generate(ctx: c.Context) -> list[str]:
    test = load_feature_file("test")
    y = np.asarray(test["y"], dtype=int)
    X = np.asarray(test["X"], dtype=float)
    logT, logR, logeta = X[:, 1], X[:, 2], np.asarray(test["log_eta1"], dtype=float)
    pred = _predictions(ctx, test)
    stored = ctx.validation["synthetic_test"]["methods"]

    fig, axes = plt.subplots(3, 3, figsize=(14, 12.5), gridspec_kw={"height_ratios": [1.2, 1, 0.9]})
    ok_all = True
    rng = np.random.default_rng(config.RANDOM_SEED)
    for col, key in enumerate(c.METHODS):
        p = pred[key]
        cm = confusion_matrix(y, p, labels=[0, 1])
        match = np.array_equal(cm, np.asarray(stored[key]["confusion_matrix"]))
        ok_all &= match
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        print(f"  figure 4 [{key}]: accuracy {acc:.4f}; matches validation_summary.json: {match}")

        valid = np.isfinite(logT) & np.isfinite(logR)
        groups = (
            ((y == 0) & (p == 0) & valid, c.C_BG, "correct background"),
            ((y == 1) & (p == 1) & valid, c.C_AFT, "correct aftershock"),
            ((y == 0) & (p == 1) & valid, c.C_MIS_BG, "background → aftershock (error)"),
            ((y == 1) & (p == 0) & valid, c.C_MIS_AFT, "aftershock → background (error)"),
        )
        ax = axes[0, col]
        for mask, color, name in groups:
            idx = np.nonzero(mask)[0]
            if len(idx) > 25000 and "correct" in name:   # display thinning only; statistics use all events
                idx = rng.choice(idx, 25000, replace=False)
            ax.scatter(logT[idx], logR[idx], s=1.5, color=color, alpha=0.5, rasterized=True, label=f"{name} ({mask.sum():,})")
        xs = np.array([np.nanmin(logT[valid]) - 0.3, np.nanmax(logT[valid]) + 0.3])
        ax.plot(xs, ctx.threshold - xs, "k--", lw=1.1)
        ax.set_xlim(xs)
        ax.set_ylim(np.nanmin(logR[valid]) - 0.3, np.nanmax(logR[valid]) + 3.5)
        ax.set_xlabel("Rescaled time, log10 T")
        if col == 0:
            ax.set_ylabel("Rescaled distance, log10 R")
        ax.set_title(f"{c.METHOD_TITLES[key]}\naccuracy = {100*acc:.1f}%")
        ax.legend(loc="upper left", fontsize=6.5, markerscale=5)
        c.panel_label(ax, f"({'abc'[col]})")

        ax = axes[1, col]
        fin = np.isfinite(logeta)
        bins = np.linspace(np.nanmin(logeta), np.nanmax(logeta), 60)
        ax.hist(logeta[fin & (y == 0)], bins=bins, density=True, color=c.C_BG, alpha=0.55, label="true background")
        ax.hist(logeta[fin & (y == 1)], bins=bins, density=True, color=c.C_AFT, alpha=0.55, label="true aftershock")
        ax.axvline(ctx.threshold, color="k", ls="--", lw=1.1)
        c.add_pie(ax, int((p == 0).sum()), int((p == 1).sum()))
        ax.set_xlabel("Nearest-neighbour proximity, log10 η")
        if col == 0:
            ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=7)
        c.panel_label(ax, f"({'def'[col]})")

        ax = axes[2, col]
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="YlOrBr", vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{pct[i, j]:.1f}%", ha="center", va="center", fontsize=10,
                        color="white" if pct[i, j] > 60 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Background", "Aftershock"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Background", "Aftershock"])
        ax.set_xlabel("Predicted class")
        if col == 0:
            ax.set_ylabel("True class")
        c.panel_label(ax, f"({'ghi'[col]})")

    n_cat = ctx.validation["synthetic_test"]["n_catalogues"]
    note = ("confusion matrices reproduce validation_summary.json exactly" if ok_all
            else "WARNING: re-computed confusion matrices differ from validation_summary.json")
    fig.suptitle(
        f"Declustering of {n_cat} ETAS-simulated test catalogues (parameters fitted to Area B; {len(y):,} events) "
        f"against known labels; dashed line = NND threshold (not used by SML / SD); {note}", fontsize=9.5, y=0.995)
    fig.tight_layout()
    return c.save_figure(fig, "figure_04_synthetic_comparison")
