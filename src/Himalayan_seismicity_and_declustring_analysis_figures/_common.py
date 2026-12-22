"""Shared helpers for the report figures.

The figures use the saved results of menu options 1-10."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .. import config
from ..data_preprocessing import load_processed_catalogue
from ..utils import MissingPrerequisite, load_json

PAPER_FIG_DIR = config.FIGURES_DIR / "Himalayan_seismicity_and_declustring_analysis_figures"
PAPER_CACHE_DIR = config.RESULTS_DIR / "Himalayan_seismicity_and_declustring_analysis_figures"

# colours follow the paper: blue = background, orange = aftershock/triggered
C_BG = "#1f77b4"
C_AFT = "#ff7f0e"
C_MIS_BG = "#7b3294"   # true background predicted as aftershock
C_MIS_AFT = "#e6c229"  # true aftershock predicted as background
C_GREY = "#9a9a9a"
METHODS = ("ml", "nnd", "sd")
METHOD_TITLES = {
    "ml": "SML (Random Forest)",
    "nnd": "NND (threshold)",
    "sd": "Stochastic declustering (ETAS)",
}

REQUIRED_FILES = {
    "processed catalogue (option 1)": config.PROCESSED_CATALOGUE_PATH,
    "magnitude analysis (option 3)": config.RESULTS_DIR / "magnitude_analysis.json",
    "ETAS parameters (option 4)": config.RESULTS_DIR / "etas_parameters.json",
    "synthetic test features (option 6)": config.FEATURES_DIR / "features_test.npz",
    "real NND features (option 6)": config.FEATURES_DIR / "features_real.npz",
    "trained Random Forest (option 7)": config.MODELS_DIR / "random_forest_model.joblib",
    "real classification (option 8)": config.CLASSIFICATION_DIR / "real_classification.csv",
    "NND labels (option 9)": config.COMPARISON_DIR / "nnd_results.csv",
    "stochastic labels (option 9)": config.COMPARISON_DIR / "sd_results.csv",
    "comparison summary (option 9)": config.COMPARISON_DIR / "comparison_summary.json",
    "validation summary (option 10)": config.RESULTS_DIR / "validation_summary.json",
}


def check_prerequisites() -> None:
    missing = [f"  - {name}: {path}" for name, path in REQUIRED_FILES.items() if not Path(path).exists()]
    if missing:
        raise MissingPrerequisite(
            "These results are needed for the figures:\n"
            + "\n".join(missing)
            + "\nRun menu options 1-10 (or option 12) first."
        )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def panel_label(ax, text: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, text, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save_figure(fig, stem: str) -> list[str]:
    """Write the figure as PNG (300 dpi) and PDF."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (("png", {"dpi": 300}), ("pdf", {})):
        path = PAPER_FIG_DIR / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        paths.append(path.relative_to(config.PROJECT_ROOT).as_posix())
    plt.close(fig)
    return paths


def decimal_year(times: pd.Series) -> np.ndarray:
    t = pd.to_datetime(times)
    return (t.dt.year + (t.dt.dayofyear - 1 + t.dt.hour / 24.0) / 365.25).to_numpy(dtype=float)


def fit_weibull_pdf(values: np.ndarray, grid: np.ndarray):
    """Three-parameter Weibull fit to log10(eta).

    The ordinary Weibull is right-skewed, so a left-skewed sample is fitted with
    the reflected form (scipy ``weibull_max``).  Returns (pdf, kind) or (None, '').
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 30:
        return None, ""
    dist, kind = (stats.weibull_min, "Weibull") if stats.skew(values) >= 0 else (stats.weibull_max, "reflected Weibull")
    try:
        params = dist.fit(values)
        pdf = dist.pdf(grid, *params)
        if not np.all(np.isfinite(pdf)):
            return None, ""
        return pdf, kind
    except Exception:  # noqa: BLE001 - a failed fit just removes the curve
        return None, ""


def add_pie(ax, background: int, aftershock: int, loc=(0.02, 0.62, 0.3, 0.34)) -> None:
    inset = ax.inset_axes(list(loc))
    total = max(background + aftershock, 1)
    inset.pie(
        [background, aftershock],
        colors=[C_BG, C_AFT],
        labels=[f"{100*background/total:.0f}%", f"{100*aftershock/total:.0f}%"],
        textprops={"fontsize": 7},
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 0.6},
    )


@dataclass
class Context:
    df: pd.DataFrame            # all 1342 events with every label column
    inr: pd.DataFrame           # events >= m0 that have an earlier neighbour
    comparison: dict
    validation: dict
    magnitude: dict
    etas: dict
    nnd_params: dict
    m0: float
    threshold: float
    n_total: int


def load_context() -> Context:
    check_prerequisites()
    catalogue = load_processed_catalogue()
    cls = pd.read_csv(config.CLASSIFICATION_DIR / "real_classification.csv")
    nnd = pd.read_csv(config.COMPARISON_DIR / "nnd_results.csv")
    sd = pd.read_csv(config.COMPARISON_DIR / "sd_results.csv")
    feats = np.load(config.FEATURES_DIR / "features_real.npz", allow_pickle=False)
    X = feats["X"]

    n = len(catalogue)
    ids = catalogue["event_id"].to_numpy()
    for name, frame in (("classification", cls), ("NND", nnd), ("SD", sd)):
        if len(frame) != n or not np.array_equal(frame["event_id"].to_numpy(), ids):
            raise MissingPrerequisite(
                f"The {name} result is not aligned with the processed catalogue.\n"
                "Re-run menu options 8-10 so all files describe the same catalogue."
            )
    if X.shape[0] != n:
        raise MissingPrerequisite("features_real.npz does not match the catalogue; re-run option 6.")

    magnitude = load_json(config.RESULTS_DIR / "magnitude_analysis.json")
    comparison = load_json(config.COMPARISON_DIR / "comparison_summary.json")
    m0 = float(magnitude["reference_magnitude_m0"])
    threshold = float(comparison["nnd_threshold"]["threshold_log10_eta"])

    df = pd.DataFrame(
        {
            "event_id": ids,
            "time": pd.to_datetime(catalogue["time"]),
            "year": decimal_year(catalogue["time"]),
            "days": catalogue["days_since_start"].to_numpy(dtype=float),
            "lat": catalogue["latitude"].to_numpy(dtype=float),
            "lon": catalogue["longitude"].to_numpy(dtype=float),
            "mag": catalogue["magnitude"].to_numpy(dtype=float),
            "log_eta": X[:, 0],
            "log_T": X[:, 1],
            "log_R": X[:, 2],
            "ml_all": cls["ml_label"].to_numpy(dtype=int),
            "nnd_all": nnd["nnd_label"].to_numpy(dtype=int),
            "sd_all": sd["sd_label"].to_numpy(dtype=int),
        }
    )
    df["in_range"] = df["mag"] >= m0 - 1e-9
    # The first event has no earlier neighbour, so it has no NND features.
    df["valid_nnd"] = np.isfinite(df["log_eta"]) & (np.arange(n) > 0)
    # Labels for events >= m0 (the same events for all three methods).
    df["ml"] = np.where(df["in_range"], df["ml_all"], -1)
    df["nnd"] = np.where(df["in_range"], df["nnd_all"], -1)
    df["sd"] = np.where(df["in_range"], df["sd_all"], -1)

    return Context(
        df=df,
        inr=df[df["in_range"] & df["valid_nnd"]].reset_index(drop=True),
        comparison=comparison,
        validation=load_json(config.RESULTS_DIR / "validation_summary.json"),
        magnitude=magnitude,
        etas=load_json(config.RESULTS_DIR / "etas_parameters.json"),
        nnd_params=load_json(config.FEATURES_DIR / "nnd_parameters.json"),
        m0=m0,
        threshold=threshold,
        n_total=n,
    )
