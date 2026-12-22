"""Settings and paths used by all modules."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project directories (relative to the project root = parent of src/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

SYNTHETIC_DIR = RESULTS_DIR / "synthetic"
FEATURES_DIR = RESULTS_DIR / "features"
CLASSIFICATION_DIR = RESULTS_DIR / "classification"
COMPARISON_DIR = RESULTS_DIR / "comparison"

# ---------------------------------------------------------------------------
# Input catalogue and study region
# ---------------------------------------------------------------------------
CATALOGUE_FILENAME = "Area_B_Earthquake_Catalogue_M3.csv"
PROCESSED_CATALOGUE_PATH = DATA_DIR / "processed_catalogue.csv"

STUDY_REGION = {
    "name": "Western-Central Himalaya and adjoining areas",
    "lat_min": 26.0,
    "lat_max": 34.0,
    "lon_min": 75.0,
    "lon_max": 86.0,
    "year_start": 2000,
    "year_end": 2025,
    "min_magnitude": 3.0,
    "source": "USGS ComCat",
}

# Width of the magnitude bins used for the frequency-magnitude statistics.
MAGNITUDE_BIN_WIDTH = 0.1

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 20250101

# ---------------------------------------------------------------------------
# Module 2/3 - magnitude statistics
# ---------------------------------------------------------------------------
# Goodness-of-fit target of the Wiemer & Wyss (2000) test used to pick Mc.
MCFIT_TARGET_PERCENT = 95.0
# Minimum number of events required above a candidate Mc.
MCFIT_MIN_EVENTS = 50

# ---------------------------------------------------------------------------
# Module 3 - ETAS model
# ---------------------------------------------------------------------------
# Two-dimensional ETAS with 8 parameters:
#   [mu, A, alpha, c, p, D, q, gamma]
# mu     : background rate over the whole study region [events / day]
# A      : productivity coefficient  kappa(m) = A * exp(alpha * (m - m0))
# alpha  : productivity exponent
# c, p   : Omori-Utsu modified Omori law parameters [days]
# D      : spatial kernel scale length [km]
# q      : spatial kernel exponent
# gamma  : magnitude dependence of the spatial kernel
ETAS_PARAMETER_NAMES = ["mu", "A", "alpha", "c", "p", "D", "q", "gamma"]
ETAS_PARAMETER_UNITS = [
    "events/day (whole region)",
    "-",
    "-",
    "days",
    "-",
    "km",
    "-",
    "-",
]

# The paper re-estimates a spatially varying background density iteratively.
# Here it is a fixed Gaussian kernel density estimate of the epicentres.
# "uniform" gives a constant background instead.
ETAS_BACKGROUND_MODE = "kde"
ETAS_BACKGROUND_BANDWIDTH_KM = 30.0
ETAS_BACKGROUND_GRID = 61

# Physical constraints enforced through the parameter transformation:
# alpha < beta and a subcritical branching ratio (mean offspring < 1).
ETAS_ALPHA_MAX_FRACTION = 0.95     # alpha <= 0.95 * beta
ETAS_MAX_BRANCHING_RATIO = 0.97    # A * beta / (beta - alpha) <= 0.97
ETAS_Q_MIN = 1.2                   # spatial kernel exponent (q - 1 >= 0.2)

# Number of different starting points for the maximum-likelihood search.
ETAS_N_STARTS = 2
ETAS_MAX_ITERATIONS = 250

# First-order boundary correction of the spatial kernel integral (see
# etas_model.py).  Turned off, the spatial kernel is assumed to be fully
# contained in the study region, which over-estimates the total rate.
ETAS_BOUNDARY_CORRECTION = True

# ---------------------------------------------------------------------------
# Module 4 - synthetic catalogues
# ---------------------------------------------------------------------------
# Shcherbakov & Kothari (2025) simulated 200 catalogues per region and used
# 100 for training and 100 for testing.  These two numbers are configurable.
N_SYNTHETIC_CATALOGUES = 200
N_TRAINING_CATALOGUES = 100
N_TEST_CATALOGUES = 100
# Safety cap so that a nearly critical branching ratio cannot explode.
SYNTHETIC_MAX_EVENTS = 60000
# Number of individual synthetic catalogues written as CSV for inspection.
N_SYNTHETIC_SAMPLES_SAVED = 3

# ---------------------------------------------------------------------------
# Module 5 - nearest-neighbour distance (NND) features
# ---------------------------------------------------------------------------
N_NND = 10                 # number of nearest neighbours (1st ... 10th)
# Weight in eta_ij = t_ij * r_ij^df * 10^(-w * b * m_i).  The paper has w = 1, with
# half of the exponent in T and half in R.
NND_WEIGHT_W = 1.0
NND_R_MIN_KM = 0.1
NND_R_MAX_KM = 1500.0
# Distance range used to fit the correlation (fractal) dimension df.
FRACTAL_RANGE_KM = (2.0, 120.0)

# ---------------------------------------------------------------------------
# Module 6 - Random Forest
# ---------------------------------------------------------------------------
RF_N_ESTIMATORS = 100          # trees in the final forest
RF_SEARCH_N_ESTIMATORS = 40    # smaller forest used during the parameter search
RF_RANDOM_STATE = RANDOM_SEED
RF_CV_FOLDS = 3
RF_MAX_SEARCH_ROWS = 20000     # subsample used for the hyper-parameter search
RF_SEARCH_GRID = {
    "max_features": ["sqrt", 0.3],
    "min_samples_leaf": [1, 5],
    "max_depth": [None],
}

# ---------------------------------------------------------------------------
# Module 8 - validation
# ---------------------------------------------------------------------------
SIGNIFICANCE_LEVEL = 0.05
BROWN_ZHAO_BINS = 100

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FIGURE_DPI = 180


def ensure_directories() -> None:
    """Create every output directory if it does not exist yet."""
    for directory in (
        DATA_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        SYNTHETIC_DIR,
        FEATURES_DIR,
        CLASSIFICATION_DIR,
        COMPARISON_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def find_catalogue_file() -> Path | None:
    """Path of the catalogue, or of the only CSV in ``data/``; None if not found."""
    preferred = DATA_DIR / CATALOGUE_FILENAME
    if preferred.exists():
        return preferred

    alternatives = sorted(DATA_DIR.glob("*.csv"))
    if len(alternatives) == 1:
        print(
            "WARNING: the expected file data/"
            f"{CATALOGUE_FILENAME} was not found.\n"
            f"         Using the only CSV present in data/: {alternatives[0].name}"
        )
        return alternatives[0]
    return None
