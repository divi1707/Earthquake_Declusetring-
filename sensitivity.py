"""Sensitivity analysis: rerun ETAS -> simulation -> features -> forest under
alternative choices.  Does not modify the main results.

    python sensitivity.py               # all scenarios
    python sensitivity.py mc4.4 bw15    # selected scenarios
"""
import json, sys
import joblib, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score

from src import config
from src.background import SmoothedBackground
from src.data_preprocessing import load_processed_catalogue
from src.etas_model import ETASModel
from src.magnitude_analysis import estimate_b_value
from src.nnd_features import compute_nnd_features, features_to_matrix, estimate_fractal_dimension
from src.synthetic_catalogue import generate_synthetic_catalogues

SCENARIOS = {
    "seed1": dict(seed=1), "seed2": dict(seed=2), "seed3": dict(seed=3),
    "mc4.4": dict(mc=4.4), "bw15": dict(bw=15.0), "bw60": dict(bw=60.0),
    "uncapped_n": dict(cap=5.0),
}
OUT = config.RESULTS_DIR / "sensitivity"


def run(name, mc=4.2, bw=30.0, cap=0.97, seed=0):
    catalogue = load_processed_catalogue()
    m0 = mc - 0.05
    real = catalogue[catalogue.magnitude >= m0]
    b = estimate_b_value(catalogue.magnitude.to_numpy(), mc, 0.1)["b"]
    config.ETAS_MAX_BRANCHING_RATIO = cap
    args = [real[c].to_numpy(float) for c in ("days_since_start", "latitude", "longitude", "magnitude")]
    etas = ETASModel(*args, config.STUDY_REGION, m0, b, background_bandwidth_km=bw)
    fit = etas.fit(verbose=False)
    background = SmoothedBackground(args[1], args[2], config.STUDY_REGION, bw)
    cats = generate_synthetic_catalogues(
        dict(zip(fit.parameter_names, fit.parameters)), m0, b, fit.duration_days, 200,
        seed=config.RANDOM_SEED + seed, verbose=False, background=background,
    )
    df = estimate_fractal_dimension(args[1], args[2])["df"]

    def features(t, lat, lon, mag):
        f = compute_nnd_features(t, lat, lon, mag, b_value=b, df=df)
        return features_to_matrix(f), f["has_parent"]

    def stack(subset):
        X, y = [], []
        for c in subset:
            x, keep = features(c["time"], c["latitude"], c["longitude"], c["magnitude"])
            X.append(x[keep]); y.append(c["label"][keep])
        return np.vstack(X).astype(np.float32), np.concatenate(y)

    order = np.random.default_rng(config.RANDOM_SEED + 7 + seed).permutation(200)
    X_train, y_train = stack([cats[i] for i in order[:100]])
    X_test, y_test = stack([cats[i] for i in order[100:]])
    reference = joblib.load(config.MODELS_DIR / "random_forest_model.joblib")
    reference = reference["model"] if isinstance(reference, dict) else reference
    model = RandomForestClassifier(**{**reference.get_params(), "random_state": config.RANDOM_SEED + seed})
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    X_real, keep = features(*args)
    real_pred = np.zeros(len(real), dtype=int)
    real_pred[keep] = model.predict(X_real[keep])
    phi = etas.background_probabilities()
    sd = (np.random.default_rng(config.RANDOM_SEED).random(len(real)) >= phi).astype(int)
    row = {
        "mc": mc, "bandwidth_km": bw, "cap": cap, "seed_offset": seed, "events": len(real),
        "b_value": b, "n": fit.branching_ratio, "p": float(fit.parameters[4]),
        "accuracy": accuracy_score(y_test, pred), "f1": f1_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "real_background_fraction_rf": float((real_pred == 0).mean()),
        "real_background_fraction_etas": float(phi.mean()),
        "rf_vs_etas_agreement": float((real_pred == sd).mean()),
        "rf_vs_etas_kappa": cohen_kappa_score(real_pred, sd),
    }
    if cap != 0.97 or bw != 30.0:  # the unchanged main model on this different generator
        other = reference.predict(X_test)
        row["main_model_on_this_generator_accuracy"] = accuracy_score(y_test, other)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(row, indent=2))
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    for scenario in sys.argv[1:] or SCENARIOS:
        run(scenario, **SCENARIOS[scenario])
