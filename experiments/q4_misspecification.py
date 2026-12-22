"""Test of the trained Random Forest on catalogues from other ETAS generators.

Each scenario changes one part of the generator (n, p, c, alpha, D or the
background).  mu is rescaled so the median catalogue size stays the same.  The
forest, the NND threshold and ETAS with the original fitted parameters are then
applied to 50 new catalogues.

    python experiments/q4_misspecification.py            # all scenarios
    python experiments/q4_misspecification.py n0.50 bgU  # selected scenarios"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.background import SmoothedBackground  # noqa: E402
from src.data_preprocessing import load_processed_catalogue  # noqa: E402
from src.declustering import estimate_nnd_threshold, nnd_labels_from_eta  # noqa: E402
from src.etas_model import background_probabilities_for_arrays  # noqa: E402
from src.nnd_features import compute_nnd_features, features_to_matrix  # noqa: E402
from src.synthetic_catalogue import simulate_etas_catalogue  # noqa: E402

OUT = ROOT / "results" / "experiments" / "q4_misspecification"
N_CATALOGUES = 50          # test catalogues per scenario
N_PILOT = 40               # catalogues per calibration round for mu
SEED_BASE = config.RANDOM_SEED + 4000  # disjoint from every baseline seed

ETAS = json.loads((ROOT / "results" / "etas_parameters.json").read_text())
NND = json.loads((ROOT / "results" / "features" / "nnd_parameters.json").read_text())
P0 = ETAS["parameters"]
M0 = float(ETAS["reference_magnitude_m0"])
B = float(ETAS["b_value"])
BETA = B * math.log(10.0)
T = float(ETAS["duration_days"])
N0 = float(ETAS["branching_ratio"])

# One change per scenario.  "bg" is the generator's background: "kde30"
# (baseline), "kde15", "kde60" or "uniform".
SCENARIOS: dict[str, dict] = {
    "control": dict(note="baseline generator, new random seeds"),
    "n0.50": dict(n=0.50, note="branching ratio 0.50 (A rescaled)"),
    "n0.70": dict(n=0.70, note="branching ratio 0.70 (A rescaled)"),
    "n0.85": dict(n=0.85, note="branching ratio 0.85 (A rescaled)"),
    "p1.20": dict(p=1.20, keep_window_n=True, note="Omori p = 1.20, within-window branching ratio kept"),
    "p1.40": dict(p=1.40, keep_window_n=True, note="Omori p = 1.40, within-window branching ratio kept"),
    "c0.1": dict(c=0.1, keep_window_n=True, note="Omori c = 0.1 day (10x), within-window branching ratio kept"),
    "alpha1.0": dict(alpha=1.0, note="alpha = 1.0, n kept at baseline (swarm-like)"),
    "alpha2.0": dict(alpha=2.0, note="alpha = 2.0, n kept at baseline (mainshock-dominated)"),
    "D5": dict(D=5.0, note="spatial scale D = 5 km (about 0.5x)"),
    "D20": dict(D=20.0, note="spatial scale D = 20 km (about 2x)"),
    "bgU": dict(bg="uniform", note="uniform background"),
    "bg15": dict(bg="kde15", note="15 km KDE background"),
    "bg60": dict(bg="kde60", note="60 km KDE background"),
    # Stress case: p changed at fixed asymptotic n, far more clustered than the data.
    "p1.20_n0.97": dict(p=1.20, note="STRESS CASE: Omori p = 1.20 at fixed asymptotic n = 0.97"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_fingerprint() -> dict:
    """Hashes of every baseline file under results/ (outside experiments/) and models/."""
    files = [p for p in sorted((ROOT / "results").rglob("*")) if p.is_file() and "experiments" not in p.parts]
    files += [p for p in sorted((ROOT / "models").rglob("*")) if p.is_file()]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def window_fraction(c: float, p: float) -> float:
    """Fraction of the normalised Omori-Utsu kernel within the catalogue length T."""
    return 1.0 - (1.0 + T / c) ** (1.0 - p)


def scenario_parameters(spec: dict) -> np.ndarray:
    p = dict(P0)
    for key in ("p", "c", "D"):
        if key in spec:
            p[key] = spec[key]
    if "alpha" in spec:  # keep n: A = n (beta - alpha) / beta
        p["alpha"] = spec["alpha"]
        p["A"] = N0 * (BETA - p["alpha"]) / BETA
    if "n" in spec:
        p["A"] = spec["n"] * (BETA - p["alpha"]) / BETA
    if spec.get("keep_window_n"):
        # The data constrain the branching ratio inside the 26-year window
        # (n times the Omori mass within T), not the asymptotic n.  Changing p
        # or c at fixed n would change the in-window clustering drastically
        # (p = 1.4 would be nearly critical), so A is rescaled to keep it.
        p["A"] *= window_fraction(P0["c"], P0["p"]) / window_fraction(p["c"], p["p"])
    return np.array([p[k] for k in config.ETAS_PARAMETER_NAMES], dtype=float)


_BACKGROUNDS: dict = {}


def background(kind: str):
    if kind == "uniform":
        return None
    if kind not in _BACKGROUNDS:
        cat = load_processed_catalogue()
        real = cat[cat.magnitude >= M0 - 1e-9]
        _BACKGROUNDS[kind] = SmoothedBackground(
            real.latitude.to_numpy(float), real.longitude.to_numpy(float),
            config.STUDY_REGION, float(kind[3:]),
        )
    return _BACKGROUNDS[kind]


def simulate(theta, bg_kind, seed):
    rng = np.random.default_rng(seed)
    return simulate_etas_catalogue(theta, M0, B, config.STUDY_REGION, T, rng, background=background(bg_kind))


def evaluate_catalogue(args):
    """Simulate one catalogue and apply the three methods.  Returns per-event arrays."""
    theta, bg_kind, seed, model_path = args
    model = joblib.load(model_path)
    model = model["model"] if isinstance(model, dict) else model
    cat = simulate(theta, bg_kind, seed)
    f = compute_nnd_features(cat["time"], cat["latitude"], cat["longitude"], cat["magnitude"],
                             b_value=NND["b_value"], df=NND["df"])
    keep = f["has_parent"]
    X = features_to_matrix(f)[keep]
    p_rf = model.predict_proba(X.astype(float))[:, 1]
    log_eta1 = f["log_eta"][keep, 0]
    try:
        thr = estimate_nnd_threshold(log_eta1)["threshold_log10_eta"]
        nnd = nnd_labels_from_eta(log_eta1, thr)
    except ValueError:  # unimodal: NND undefined for this catalogue
        thr, nnd = float("nan"), np.full(keep.sum(), -1)
    phi = background_probabilities_for_arrays(cat["time"], cat["latitude"], cat["longitude"],
                                              cat["magnitude"], M0, B, P0)[keep]
    u = np.random.default_rng(seed + 1).random(phi.size)
    sd = np.where(u < phi, 0, 1)
    return dict(y=cat["label"][keep], rank=cat["rank"][keep], p_rf=p_rf, nnd=nnd, phi=phi, sd=sd,
                n_events=int(cat["time"].size), truncated=bool(cat["truncated"]), nnd_threshold=thr)


def scores(y, pred):
    m = pred >= 0
    y, pred = y[m], pred[m]
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    rec_t = tp / max(tp + fn, 1); rec_b = tn / max(tn + fp, 1)
    return dict(accuracy=(tp + tn) / max(y.size, 1), balanced_accuracy=0.5 * (rec_t + rec_b),
                f1=2 * tp / max(2 * tp + fp + fn, 1), recall_triggered=rec_t, recall_background=rec_b,
                n=int(y.size))


def summarise(rows: list[dict]) -> dict:
    y = np.concatenate([r["y"] for r in rows])
    out = {"n_catalogues": len(rows), "n_events_scored": int(y.size),
           "mean_catalogue_size": float(np.mean([r["n_events"] for r in rows])),
           "truncated_catalogues": int(sum(r["truncated"] for r in rows)),
           "true_background_fraction": float((y == 0).mean())}
    # etas_map: the deterministic ETAS rule (background if phi >= 0.5) with the
    # same misspecified parameters as etas_sd.  It is the fair counterpart of
    # the forest's 0.5 threshold; random thinning (etas_sd) adds label noise.
    preds = {"rf": lambda r: (r["p_rf"] >= 0.5).astype(int), "nnd": lambda r: r["nnd"],
             "etas_sd": lambda r: r["sd"], "etas_map": lambda r: (r["phi"] < 0.5).astype(int)}
    for name, fn in preds.items():
        pooled = scores(y, np.concatenate([fn(r) for r in rows]))
        per_acc, per_bias = [], []
        for r in rows:
            pr = fn(r); ok = pr >= 0
            if ok.sum() == 0:
                continue
            per_acc.append(float((pr[ok] == r["y"][ok]).mean()))
            per_bias.append(float((pr[ok] == 0).mean() - (r["y"][ok] == 0).mean()))
        pooled.update(
            per_catalogue_accuracy_mean=float(np.mean(per_acc)), per_catalogue_accuracy_sd=float(np.std(per_acc, ddof=1)),
            background_fraction_bias_mean=float(np.mean(per_bias)),
            background_fraction_bias_sd=float(np.std(per_bias, ddof=1)),
            n_catalogues_scored=len(per_acc),
        )
        out[name] = pooled
    # Expected (probability-based) background fractions, no thresholding.
    out["rf"]["expected_background_fraction_bias_mean"] = float(np.mean(
        [(1 - r["p_rf"]).mean() - (r["y"] == 0).mean() for r in rows]))
    out["etas_sd"]["expected_background_fraction_bias_mean"] = float(np.mean(
        [r["phi"].mean() - (r["y"] == 0).mean() for r in rows]))
    out["etas_map"]["expected_background_fraction_bias_mean"] = out["etas_sd"]["expected_background_fraction_bias_mean"]
    return out


def run(name: str, spec: dict, pool: ProcessPoolExecutor, target_size: float, model_path: Path) -> dict:
    index = list(SCENARIOS).index(name)
    theta = scenario_parameters(spec)
    bg_kind = spec.get("bg", "kde30")
    started = time.time()
    # 1. rescale mu so that the median catalogue size matches the baseline
    #    synthetic catalogues.  The median, not the mean: for large alpha the
    #    cluster-size distribution is heavy-tailed and the mean is dominated by
    #    rare giant sequences.  Two rounds, since the median is only close to
    #    proportional to mu.
    mu_scale = 1.0
    for round_ in range(2):
        pilot_seeds = [SEED_BASE + 100_000 * index + 50_000 + 1000 * round_ + i for i in range(N_PILOT)]
        trial = theta.copy(); trial[0] *= mu_scale
        pilot = [c["time"].size for c in pool.map(simulate, [trial] * N_PILOT, [bg_kind] * N_PILOT, pilot_seeds)]
        mu_scale *= target_size / float(np.median(pilot))
    theta[0] *= mu_scale
    # 2. test catalogues
    seeds = [SEED_BASE + 100_000 * index + i for i in range(N_CATALOGUES)]
    rows = list(pool.map(evaluate_catalogue, [(theta, bg_kind, s, model_path) for s in seeds]))
    summary = summarise(rows)
    beta_n = theta[1] * BETA / (BETA - theta[2])
    summary.update(scenario=name, note=spec["note"], background=bg_kind,
                   parameters=dict(zip(config.ETAS_PARAMETER_NAMES, map(float, theta))),
                   branching_ratio=float(beta_n),
                   branching_ratio_within_window=float(beta_n * window_fraction(theta[3], theta[4])), mu_scale=float(mu_scale),
                   pilot_median_size_last_round=float(np.median(pilot)), target_size=target_size,
                   median_catalogue_size=float(np.median([r["n_events"] for r in rows])),
                   seconds=round(time.time() - started, 1))
    np.savez_compressed(OUT / f"{name}_events.npz",
                        **{k: np.concatenate([r[k] for r in rows]) for k in ("y", "rank", "p_rf", "nnd", "phi", "sd")},
                        catalogue=np.concatenate([np.full(r["y"].size, i) for i, r in enumerate(rows)]))
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=2))
    return summary


def resummarise(name: str) -> None:
    """Recompute the method scores of a finished scenario from its saved events."""
    ev = np.load(OUT / f"{name}_events.npz")
    rows = []
    for i in np.unique(ev["catalogue"]):
        m = ev["catalogue"] == i
        rows.append({k: ev[k][m] for k in ("y", "rank", "p_rf", "nnd", "phi", "sd")} | {"n_events": 0, "truncated": False})
    fresh = summarise(rows)
    stored = json.loads((OUT / f"{name}.json").read_text())
    stored.update({k: fresh[k] for k in ("rf", "nnd", "etas_sd", "etas_map")})
    (OUT / f"{name}.json").write_text(json.dumps(stored, indent=2))


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    before = baseline_fingerprint()
    model_path = ROOT / "models" / "random_forest_model.joblib"
    flat = np.load(ROOT / "results" / "synthetic" / "synthetic_catalogues.npz")
    target = float(np.median(np.bincount(flat["catalogue_id"])[1:]))
    print(f"target median catalogue size (baseline synthetic) = {target:.1f}")
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in names:
            s = run(name, SCENARIOS[name], pool, target, model_path)
            print(f"{name:9s} n={s['branching_ratio']:.3f} size={s['mean_catalogue_size']:.0f} "
                  f"bg_true={s['true_background_fraction']:.3f} | "
                  + " | ".join(f"{m} acc={s[m]['accuracy']:.3f} bal={s[m]['balanced_accuracy']:.3f} "
                               f"bias={s[m]['background_fraction_bias_mean']:+.3f}" for m in ("rf", "etas_map", "etas_sd", "nnd"))
                  + f"  ({s['seconds']} s)", flush=True)
    after = baseline_fingerprint()
    assert before == after, "a baseline file changed during the experiment"
    (OUT / "baseline_fingerprint.json").write_text(json.dumps(after, indent=2))
    print("baseline files unchanged:", len(after), "files")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--resummarise"]:  # rescore saved scenarios, no simulation
        for scenario in sys.argv[2:] or [n for n in SCENARIOS if (OUT / f"{n}.json").exists()]:
            resummarise(scenario)
    else:
        main(sys.argv[1:] or list(SCENARIOS))
