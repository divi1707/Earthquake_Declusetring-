"""Recompute the scores of q4_misspecification.py from the saved events."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "experiments" / "q4_misspecification"
FAIL = []


def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")
    if not ok:
        FAIL.append(label)


base = json.loads((ROOT / "results" / "validation_summary.json").read_text())["synthetic_test"]["methods"]
etas = json.loads((ROOT / "results" / "etas_parameters.json").read_text())
beta = etas["b_value"] * np.log(10)

for path in sorted(OUT.glob("*.json")):
    if path.name == "baseline_fingerprint.json":
        continue
    s = json.loads(path.read_text()); name = s["scenario"]
    ev = np.load(OUT / f"{name}_events.npz")
    y, rank = ev["y"], ev["rank"]
    check(f"{name}: background iff generation 1", np.array_equal(y == 0, rank == 1))
    rf = (ev["p_rf"] >= 0.5).astype(int)
    check(f"{name}: RF accuracy recomputed", abs((rf == y).mean() - s["rf"]["accuracy"]) < 1e-12)
    emap = (ev["phi"] < 0.5).astype(int)
    check(f"{name}: ETAS-MAP accuracy recomputed", abs((emap == y).mean() - s["etas_map"]["accuracy"]) < 1e-12)
    check(f"{name}: RF mean prob <-> hard-label bias recomputed",
          abs(s["rf"]["expected_background_fraction_bias_mean"] - np.mean([(1 - ev["p_rf"][ev["catalogue"] == i]).mean()
              - (y[ev["catalogue"] == i] == 0).mean() for i in np.unique(ev["catalogue"])])) < 1e-12)
    check(f"{name}: true background fraction recomputed", abs((y == 0).mean() - s["true_background_fraction"]) < 1e-12)
    P = s["parameters"]
    n = P["A"] * beta / (beta - P["alpha"])
    check(f"{name}: branching ratio as stored", abs(n - s["branching_ratio"]) < 1e-9, f"{n:.3f}")
    check(f"{name}: alpha < beta", P["alpha"] < beta)
    size_ok = abs(s["median_catalogue_size"] / s["target_size"] - 1) < 0.15
    check(f"{name}: median size within 15% of target", size_ok,
          f"{s['median_catalogue_size']:.0f} vs {s['target_size']:.0f}")
    check(f"{name}: no truncated catalogue", s["truncated_catalogues"] == 0)

# The control scenario reproduces the baseline validation within sampling error
c = json.loads((OUT / "control.json").read_text())
for m, key in (("rf", "ml"), ("nnd", "nnd"), ("etas_sd", "sd")):
    se = c[m]["per_catalogue_accuracy_sd"] / np.sqrt(c[m]["n_catalogues_scored"])
    diff = c[m]["accuracy"] - base[key]["accuracy"]
    check(f"control {m} accuracy matches baseline (|diff| < 3 SE)", abs(diff) < 3 * se + 1e-3,
          f"{c[m]['accuracy']:.4f} vs {base[key]['accuracy']:.4f} (SE {se:.4f})")

print("\nALL CHECKS PASSED" if not FAIL else f"\nFAILED: {FAIL}")
sys.exit(bool(FAIL))
