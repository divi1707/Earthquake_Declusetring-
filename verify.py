"""Recompute the main results with separate code and compare them with the saved
files.  Exit status 1 if anything differs."""
import json, math, sys
import joblib, numpy as np, pandas as pd

R, FAIL = "results", []
def check(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")
    if not ok: FAIL.append(label)
load = lambda p: json.load(open(p))

raw = pd.read_csv("data/Area_B_Earthquake_Catalogue_M3.csv")
cat = pd.read_csv("data/processed_catalogue.csv")
check("catalogue size matches raw file", len(raw) == len(cat), f"{len(cat)}")

# ---- Mc, b, goodness of fit
ma = load(f"{R}/magnitude_analysis.json")
k = np.rint(cat.magnitude.to_numpy() * 10).astype(int)
mc = int(round(ma["selected_mc"] * 10))
sel = cat.magnitude.to_numpy()[cat.magnitude.to_numpy() >= (mc - 0.5) / 10]
b = math.log10(math.e) / (sel.mean() - (mc - 0.5) / 10)
check("b-value", abs(b - ma["b_value"]) < 1e-6, f"{b:.4f}, n={sel.size}")
bins = np.arange(mc, k.max() + 1)
obs = np.array([(k >= i).sum() for i in bins], float)
pred = obs[0] * 10 ** (-b * (bins - mc) / 10)
gof = 100 * (1 - np.abs(obs - pred).sum() / obs.sum())
check("goodness of fit", abs(gof - ma["goodness_of_fit_R_percent"]) < 0.05, f"{gof:.2f}%")
m0 = ma["reference_magnitude_m0"]
etas = load(f"{R}/etas_parameters.json")
n_fit = int((cat.magnitude >= m0).sum())
check("ETAS threshold equals m0", etas["n_events_used"] == n_fit, f"{n_fit}")
P = etas["parameters"]; beta = ma["b_value"] * math.log(10)
n = P["A"] * beta / (beta - P["alpha"])
check("branching ratio formula", abs(n - etas["branching_ratio"]) < 1e-9, f"{n:.4f}")
w = etas["finite_window"]
check("MLE identity: sum(phi) = mu*T", abs(w["sum_background_probability"] - w["compensator_background"]) < 0.5,
      f"{w['sum_background_probability']:.2f} vs {w['compensator_background']:.2f}")

# ---- KDE integrates to one
from src.background import SmoothedBackground
region = dict(lat_min=26, lat_max=34, lon_min=75, lon_max=86)
s = cat[cat.magnitude >= m0].reset_index(drop=True)
kde = SmoothedBackground(s.latitude, s.longitude, region, 30.0)
ny, nx = 240, 300
lat = 26 + 8 * (np.arange(ny) + .5) / ny; lon = 75 + 11 * (np.arange(nx) + .5) / nx
total = sum(kde.density(np.full(nx, y), lon).sum() for y in lat) * (kde.width / nx) * (kde.height / ny)
check("background KDE integrates to 1", abs(total - 1) < 2e-3, f"{total:.5f}")

# ---- brute-force NND features
info = load(f"{R}/features/nnd_parameters.json"); df, bb, wt = info["df"], info["b_value"], info["w"]
def brute(t, la, lo, mag, j):
    rows = []
    for i in range(len(t)):
        dt = t[j] - t[i]
        if dt <= 0: continue
        p1, p2 = math.radians(la[i]), math.radians(la[j])
        h = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(lo[j]-lo[i])/2)**2
        r = 2 * 6371.0088 * math.asin(math.sqrt(h))
        if not info["r_min_km"] <= r <= info["r_max_km"]: continue
        f = 10 ** (-wt * bb * mag[i])
        rows.append((dt * r**df * f, dt * f**0.5, r**df * f**0.5, mag[i]))
    if not rows: return None
    rows.sort()
    top = rows[:10] + [rows[:10][-1]] * (10 - len(rows[:10]))
    return np.array([math.log10(v) for row in top for v in row[:3]] + [rows[0][3] - mag[j]])

real = np.load(f"{R}/features/features_real.npz")
idx = np.flatnonzero(cat.magnitude.to_numpy() >= m0)
args = [s[c].to_numpy() for c in ("days_since_start", "latitude", "longitude", "magnitude")]
worst = 0.0
for local, glob in enumerate(idx):
    v = brute(*args, local)
    if v is not None: worst = max(worst, np.abs(v - real["X"][glob]).max())
check("real NND features (all events)", worst < 1e-6, f"max diff {worst:.1e}")

test = np.load(f"{R}/features/features_test.npz")
syn = np.load(f"{R}/synthetic/synthetic_catalogues.npz")
cid = int(test["catalogue_id"][0]); m = syn["catalogue_id"] == cid
sa = [syn[c][m] for c in ("time", "latitude", "longitude", "magnitude")]
rows = [v for v in (brute(*sa, j) for j in range(m.sum())) if v is not None]
saved = test["X"][test["catalogue_id"] == cid]
check(f"synthetic NND features (catalogue {cid})", len(rows) == len(saved) and np.abs(np.array(rows) - saved).max() < 1e-4)
check("synthetic magnitudes on 0.1 grid", np.allclose(syn["magnitude"] * 10, np.rint(syn["magnitude"] * 10)))
check("synthetic events inside region and window",
      syn["latitude"].min() >= 26 and syn["latitude"].max() <= 34 and syn["longitude"].min() >= 75
      and syn["longitude"].max() <= 86 and syn["time"].min() >= 0 and syn["time"].max() <= etas["duration_days"])
check("labels: background iff generation 1", np.array_equal(syn["label"] == 0, syn["rank"] == 1))

# ---- train/test separation and metrics
train = np.load(f"{R}/features/features_train.npz")
overlap = set(train["catalogue_id"]) & set(test["catalogue_id"])
check("train/test catalogues disjoint", not overlap)
model = joblib.load("models/random_forest_model.joblib")
model = model["model"] if isinstance(model, dict) else model
p, y = model.predict_proba(test["X"].astype(float))[:, 1] >= 0.5, test["y"].astype(bool)
tp, tn, fp, fn = (p & y).sum(), (~p & ~y).sum(), (p & ~y).sum(), (~p & y).sum()
acc, f1 = (tp+tn)/y.size, 2*tp/(2*tp+fp+fn)
val = load(f"{R}/validation_summary.json")["synthetic_test"]["methods"]["ml"]
check("accuracy and F1", abs(acc - val["accuracy"]) < 1e-9 and abs(f1 - val["f1"]) < 1e-9,
      f"acc={acc:.4f} F1={f1:.4f} balanced={0.5*(tp/(tp+fn)+tn/(tn+fp)):.4f}")
per = [(p[test['catalogue_id']==c] == y[test['catalogue_id']==c]).mean() for c in np.unique(test['catalogue_id'])]
print(f"       per catalogue: min {min(per):.4f} median {np.median(per):.4f} max {max(per):.4f}")

# ---- same real events for all three methods
ml = pd.read_csv(f"{R}/classification/real_classification.csv")
nnd = pd.read_csv(f"{R}/comparison/nnd_results.csv"); sd = pd.read_csv(f"{R}/comparison/sd_results.csv")
sets = [set(f.event_id[f[c] >= 0]) for f, c in ((ml, "ml_label"), (nnd, "nnd_label"), (sd, "sd_label"))]
check("three methods use identical events >= m0", sets[0] == sets[1] == sets[2] == set(s.event_id), f"{len(sets[0])}")
q = sd.etas_background_probability[idx].to_numpy(); bg = ml.ml_label[idx].to_numpy() == 0
print(f"       RF vs ETAS expected agreement over all thinning draws: {100*np.where(bg, q, 1-q).mean():.1f}%")

print("\nALL CHECKS PASSED" if not FAIL else f"\nFAILED: {FAIL}")
sys.exit(bool(FAIL))
