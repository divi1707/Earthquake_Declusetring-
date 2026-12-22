# Changelog

The numbers in each entry are the ones for that version.

## 2.2 - December 2026

Fixed the nearest-neighbour proximity. The code used eta = t r^df 10^(-0.5 b m), but
equation 1 of the paper has 10^(-b m), with half of the exponent in T and half in R.
T and R were already correct. The features, forest, NND threshold, sensitivity runs
and the test on other ETAS generators were recalculated. The ETAS fit and the
stochastic declustering do not use eta and did not change.

| | Version 2.1 | Version 2.2 |
|---|---|---|
| Random Forest accuracy | 0.897 | 0.891 |
| Random Forest balanced accuracy | 0.900 | 0.895 |
| Random Forest F1 | 0.908 | 0.903 |
| Random Forest background share | 46.3 % (395) | 47.3 % (404) |
| NND accuracy | 0.821 | 0.803 |
| NND background share | 58.0 % (495) | 58.5 % (500) |
| Balanced accuracy, 14 other generators | 0.850-0.958 | 0.847-0.957 |
| ETAS rule minus forest, balanced accuracy | 0.1 to 1.2 points | 0.1 to 1.8 points |

The dashed threshold line in figures 2, 3 and 4 now matches the NND labels.

## 2.1 - December 2026

Tested the trained forest on 50 new catalogues from each of 14 other ETAS
generators. Each one changes a single ingredient: n, p, c, alpha, D or the
background. The code is in `experiments/` and the results are in
`results/experiments/`.

* Balanced accuracy is 0.850-0.958. The lowest value is for D = 20 km.
* The forest is not more accurate than ETAS when both use a 0.5 cut-off. The ETAS
  rule (background if phi >= 0.5) has a balanced accuracy 0.1 to 1.2 points higher in
  all 15 cases,
  including the control. Version 2.0 compared the forest only with random
  thinning, which adds label noise.
* Counting events with a 0.5 cut-off overestimates the background share by about
  3.5 points. Summing probabilities is nearly unbiased. For the real catalogue the
  forest gives 374 events (43.8 %) by summing and 395 (46.3 %) by counting.
* The forest inherits the assumptions of the ETAS model it was trained on. With a
  true n of 0.5, summing its probabilities underestimates the background share by
  8.6 points (ETAS 7.7).

## 2.0 - corrections, December 2026

The main results changed:

| | Version 1 (submitted report) | Version 2 |
|---|---|---|
| Random Forest accuracy | 0.941 | 0.897 |
| Background share | 30 % | 46 % |
| Mc | 4.3 | 4.20 |
| Events used | 716 | 854 |

### Errors fixed

1. Real events were given neighbours from all 1342 events, although the forest was
   trained on M >= m0 only. Fixing this alone moved the background share from 30 %
   to 35 %.
2. The magnitude bins were shifted by half a bin, so 133 events were missing from
   the b-value. Bins are now centred on the reported magnitudes.
3. Synthetic catalogues used a uniform background while the ETAS fit used a
   smoothed one. Both now use the same density.
4. Synthetic magnitudes are now rounded to 0.1, like the real ones.
5. The first event copied features from a later event. It is now background.
6. Events with fewer than ten earlier events are now included in training, as they
   are in the real catalogue.
7. The NND threshold is now estimated separately for each test catalogue.
8. The fractal dimension now uses only M >= m0 events.
9. Cross-validation now keeps each catalogue in one fold. Training accuracy fell
   from 1.000 to 0.959.
10. All three methods now classify the same 854 events. Events below m0 are marked
    "not classified" instead of "background".
11. The b-values of the background and triggered events use the same binning
    correction as the full catalogue.

### Checked

* The branching ratio stays at its limit (0.97) because the likelihood is almost
  flat above it: it differs by 2 log-likelihood units between n = 0.97 and n = 2.0.
  The ratio inside the 26-year window is 0.61. The model expects 843.8 events in
  the window and 854 were observed.
* Mc = 4.20 is reproduced, but b rises with Mc. With Mc = 4.4 there are 583 events,
  the accuracy is 0.912 and the background share is 49 %.

### Added

`verify.py`, `sensitivity.py`, `requirements-lock.txt`, figure 10, balanced
accuracy, and accuracy for each test catalogue.

### Still open

* The background uses one fixed bandwidth, and the real background share depends on
  it (42-51 %).
* Accuracy is only measured on catalogues from the fitted model.
* On synthetic data, stochastic declustering uses the true parameters, which gives
  it an advantage.
