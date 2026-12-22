# Earthquake declustering in the Western-Central Himalaya

This project separates the 2000-2025 earthquake catalogue of the
Western-Central Himalaya (26-34°N, 75-86°E) into background earthquakes and
triggered earthquakes (mostly aftershocks). A Random Forest is trained on
synthetic catalogues simulated from an ETAS model, where the true label of every
event is known, and then applied to the real catalogue. The result is compared
with two other methods: a nearest-neighbour distance (NND) threshold and ETAS
stochastic declustering.

The method follows Shcherbakov and Kothari (2025) [1]. Their MATLAB code is at
<https://github.com/rshcherb/SMLdecluster>.

## Results

The catalogue has 1342 events from USGS ComCat. The magnitude of completeness is
Mc = 4.20 (goodness of fit 90.9 %) and b = 1.027 ± 0.031, which leaves 854 events
above the reference magnitude m0 = 4.15.

| Method | Accuracy | Balanced accuracy | F1 | Background share, real catalogue |
|---|---|---|---|---|
| Random Forest | 89.1 % | 89.5 % | 0.903 | 47.3 % (404) |
| ETAS stochastic | 86.4 % | 86.2 % | 0.882 | 45.4 % (388) |
| NND threshold | 80.3 % | 82.8 % | 0.798 | 58.5 % (500) |

Accuracy is measured on 100 synthetic catalogues that were not used for training
(88 726 events, 58 % of them triggered). The real catalogue has no true labels, so
accuracy cannot be measured there.

![Background and triggered events for the three methods](figures/Himalayan_seismicity_and_declustring_analysis_figures/figure_03_background_aftershock_separation.png)

- The background share of the real catalogue is 43-51 %, depending on the
  bandwidth used to smooth the background.
- Summing the forest's probabilities gives a background share of 44.1 %. Counting
  events with a 0.5 cut-off gives 47.3 %, which is slightly too high.
- The forest was also tested on 14 ETAS generators with different parameters. Its
  balanced accuracy was 0.85-0.96. A simple ETAS rule (background if φ ≥ 0.5) was
  as accurate in every case, so the forest reproduces ETAS declustering but does
  not improve on it.

The full report is in [docs/revised_report.pdf](docs/revised_report.pdf). Changes
between versions, including errors in the first version, are in
[CHANGELOG.md](CHANGELOG.md).

## Method

1. **Magnitudes.** Mc is the lowest magnitude where the Gutenberg-Richter fit
   reaches 90 % goodness of fit (Wiemer and Wyss 2000), because 95 % is never
   reached. The b-value is the maximum-likelihood estimate.
2. **ETAS model.** Eight parameters `[mu, A, alpha, c, p, D, q, gamma]` are fitted
   by maximum likelihood to the events with M ≥ m0:

   ```
   lambda(t,x,y) = mu u(x,y) + sum_{t_i<t} kappa(m_i) g(t-t_i) f(x-x_i, y-y_i; m_i)

   kappa(m) = A exp(alpha (m - m0))
   g(t)     = ((p-1)/c) (1 + t/c)^(-p)
   f(r;m)   = (q-1) / (pi D_m^2) (1 + r^2/D_m^2)^(-q),   D_m = D exp(0.5 gamma (m-m0))
   ```

3. **Synthetic catalogues.** 200 labelled catalogues are simulated from the fitted
   model, 100 for training and 100 for testing.
4. **Features.** Each event has 31 features: `log10(eta)`, `log10(T)` and
   `log10(R)` for its ten nearest neighbours, and the magnitude difference to the
   first one:

   ```
   eta_ij = t_ij r_ij^df 10^(-b m_i) = T_ij R_ij
   T_ij   = t_ij 10^(-b m_i / 2)
   R_ij   = r_ij^df 10^(-b m_i / 2)
   ```

5. **Random Forest.** 100 trees. The parameters are chosen by 3-fold
   cross-validation that keeps each catalogue in a single fold.
6. **Checks on the real catalogue.** The background events of each method are
   compared with a Poisson process using the Kolmogorov-Smirnov and Brown-Zhao
   tests. The NND background fails the first test (p = 0.009).

## Differences from the paper

- The background density is estimated once with a 30 km Gaussian kernel and then
  kept fixed. The paper re-estimates it together with the other parameters.
- The fit uses L-BFGS-B instead of MATLAB `fmincon`, with the branching ratio
  limited to 0.97.
- The part of the spatial kernel outside the study region is approximated, and
  the corners are ignored.
- The forest has 100 trees (30 bagged trees in the paper).
- There is one fixed train/test split. The paper repeats the split.
- The fractal dimension is estimated from this catalogue, over 2-120 km.
- Only the basic NND threshold is used, not the version of Zaliapin and Ben-Zion
  (2020).

## Limitations

- Accuracy is only known on synthetic catalogues from the ETAS model. Real
  catalogues also have magnitude errors, missing events and other kinds of
  clustering, so these values are probably optimistic.
- The fitted branching ratio (0.97) is at its upper limit because the data do not
  constrain it. The ratio inside the 26-year window, about 0.61, is better
  constrained.
- The background share depends on the smoothing bandwidth: 51 % for 15 km, 47 % for
  30 km and 43 % for 60 km.
- Mc may be higher than 4.2, because b keeps rising with Mc (1.16 at 4.4, 1.27 at
  4.6).
- The standard errors of the ETAS parameters are probably too small, because they ignore
  the limit on the branching ratio.

## Running the code

Python 3.10 or newer is needed. The results here were made with Python 3.12 and
the versions in `requirements-lock.txt`.

```
python -m pip install -r requirements.txt
python main.py          # menu, one step at a time
python main.py --all    # everything
```

The trained model is not in the repository. Run `main.py`
(option 7 or `--all`) before these:

```
python verify.py                              # recomputes the main numbers separately
python sensitivity.py                         # other seeds, Mc and bandwidths
python experiments/q4_misspecification.py     # the 14 other ETAS generators
python experiments/check_q4.py
python experiments/plot_q4.py
```

| Folder | Content |
|---|---|
| `data/` | USGS catalogue and the cleaned version |
| `src/` | Code for each step. Settings are in `src/config.py` |
| `experiments/` | Test on other ETAS generators |
| `results/`, `figures/` | Output of the code |
| `docs/` | Report (PDF and LaTeX) |

## Credits

This started as a group project for Fundamentals of AIML (ESC-351), Department of
Earth Sciences, IIT Roorkee, presented to Prof. Simanchal Padhy. Group members:
Bharat Singh, Divyansh Ghunawat, Geet Sabale, Maloth Rahul, Moken Lollen,
Pankaj Kumar and Vidit Arya.

## References

1. Shcherbakov, R. and Kothari, S. (2025). Earthquake Declustering Using
   Supervised Machine Learning. *BSSA*, 115(4), 1627. doi:10.1785/0120250004
2. Baiesi, M. and Paczuski, M. (2004). Scale-free networks of earthquakes and
   aftershocks. *Physical Review E*, 69, 066106.
3. Zaliapin, I. and Ben-Zion, Y. (2020). Earthquake declustering using the
   nearest-neighbour approach in space-time-magnitude domain. *JGR Solid Earth*,
   125, e2018JB017120.
4. Zhuang, J., Ogata, Y. and Vere-Jones, D. (2002). Stochastic declustering of
   space-time earthquake occurrences. *JASA*, 97, 369-380.
5. Ogata, Y. (1988). Statistical models for earthquake occurrences and residual
   analysis for point processes. *JASA*, 83, 9-27.
6. Wiemer, S. and Wyss, M. (2000). Minimum magnitude of completeness in earthquake
   catalogs. *BSSA*, 90, 859-869.
7. Aki, K. (1965). Maximum likelihood estimate of b in the formula
   log N = a - bM and its confidence limits. *Bull. Earthquake Res. Inst.*, 43,
   237-239.
8. Utsu, T. (1965). A method for determining the value of b in a formula
   log n = a - bM. *Geophys. Bull. Hokkaido Univ.*, 13, 99-103.
9. Shi, Y. and Bolt, B. A. (1982). The standard error of the magnitude-frequency
   b value. *BSSA*, 72, 1677-1687.
10. Brown, T. J. and Zhao, L. (2002). A test for independence of a marked point
    process. Technical report, University of California, Berkeley.
11. Luen, B. and Stark, P. B. (2012). Poisson tests of declustered catalogues.
    *Geophysical Journal International*, 189, 691-700.
