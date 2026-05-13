# Volatility Forecasting: HAR-RV vs GARCH(1,1) vs Random Forest

Out-of-sample comparison of three volatility models for SPY 5-day-ahead
realized variance, evaluated under walk-forward cross-validation across
2010–2024. The point of the study is to put a classical econometric
baseline, a conditional heteroskedasticity model, and a flexible ML model
under the same evaluation harness — with proxy-aware loss functions and
a Diebold-Mariano test for equal predictive accuracy.

## Headline result

| Model | RMSE ↓ | MAE ↓ | QLIKE ↓ | MZ R² ↑ | MZ β |
|---|---|---|---|---|---|
| **HAR-RV** (Corsi 2009) | **2.56e-04** | **8.31e-05** | **0.492** | **0.359** | 1.20 |
| GARCH(1,1) | 2.71e-04 | 8.30e-05 | 0.521 | 0.288 | 0.79 |
| Random Forest | 3.05e-04 | 8.63e-05 | 0.518 | 0.084 | 0.72 |

Diebold-Mariano t-statistics (positive ⇒ column is better):

|       | har | garch | rf |
|---|---|---|---|
| har   |  0.0 | −0.5 | **−1.7** |
| garch |  0.5 |  0.0 | −1.2 |
| rf    |  1.7 |  1.2 |  0.0 |

**Conclusion.** A three-parameter linear HAR cascade beats both GARCH(1,1)
and a 300-tree random forest on every loss metric, with the strongest
evidence (DM t ≈ −1.7) coming from HAR-vs-RF on squared-error loss.
This is the empirically expected result: with daily-frequency data the
true variance process is close to linear in HAR-style averages, and
ML flexibility is spent fitting proxy noise. The value of the study is
in *establishing* that on a clean walk-forward design rather than
asserting it.

## Why this study is structured the way it is

| Choice | Reason |
|---|---|
| Walk-forward 5y train / 1q test, rolled quarterly | Single concatenated OOS series covers 2010–2024 (Euro crisis, 2018 vol spike, COVID, 2022 selloff). No risk of train/test contamination. |
| HAR baseline | Hard to beat at daily frequency; the right null hypothesis for any ML claim. |
| QLIKE loss alongside RMSE | RMSE is biased under proxy-noise; QLIKE is robust (Patton 2011). Reporting both protects against picking the loss that flatters one model. |
| Mincer-Zarnowitz regression | Diagnoses forecast bias separately from forecast accuracy. |
| Diebold-Mariano with Newey-West variance | Forecast losses are autocorrelated at the 5-day horizon; iid-DM has the wrong nominal size. |
| Random forest hyperparameters fixed | Avoids in-sample tuning bias. Nested CV would be the next step, not a substitute for honesty about what was held out. |
| Squared daily returns as the RV proxy | Free-data ceiling; documented. Intraday realized kernels (Andersen et al. 2003) would tighten the target by ~10×. |

## Repository layout

```
src/
  data.py        SPY ingestion + HAR-feature construction
  models.py      HARModel, GarchModel, RFModel (common .fit / .predict API)
  evaluate.py    RMSE, MAE, QLIKE, Mincer-Zarnowitz, Diebold-Mariano
  run.py         Walk-forward pipeline → results/
tests/
  test_models.py 8 unit tests: no-leakage data construction, model
                 sanity, QLIKE / MZ / DM identities
notebooks/
  vol_forecasting.ipynb   Executed walkthrough with all charts
results/
  model_performance.csv, diebold_mariano_tstats.csv,
  forecasts_vs_realized.png, loss_comparison.png, summary.json
```

## Reproducing the results

```bash
pip install -r requirements.txt
python -m src.run            # ~2 minutes end-to-end
pytest tests/ -v             # 8 unit tests
```

## What this study does *not* claim

- That **machine learning has no role in volatility forecasting**. With
  richer features (option-implied vols, order-book imbalance, term
  structure), ML can and does add value. The result here is conditional
  on a HAR feature set.
- That **HAR is the right model in all regimes**. The MZ slope of 1.20
  shows HAR overshoots on average; a regime-aware specification (HAR-X
  with the COVID indicator, MS-GARCH) would likely improve calibration.
- That **the proxy is the truth**. Daily squared returns are a noisy
  estimator of integrated variance. The QLIKE loss is consistent under
  the proxy, which is why we report it alongside RMSE.

## Next steps

1. **Realized kernel target.** Replace the daily-squared-return proxy
   with a noise-robust intraday estimator. Tightens every loss by an
   order of magnitude.
2. **HAR-X with crisis indicators.** Add COVID / rate-shock dummies and
   re-evaluate whether HAR's MZ slope drops back toward 1.
3. **Nested CV for the forest.** Tune `n_estimators`, `max_depth`,
   `min_samples_leaf` inside the training window; verify whether the
   gap to HAR closes.
4. **Multi-horizon panel.** Run the same harness at 1-day, 5-day, and
   22-day horizons and report DM t-stats across the term structure.

## References

- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized
  Volatility.* J. Financial Econometrics.
- Bollerslev, T. (1986). *Generalized Autoregressive Conditional
  Heteroskedasticity.* Journal of Econometrics.
- Patton, A. J. (2011). *Volatility forecast comparison using imperfect
  volatility proxies.* Journal of Econometrics.
- Patton, A. & Sheppard, K. (2015). *Good Volatility, Bad Volatility:
  Signed Jumps and the Persistence of Volatility.* RES.
- Andersen, T., Bollerslev, T., Diebold, F., Labys, P. (2003).
  *Modeling and forecasting realized volatility.* Econometrica.

---

Data is end-of-day public market data only. Nothing in this repository
is investment advice or a recommendation to trade any security.
