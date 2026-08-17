# TabPFN Predictor Comparison Report

Side comparison to `training_report.md` (LightGBM) -- same split, same targets, same ablation structure. Not used for the actual pipeline unless it clearly wins.

- Split (stratified by category): train=701, test=234 (calibration set unused in this comparison)
- Total time: 338.1s for 22 target/feature-set combos

## Ablation: color-only (20d) vs. multi-modal (532d)

| target | color MAE | mm MAE | color RMSE | mm RMSE | color r | mm r |
|---|---|---|---|---|---|---|
| classic | 2.454 | 1.373 | 2.795 | 1.853 | 0.173 | 0.757 |
| simple | 1.828 | 1.296 | 2.446 | 1.849 | 0.165 | 0.663 |
| elegant | 0.999 | 0.656 | 1.675 | 1.125 | 0.174 | 0.754 |
| demure | 2.122 | 1.219 | 2.640 | 1.680 | 0.301 | 0.794 |
| calm | 2.137 | 1.282 | 2.606 | 1.757 | 0.339 | 0.772 |
| dark | 1.136 | 1.017 | 1.991 | 1.901 | 0.891 | 0.901 |
| hard | 0.867 | 0.626 | 1.430 | 1.063 | 0.350 | 0.733 |
| premium | 0.786 | 0.424 | 1.304 | 0.736 | 0.233 | 0.841 |
| life | 1.516 | 1.113 | 1.956 | 1.485 | 0.108 | 0.672 |
| normal | 1.764 | 1.266 | 2.236 | 1.723 | 0.204 | 0.659 |
| mannish | 0.888 | 0.462 | 1.190 | 0.766 | 0.244 | 0.776 |

| **average** | **1.500** | **0.976** | **2.024** | **1.449** | **0.289** | **0.757** |

## Overfit check: train-set r vs. test-set r (multi-modal model)

| target | train r | test r | gap | predict+fit time |
|---|---|---|---|---|
| classic | 1.000 | 0.757 | 0.243 | 27.7s |
| simple | 1.000 | 0.663 | 0.337 | 28.5s |
| elegant | 0.998 | 0.754 | 0.244 | 28.2s |
| demure | 1.000 | 0.794 | 0.205 | 27.5s |
| calm | 1.000 | 0.772 | 0.228 | 27.8s |
| dark | 1.000 | 0.901 | 0.098 | 27.4s |
| hard | 1.000 | 0.733 | 0.267 | 27.7s |
| premium | 0.998 | 0.841 | 0.157 | 27.6s |
| life | 1.000 | 0.672 | 0.328 | 27.6s |
| normal | 1.000 | 0.659 | 0.341 | 27.3s |
| mannish | 1.000 | 0.776 | 0.224 | 27.5s |

**Average gap: 0.243** (LightGBM regularized comparison: 0.213 -- see training_report.md).

## Head-to-head vs. LightGBM (from training_report.md)

| model | avg color r | avg mm r | avg mm MAE | avg mm RMSE | avg overfit gap |
|---|---|---|---|---|---|
| LightGBM (regularized) | 0.223 | 0.713 | 1.132 | 1.544 | 0.213 |
| TabPFN | 0.289 | 0.757 | 0.976 | 1.449 | 0.243 |

Predictions saved to `predictions_test_tabpfn.csv` and `predictions_calibration_tabpfn.csv` -- same shape as the LightGBM predictions files, so Conformal Prediction can wrap either backend.