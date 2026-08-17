# Sentiment Predictor Training Report

- Split (stratified by category): train=701 (60%), calibration=234 (20%), test=234 (20%)
- Targets: 11 independent sentiment scales (of 22 columns / 11 bipolar pairs)
- Training time: 4.8s for 22 models

## Ablation: color-only (20d) vs. multi-modal (532d)

| target | color MAE | mm MAE | color RMSE | mm RMSE | color r | mm r |
|---|---|---|---|---|---|---|
| classic | 2.490 | 1.622 | 2.827 | 1.975 | 0.077 | 0.736 |
| simple | 1.926 | 1.405 | 2.461 | 1.871 | 0.062 | 0.664 |
| elegant | 1.042 | 0.764 | 1.672 | 1.243 | 0.180 | 0.688 |
| demure | 2.204 | 1.402 | 2.689 | 1.844 | 0.232 | 0.749 |
| calm | 2.191 | 1.420 | 2.679 | 1.869 | 0.250 | 0.742 |
| dark | 1.303 | 1.271 | 1.998 | 1.922 | 0.890 | 0.899 |
| hard | 0.933 | 0.739 | 1.466 | 1.193 | 0.274 | 0.637 |
| premium | 0.822 | 0.583 | 1.317 | 0.841 | 0.191 | 0.782 |
| life | 1.575 | 1.208 | 1.981 | 1.547 | 0.070 | 0.625 |
| normal | 1.790 | 1.454 | 2.281 | 1.825 | 0.114 | 0.604 |
| mannish | 0.951 | 0.590 | 1.207 | 0.853 | 0.111 | 0.713 |

| **average** | **1.566** | **1.132** | **2.053** | **1.544** | **0.223** | **0.713** |

Baseline paper (color-only, different pipeline/model): Pearson r=0.13, RMSE=0.24 (on a 0-1 scale; our RMSE/MAE above are on the original 0-10 scale, not directly comparable in magnitude).

## Overfit check: train-set r vs. test-set r (multi-modal model)

Large gaps mean the model is memorizing training data rather than generalizing.

| target | train r | test r | gap | best iteration |
|---|---|---|---|---|
| classic | 0.920 | 0.736 | 0.184 | 117 |
| simple | 0.911 | 0.664 | 0.248 | 111 |
| elegant | 0.922 | 0.688 | 0.234 | 141 |
| demure | 0.940 | 0.749 | 0.191 | 145 |
| calm | 0.950 | 0.742 | 0.208 | 194 |
| dark | 0.959 | 0.899 | 0.060 | 106 |
| hard | 0.877 | 0.637 | 0.240 | 88 |
| premium | 0.922 | 0.782 | 0.141 | 110 |
| life | 0.905 | 0.625 | 0.279 | 110 |
| normal | 0.923 | 0.604 | 0.319 | 140 |
| mannish | 0.951 | 0.713 | 0.238 | 244 |

**Average gap: 0.213** (was 0.303 before regularization + early stopping).

Models saved to `models/`. Predictions saved to `predictions_test.csv` and `predictions_calibration.csv` (the latter reserved for next week's Conformal Prediction step).