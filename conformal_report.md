# Conformal Prediction Report (normalized/locally-weighted, 95% target coverage)

- Misclassification tolerance: point prediction off by more than 2.0 points (0-10 scale) counts as misclassified.
- sigma(x) floor: 0.15 (minimum predicted difficulty, prevents degenerate near-zero widths)

## LightGBM

### Coverage validation (should be close to 95%)

| target | feature set | coverage | avg interval width | q | per-item width std |
|---|---|---|---|---|---|
| classic | color | 91.5% | 8.96 | 2.08 | 1.358 |
| simple | color | 97.0% | 8.36 | 3.21 | 1.474 |
| elegant | color | 94.9% | 6.20 | 4.83 | 3.012 |
| demure | color | 92.7% | 8.51 | 2.64 | 1.692 |
| calm | color | 95.7% | 8.82 | 3.08 | 1.576 |
| dark | color | 94.4% | 6.06 | 3.89 | 3.747 |
| hard | color | 94.0% | 5.17 | 5.40 | 2.122 |
| premium | color | 93.6% | 4.82 | 4.10 | 1.964 |
| life | color | 98.7% | 8.72 | 3.48 | 1.331 |
| normal | color | 97.4% | 8.67 | 2.97 | 1.208 |
| mannish | color | 98.3% | 5.11 | 4.16 | 1.666 |
| classic | mm | 97.9% | 7.98 | 2.48 | 1.768 |
| simple | mm | 98.7% | 7.32 | 3.18 | 2.324 |
| elegant | mm | 98.3% | 4.54 | 4.14 | 2.171 |
| demure | mm | 95.3% | 6.90 | 3.14 | 2.258 |
| calm | mm | 97.0% | 7.59 | 4.05 | 2.167 |
| dark | mm | 97.4% | 6.49 | 3.72 | 2.647 |
| hard | mm | 95.3% | 4.16 | 4.90 | 1.369 |
| premium | mm | 99.6% | 3.75 | 3.81 | 2.301 |
| life | mm | 96.2% | 6.44 | 3.02 | 1.878 |
| normal | mm | 99.1% | 7.76 | 3.52 | 2.005 |
| mannish | mm | 99.6% | 4.97 | 6.69 | 2.123 |

**Overall avg coverage: 96.5%** (target: 95%). **Overall avg interval width: 6.70**

### Risk-coverage curve (color-only)

| filtered (most uncertain) | items kept | misclassification rate |
|---|---|---|
| 0% | 234 | 92.7% |
| 10% | 211 | 93.8% |
| 20% | 188 | 93.6% |
| 30% | 164 | 92.7% |
| 40% | 141 | 93.6% |
| 50% | 117 | 93.2% |
| 60% | 94 | 91.5% |
| 70% | 71 | 90.1% |
| 80% | 47 | 89.4% |
| 90% | 24 | 87.5% |

### Risk-coverage curve (multi-modal)

| filtered (most uncertain) | items kept | misclassification rate |
|---|---|---|
| 0% | 234 | 71.4% |
| 10% | 211 | 69.2% |
| 20% | 188 | 65.4% |
| 30% | 164 | 61.6% |
| 40% | 141 | 56.7% |
| 50% | 117 | 49.6% |
| 60% | 94 | 45.7% |
| 70% | 71 | 42.3% |
| 80% | 47 | 36.2% |
| 90% | 24 | 33.3% |

## TabPFN

### Coverage validation (should be close to 95%)

| target | feature set | coverage | avg interval width | q | per-item width std |
|---|---|---|---|---|---|
| classic | color | 93.6% | 9.06 | 2.19 | 1.289 |
| simple | color | 97.0% | 8.72 | 4.59 | 1.714 |
| elegant | color | 97.9% | 6.95 | 6.99 | 3.073 |
| demure | color | 94.0% | 8.64 | 3.09 | 1.874 |
| calm | color | 96.2% | 8.66 | 2.90 | 1.641 |
| dark | color | 97.9% | 6.22 | 6.48 | 3.801 |
| hard | color | 92.7% | 4.56 | 4.79 | 1.706 |
| premium | color | 95.7% | 5.15 | 4.87 | 2.316 |
| life | color | 97.9% | 8.50 | 3.44 | 1.428 |
| normal | color | 97.9% | 8.96 | 3.65 | 1.239 |
| mannish | color | 98.7% | 5.67 | 5.14 | 2.136 |
| classic | mm | 98.7% | 8.20 | 3.31 | 1.620 |
| simple | mm | 98.3% | 7.56 | 4.92 | 2.637 |
| elegant | mm | 97.4% | 3.91 | 4.07 | 2.240 |
| demure | mm | 97.4% | 6.95 | 3.79 | 2.332 |
| calm | mm | 92.7% | 6.05 | 3.11 | 2.346 |
| dark | mm | 94.0% | 6.01 | 6.17 | 3.275 |
| hard | mm | 93.2% | 2.98 | 3.05 | 1.311 |
| premium | mm | 96.2% | 3.55 | 4.31 | 2.326 |
| life | mm | 94.9% | 6.16 | 3.26 | 2.021 |
| normal | mm | 98.7% | 8.04 | 4.43 | 1.920 |
| mannish | mm | 99.1% | 4.50 | 7.68 | 2.522 |

**Overall avg coverage: 96.4%** (target: 95%). **Overall avg interval width: 6.59**

### Risk-coverage curve (color-only)

| filtered (most uncertain) | items kept | misclassification rate |
|---|---|---|
| 0% | 234 | 86.8% |
| 10% | 211 | 86.3% |
| 20% | 188 | 85.6% |
| 30% | 164 | 84.8% |
| 40% | 141 | 84.4% |
| 50% | 117 | 82.9% |
| 60% | 94 | 80.9% |
| 70% | 71 | 81.7% |
| 80% | 47 | 78.7% |
| 90% | 24 | 79.2% |

### Risk-coverage curve (multi-modal)

| filtered (most uncertain) | items kept | misclassification rate |
|---|---|---|
| 0% | 234 | 59.8% |
| 10% | 211 | 57.3% |
| 20% | 188 | 53.7% |
| 30% | 164 | 48.8% |
| 40% | 141 | 43.3% |
| 50% | 117 | 35.9% |
| 60% | 94 | 36.2% |
| 70% | 71 | 35.2% |
| 80% | 47 | 36.2% |
| 90% | 24 | 33.3% |
