# Color-Sentiment Alignment for Fashion Merchandising

An interpretable AI framework that predicts how a fashion product's *visual sentiment* (e.g. "elegant," "classic," "premium," "mannish") relates to its color and overall visual style — with calibrated uncertainty estimates and explainability built in, aimed at supporting data-driven merchandising decisions.

This is an active research project by Yun Kim, extending an earlier written report (`Color-Sentiment Alignment for Data-Driven Product Decisions...pdf`) into a fuller manuscript in preparation, *"An Uncertainty-Aware Visual Decision Support System for Fashion Merchandising: Integrating Multi-Modal Embeddings with Explainable AI"* (`paper/main.tex`, in progress).

## Pipeline

1. **Feature extraction**
   - `extract_color_features.py` — dominant-color extraction (KMeans on segmented product regions via SegFormer) → `color_features.csv`
   - `extract_fashion_clip_embeddings.py` — Fashion-CLIP visual-style embeddings → `fashion_clip_embeddings.csv`
2. **Modeling** — predicts 11 bipolar sentiment scales (classic, simple, elegant, demure, calm, dark, hard, premium, life, normal, mannish) per product, comparing a color-only baseline against a multi-modal (color + CLIP) feature set:
   - `train_sentiment_predictor.py` — LightGBM regressors
   - `train_tabpfn_predictor.py` — TabPFN regressors (comparison backend)
3. **Uncertainty** — `conformal_prediction.py`: locally-weighted split conformal prediction, targeting 95% coverage, used to build a risk-coverage triage curve (filter out the most uncertain predictions before acting on them).
4. **Explainability** — `shap_analysis.py`: grouped, exact TreeExplainer SHAP values per sentiment target, to see whether color or visual style drives each prediction.
5. **Figures** — `generate_figures.py` renders the plots used in the paper into `figures/`.

## Key results

- **Multi-modal features substantially beat color-only.** Average test correlation (r) across all 11 sentiment targets: color-only ≈ 0.22–0.29 vs. multi-modal ≈ 0.71–0.76 (TabPFN: MAE 1.50 → 0.98, r 0.289 → 0.757). See `training_report.md` / `tabpfn_report.md`.
- **Conformal intervals hit their target coverage**: 96.5% (LightGBM) / 96.4% (TabPFN) average empirical coverage against a 95% target, across both feature sets. See `conformal_report.md`.
- **Risk-based triage works**: on the multi-modal model, dropping the most-uncertain 50% of predictions cuts the misclassification rate roughly in half (e.g. LightGBM: 71.4% → 49.6%... continuing to ~33% at 90% filtered). See `conformal_report.md`.
- **SHAP** shows `visual_style` (the CLIP embedding) dominates feature importance for most sentiment targets, except "dark," which is driven by the dominant color channels. See `shap_summary.md`.

## Repo layout

```
extract_color_features.py         # color feature pipeline
extract_fashion_clip_embeddings.py# Fashion-CLIP embedding pipeline
train_sentiment_predictor.py      # LightGBM training
train_tabpfn_predictor.py         # TabPFN training
conformal_prediction.py           # uncertainty quantification
shap_analysis.py                  # explainability
generate_figures.py               # paper figures
models/                           # trained model artifacts (.joblib, per target)
figures/                          # generated plots
paper/                            # LaTeX source of the extended paper (in progress)
writing/                          # paper section drafts
*_report.md, progress_*.md        # dated experiment logs and result writeups
```

Note: `images/` (source product photos) and `mask_previews/` (segmentation debug output) are excluded from git via `.gitignore` — they're large (1.1GB / 294MB) and regenerable/re-downloadable rather than code. `models/`, feature CSVs, and prediction/report artifacts are kept since they're small and let results be inspected without re-running the pipeline.

## Requirements

```
torch
transformers
lightgbm
tabpfn
shap
scikit-learn
scipy
pandas
numpy
matplotlib
Pillow
joblib
```
