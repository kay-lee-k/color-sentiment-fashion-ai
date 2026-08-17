# Paper Blueprint — Everything Built, Organized for Writing

This is organized by *paper structure*, not by the order things happened — use this as the reference while drafting. Every number here traces back to a specific file in the repo (named throughout) so you can verify anything before it goes in the manuscript.

---

## 1. The problem, restated precisely

The baseline paper ("Color-Sentiment Alignment for Data-Driven Product Decisions") predicts fashion sentiment from color alone: DBSCAN-clustered dominant colors → FFNN → 22 sentiment keyword scores. Result: **Pearson r=0.13, RMSE=0.24, MAE=0.17** (0–1 normalized scale). Its own Discussion section states the limitation directly:

> "constructed sentiments depend on factors beyond color — such as garment style, silhouette, or context — and are not fully captured by the current feature set."

Everything built this sprint is, in effect, a direct empirical test and resolution of that one sentence — first by adding the missing signal (Fashion-CLIP), then by proving *quantitatively, per sentiment dimension* that this is exactly the gap that mattered (SHAP), then by making the resulting model trustworthy enough to act on (Conformal Prediction), then by making it interactive/actionable (counterfactual simulator).

---

## 2. Data

- **1,169 images**, women's fashion, 11 garment categories: `W_BOTTOM_PANTS` (94), `W_BOTTOM_SKIRT` (134), `W_DRESS_DRESS` (80), `W_OUTER_CARDIGAN` (120), `W_OUTER_COAT` (120), `W_OUTER_JACKET` (120), `W_TOP_BLOUSE` (112), `W_TOP_KNIT` (118), `W_TOP_SHIRT` (109), `W_TOP_T-SHIRT` (104), `W_TOP_VEST` (58).
- **Labels** (`keyword.csv`): 22 columns = **11 bipolar semantic-differential pairs**, each summing to 10 (e.g. `fancy`+`simple`=10, `sexy`+`elegant`=10, `demure`↔`calm` is a separate, different pair, not a duplicate). MD-assigned scores, 0–10 scale. This means the real prediction task is **11 independent targets**, not 22 — worth stating explicitly in Methodology so a reviewer doesn't wonder why only 11 are modeled.
- **One data-quality fix**: `W_OUTER_CARDIGAN (19)` had `simple=101` (should be 10, given the bipolar-sum pattern and `fancy=0`). Corrected; original backed up as `keyword_backup_before_typo_fix.csv`.
- **Important, non-obvious characteristic discovered during pipeline-building**: these are **on-model lifestyle photographs** (a person in a styled scene — sometimes with furniture, props, coordinated outfits), not flat/isolated product shots. This single fact drove most of the color-pipeline engineering decisions below and is worth a sentence in Methodology so the segmentation choice doesn't look arbitrary.

---

## 3. Feature Extraction

### 3.1 Color features (20d) — rebuilt from scratch in Python

The original baseline built this in TensorFlow.js with no artifacts left in this project (no `color_dbscan.csv`, no palette file), so it was reconstructed, with two deliberate departures from the original:

**Scope change**: the original paper's contribution included *comparing* five clustering algorithms (K-Means, K-Medoids, SOM, GNG, DBSCAN). Since this paper's contribution is the DSS/uncertainty/XAI framework, not a clustering-method comparison, we use **K-Means (k=5)** directly — a scope simplification worth stating explicitly in Methodology so it doesn't read as an oversight.

**New 25-color palette** (not the original 33): built from a Zara-style 20-color e-commerce filter list, extended with 8 additions to cover real gaps (navy, purple, ivory, olive, mustard, coral, sky_blue, charcoal). Dropped `animal print`, `printed`, `metallic` from the candidate list since these are pattern/finish descriptors, not RGB-mappable colors. Validated: no near-duplicate colors (closest pair, white/ivory, distance 15.0 — acceptable, a real fashion distinction).

**Segmentation — the part that needed real iteration** (worth a full paragraph in Methodology, since it's a genuine methodological contribution, not incidental engineering):

| Attempt | Method | Result |
|---|---|---|
| 1 | K-Means on raw image pixels | Failed — background dominated "dominant color" in ~45% of images (these are lifestyle photos, not isolated product shots) |
| 2 | Generic foreground segmentation (`rembg`/u2net) | Failed — segmented the entire person (skin, hair, shoes, bag), not just the garment |
| 3 | `rembg`'s cloth-segmentation model (`u2net_cloth_seg`) | Failed outright — returned an empty mask for the garment class on a labeled test case |
| 4 (final) | **`mattmdjaga/segformer_b2_clothes`** — a human clothes-parsing model (ATR-trained, 18 semantic classes: Hair/Face/Arms/Legs/Shoes/Bag/Upper-clothes/Skirt/Pants/Dress/etc.) | **Works** — category-from-filename maps to target parsing class(es) (e.g. `W_BOTTOM_PANTS`→{Skirt,Pants,Dress}), isolating just the labeled garment |

One category-mapping refinement mid-build: initial mapping caused 36 images (mostly skirts, 17% of that category) to get an empty target mask, because **coordinated outfits get parsed as one continuous "Dress" silhouette** rather than separate top+bottom pieces. Fixed by adding `Dress` as a fallback class to every category's mapping — dropped flagged/fallback images from 36 to 1 (99.9% clean).

**Final feature**: 5 dominant colors (K-Means, k=5, on foreground-only pixels) × `[R/255, G/255, B/255, nearest-palette-index/24]` = 20 values. Run stats: 1,169/1,169 processed, 0 failures, 1 fallback. QC artifacts: `mask_previews/<category>/<fileName>.png` for all 1,169 images (manually reviewed, confirmed clean).

**Known limitation worth stating**: this parser has only one generic `Upper-clothes` class (no separate outerwear class) — a cardigan worn over a blouse gets merged into one mask (confirmed visually on `W_OUTER_COAT (39)`, which included a coat plus a shirt collar/cuffs and a scarf underneath). Bounded, acceptable trade-off, not a blocker.

### 3.2 Visual features (512d) — Fashion-CLIP

- `patrickjohncyh/fashion-clip`, full extraction: 1,169 images in 14.5s (`fashion_clip_report.md`).
- **Validation 1** (category structure): same-category cosine similarity 0.6975 vs. cross-category 0.6239, full dataset, 682,696 pairs.
- **Validation 2, the more important one** (sentiment relevance — this is real evidence for the paper's core hypothesis, computed *before* any model training): correlated embedding-space similarity against sentiment-label similarity across all 682,696 test pairs. **Pearson r=0.28, p≈0.** Category clustering alone only proves embeddings have *some* structure; this proves that structure relates to sentiment specifically.

### 3.3 Combined dataset

`combined_features.csv`: 1,169 rows × 555 columns (22 sentiment labels + 20 color features + 512 CLIP features), verified clean (0 nulls, 0 duplicate filenames).

---

## 4. Sentiment Prediction Models

### 4.1 Target and split design

- **11 independent targets** (one per bipolar pair), not 22 — avoids the model learning two separate, potentially inconsistent predictions for the same underlying scale.
- **Three-way split, 60/20/20** (train=701 / calibration=234 / test=234), stratified by category. Decided *before* modeling, not retrofitted — Conformal Prediction needs a calibration set held out from training, and redoing the split later would have meant redoing everything downstream.

### 4.2 Model choice: LightGBM (primary) + TabPFN (secondary), not one shared model

**Why not a single shared multi-task neural net** (closer to the baseline paper's FFNN architecture): checked the actual correlation structure between the 11 targets rather than assuming — median |r|=0.24, mean 0.30, only 12.7% of pairs exceed |r|=0.5 (one outlier: `demure`↔`calm` at r=0.96, worth a footnote as near-redundant labels). With most targets sharing little signal, a shared-representation model risks **negative transfer** for the majority of targets to benefit only a couple of correlated pairs. Independent per-target models avoid this by construction, at no data-availability cost (all 11 targets are labeled on the same images, so there's no "share to pool sparse data" argument either).

**Why LightGBM specifically**: small-data regime (~700 training rows vs. 532 input dims) favors gradient-boosted trees over deep learning (well-replicated empirical finding for tabular data at this scale); no feature-scaling needed (mixed 0–1 color features and ~N(0, 0.48) CLIP embeddings); and critically, gets **exact, fast SHAP** via `TreeExplainer` — relevant since XAI is a named architecture deliverable, not an afterthought.

**Overfitting caught and fixed** (worth mentioning in Methodology as a validation step, shows rigor): initial unregularized models showed train r≈0.99 vs. test r≈0.69 (0.303 average gap) — near-memorization. Fixed with regularization (`reg_alpha=1.0, reg_lambda=1.0, num_leaves=7, min_child_samples=20, feature_fraction=0.6, bagging_fraction=0.8`) plus early stopping on an internal validation split (carved from training data, never touching calibration/test). Result: gap dropped to 0.213 *and* test performance improved (not a pure trade-off) — avg r 0.691→0.713, MAE 1.147→1.132.

**TabPFN as a benchmarked, deliberately-kept alternative** (not just a discarded experiment — this is a legitimate "we know the current landscape" comparison point for the paper): a tabular foundation model (pretrained transformer, in-context learning, no gradient training), specifically strong in the <1,000-sample regime this dataset sits in. Beat LightGBM on **every single metric, every single target**. Kept as a documented, swappable alternative backend rather than switched to as primary, for a concrete, statable reason: production single-item latency (~72s vs. LightGBM's near-instant) and — after correcting an initial over-broad SHAP test — a real but more moderate XAI cost trade-off (see §6).

### 4.3 Ablation results (the paper's central accuracy claim)

| Model | Color-only avg r | Multi-modal avg r | Multi-modal avg MAE | Multi-modal avg RMSE |
|---|---|---|---|---|
| LightGBM | 0.223 | **0.713** | 1.132 | 1.544 |
| TabPFN | 0.289 | **0.757** | 0.976 | 1.449 |
| *Baseline paper (different pipeline)* | *0.13* | *— (color-only only)* | *—* | *—* |

Both models' color-only arm already exceeds the baseline paper's r=0.13 — plausibly because the clothes-parsing segmentation gives much cleaner color signal than the original pipeline. The multi-modal jump (0.22→0.71, 0.29→0.76) is the paper's headline result.

**Per-target pattern, the mechanistic story** (ties directly to §6's SHAP results — worth presenting these together): `dark` barely improves with multi-modal (LightGBM: 0.884→0.888) because it's a near-pure color judgment; style/silhouette-driven targets improve dramatically — `classic` 0.064→0.686, `demure` 0.236→0.726, `calm` 0.203→0.721, `mannish` 0.108→0.711. This is the quantitative confirmation of the baseline paper's own stated limitation.

Full per-target table: `training_report.md` (LightGBM), `tabpfn_report.md` (TabPFN).

---

## 5. Uncertainty Layer — Conformal Prediction

### 5.1 Method, and a real methodological pivot worth narrating honestly

**First attempt — Conformalized Quantile Regression (CQR)**: train models to directly predict the 2.5th/97.5th percentile of the sentiment score, then calibrate. This is the textbook approach (cited already: Angelopoulos & Bates 2021) and was the natural first choice. **It broke**, and the reason is itself an interesting, citable finding: roughly half of `classic`'s labels sit at 8, 9, or 10 (the labels pile up at the ceiling), so the 97.5th-percentile model could trivially minimize pinball loss by predicting a flat `10.0` for *every* item — confirmed empirically (output std=0.00 across the whole test set). Extreme-quantile regression breaks specifically when labels cluster at a hard boundary — worth a methodological note in the paper, since it's a genuine, non-obvious pitfall for anyone applying CQR to bounded, ceiling-heavy survey/rating data (which most MD sentiment scores will be).

**Final method — normalized (locally-weighted) conformal prediction**: instead of predicting the bounded score's quantiles directly, train a small auxiliary model, σ(x), to predict *expected error magnitude* (`|true−pred|`) — an unbounded, right-skewed quantity with no ceiling to collapse toward. Nonconformity score = `|true−pred| / σ(x)`; q = 95th percentile of these normalized scores on a calibration split; final interval = `point_pred ± q·σ(x)`, clipped to [0,10] for reporting. σ(x) is fit on one half of the calibration set and q computed on the other half, keeping σ(x) a fixed function by the time it's used for calibration — this is what keeps the coverage guarantee rigorous regardless of how good σ(x) turns out to be (the actual mathematical property conformal prediction is named for).

### 5.2 Coverage validation

| Backend | Avg coverage (target: 95%) | Avg interval width |
|---|---|---|
| LightGBM | 96.5% | 6.70 |
| TabPFN | 96.4% | 6.59 |

Slightly conservative (over-covers a bit) — the safe direction for a decision-support tool, not a defect. Full per-target table: `conformal_report.md`.

### 5.3 Risk-coverage trade-off — the headline uncertainty result

"Misclassification" operationalized as: point prediction off the true value by more than **2.0 points** (0–10 scale) — a practical tolerance substituted for the original plan's classification-style framing, since this is continuous regression. Note this is an **OR across all 11 targets** (any single target missing counts the item as misclassified) — a compounding, strict definition, worth stating plainly since it's why even the best baseline rate looks like 60-70% rather than a smaller number.

| | 0% filtered | 90% filtered (keep most-confident 10%) |
|---|---|---|
| Multi-modal, LightGBM | 71.4% | **33.3%** |
| Multi-modal, TabPFN | 59.8% | **33.3%** |
| Color-only, LightGBM | 92.7% | 87.5% |
| Color-only, TabPFN | 86.8% | 79.2% |

**The synergy finding** (a genuinely nice result, worth its own paragraph): color-only's uncertainty signal barely helps (92.7%→87.5%) because the model is uniformly weak — "confidence" doesn't track real accuracy when the underlying model has little signal to be confident *about*. The uncertainty layer only becomes a genuinely useful MD-triage tool once paired with a model good enough for its confidence to mean something. This directly supports the "Human-AI Complementarity" managerial contribution: automate the confident majority, route the uncertain minority to human review — and shows that claim is conditional on model quality, not automatic.

### 5.4 Diagnostic follow-up (didn't stop at the headline number)

- Pulled the actual "most confident 10%" bucket (24 items, LightGBM multi-modal): skewed heavily toward tops/knits/cardigans (18/24, 75%), almost no bottoms/dresses — plausibly reflects training-set category volume, worth a line in Limitations.
- Per-target contribution to the OR-based misclassification is concentrated in a specific cluster: `classic` (32.1%), `normal` (27.8%), `demure` (26.1%), `calm` (25.6%), `simple` (21.4%) drive most misses; `elegant`, `hard`, `mannish`, `premium` rarely do (3–7%).
- **Tested whether this is a fixable model problem**: checked error correlation between LightGBM and TabPFN on this cluster — **r=0.90–0.92**. Two architecturally different models (gradient-boosted trees vs. a pretrained transformer) failing on the *same specific items* points away from "insufficient model capacity" and toward genuine ambiguity in the underlying data. Confirmed by testing an ensemble (average of both models' predictions): it never beats the better individual model (e.g. `classic`: LightGBM MAE 1.622, TabPFN 1.373, ensemble 1.469 — worse than TabPFN alone), which is what you'd expect if both models are picking up the *same* signal rather than independent, cancelable noise.
- This hard cluster is also the most inter-correlated set of labels from the original label-structure analysis (`demure`↔`calm` r=0.96) — suggesting the annotation scheme itself may not cleanly separate these five concepts. **Decision (explicit, with user): document this as a finding, not something to engineer around.** It's a clean, evidenced illustration of the paper's own thesis — some items are ambiguous even to a well-built AI, and that's exactly the case that should route to human MD judgment rather than get auto-scored.

### 5.5 Figures available
- Static (paper-ready, 300dpi): `figures/fig_risk_coverage.png`, `figures/fig_coverage_validation.png`, `figures/fig_error_correlation.png` (via `generate_figures.py`)
- Interactive (for your own exploration while writing): "Conformal Prediction Results" artifact

---

## 6. XAI — Grouped SHAP

### 6.1 Method

Explaining 512 individual CLIP dimensions isn't meaningful ("clip_347 contributed +0.03" means nothing to an MD). Grouped the 532 raw features into **6 human-interpretable units**: `dominant_color_1` through `dominant_color_5` (each color's R/G/B/palette-index bundled into one contribution) + `visual_style` (all 512 CLIP dims summed). SHAP values are additive by construction, so summing a subset is *exact*, not an approximation — confirmed via additivity check (base_value + sum(grouped SHAP) = model prediction), max reconstruction error ~1e-14 to 1e-15 (floating-point noise only) across all 11 targets.

Computed via `TreeExplainer` (exact, no sampling) across the **full 234-item test set**, all 11 targets — feasible specifically because LightGBM's tree structure allows exact SHAP; this would not have been computationally practical at this exhaustiveness with TabPFN (see §6.3).

### 6.2 Central finding

`visual_style` dominates **10 of 11 targets** — often by 10–100x over any individual color group, with several color groups sitting at *exactly* `0.000` mean|SHAP| (confirmed this means literally zero for every one of the 234 items, not just small on average — a structural property of tree SHAP: a feature the ensemble never splits on contributes exactly zero to every prediction, by construction). The **one exception is `dark`**, where `dominant_color_1` (2.323) clearly dominates `visual_style` (0.655) — sensible, since darkness is intrinsically a color property.

This is the **mechanism-level version** of the ablation study's accuracy result (§4.3): it's not just that adding Fashion-CLIP improves aggregate numbers, it's that the model demonstrably *relies* on it for essentially everything except the one dimension that's definitionally about color — and the model correctly learned this distinction on its own (it wasn't told which targets need which features). Full table: `shap_summary.md`.

### 6.3 The TabPFN SHAP feasibility investigation (worth a methodology footnote)

Initial test (explaining all 532 raw dimensions via `KernelExplainer`) took 29.3s for *one* sample at an already-too-low `nsamples=100` — implying tens of hours for any reasonable panel, seemingly disqualifying TabPFN for the XAI role entirely. Revisited with the grouped-feature approach (6 units instead of 532): dropped to **~15s per explanation at nsamples=200** (higher quality, fewer coalitions to test) — a curated panel of 15-30 examples becomes 40 minutes to 1.5 hours, not tens of hours. This is *why* LightGBM was still chosen as the SHAP-XAI backend (exact and near-instant vs. TabPFN's approximate and slow-but-feasible) — not because TabPFN's XAI was impossible, but because it remained meaningfully more expensive and approximate for no accuracy benefit in the explanation itself.

### 6.4 Interactive artifact

"SHAP Explanations": global importance heatmap (6 groups × 11 targets) + per-item waterfall (pick any garment + target, see exactly how each group pushed the prediction from the model's baseline expectation to its final value, alongside the garment's photo and extracted colors).

---

## 7. Counterfactual Simulator

Directly answers the research plan's stated question: *"색상/디자인 변경 시 감성 프로필이 어떻게 변하는가?"* ("how does the sentiment profile change when color/design changes?") — with a working interface, not just a description.

**Method**: precomputed the full swap grid — 234 test items × 5 color slots × 25 palette colors × 11 targets = **29,250 scenarios**, run through the trained LightGBM models via batched inference in **0.3 seconds** (one batched `predict()` call per target across all 29,250 rows, rather than one call per scenario). No live model inference needed in the interactive page — every possible swap was precomputed and embedded.

**Interactive artifact** ("Color Swap Simulator"): pick a garment, click one of its 5 dominant colors, click a replacement from the 25-color palette, see the predicted sentiment profile shift instantly across all 11 targets, with direction (up/down) color-coded.

This is a natural demo centerpiece for the paper's DSS framing (§8) — it's the part a merchandiser would actually touch.

---

## 8. Contributions (mapping back to the original research plan)

**Engineering contribution**:
- Multi-modal representation combining color (interpretable, literal) and Fashion-CLIP visual-style embedding (learned, holistic) — validated at three levels: aggregate ablation accuracy (§4.3), pairwise similarity-correlation before any training (§3.2), and per-prediction SHAP attribution (§6.2). Three independent lines of evidence for the same claim is a stronger paper than any one alone.
- Uncertainty calibration layer (normalized conformal prediction) that is honest about a real methodological pitfall (CQR's ceiling-boundary failure, §5.1) rather than hiding it — and that demonstrably only adds value when paired with a sufficiently accurate model (§5.3's synergy finding), which is itself a non-obvious, useful result for anyone building similar systems.

**Managerial/MIS contribution**:
- Human-AI Complementarity, now with a real number attached: filtering the most-uncertain ~20-30% of predictions cuts misclassification roughly in half among the rest (multi-modal). This isn't hypothetical — it's measured.
- The hard-target-cluster finding (§5.4) is a concrete illustration of *why* human review still matters even with a good model: some ambiguity is in the construct/labels themselves, not fixable by more modeling — exactly the case a DSS should route to a human rather than silently mis-score.
- Data-Driven Merchandising: the counterfactual simulator (§7) operationalizes "data-informed color strategy" as an actual tool, not just a claim.

---

## 9. Limitations to state explicitly (don't let a reviewer find these first)

1. Layered garments (e.g. cardigan over blouse) merge into one segmentation mask — bounded, but real (§3.1).
2. Color distribution is heavily neutral (~96% of images have black/grey/charcoal/khaki/beige/silvers/brown/tan/ivory as #1 dominant color) — spot-checked against real photos, looks like a genuine catalog characteristic (minimalist aesthetic, large outerwear/knitwear categories) rather than a pipeline artifact, but wasn't exhaustively verified across all 1,169.
3. Misclassification tolerance is an OR-compounding definition across 11 targets — inflates the apparent baseline rate; state the definition plainly wherever the numbers appear.
4. `demure`/`calm` labels are near-redundant (r=0.96) — worth flagging as a possible annotation-scheme refinement for future data collection.
5. TabPFN's ~72s single-item latency would need a distilled/fast model for real production deployment if positioned as real-time — not built here, noted as future work.
6. Confident-bucket category skew (mostly tops/knits/cardigans) may reflect training-set category imbalance rather than genuine per-category difficulty.
7. Gender scope: women's fashion only, inherited from the baseline dataset — same limitation the baseline paper already noted about itself.
8. One data typo found and corrected (§2) — mention only if precision/reproducibility is questioned; not necessary to foreground.

---

## 10. Key references already tied to specific claims

- **Fashion-CLIP**: Chia et al. (2022) — §3.2 embedding extraction.
- **Conformal Prediction Sets Improve Human Decision Making**: Cresswell et al. (2024, NeurIPS) — §5, motivates the whole uncertainty layer's DSS framing.
- **A Gentle Introduction to Conformal Prediction**: Angelopoulos & Bates (2021) — §5.1, both CQR (what didn't work) and the general split-conformal framework (what did).
- **SHAP**: Lundberg & Lee (2017, NeurIPS) — §6.

---

## Where everything lives (for pulling exact numbers/figures while writing)

| Artifact | File(s) |
|---|---|
| Color pipeline | `extract_color_features.py`, `color_features_report.md`, `mask_previews/` |
| Fashion-CLIP | `extract_fashion_clip_embeddings.py`, `fashion_clip_report.md` |
| Combined dataset | `combined_features.csv` |
| LightGBM training | `train_sentiment_predictor.py`, `training_report.md`, `models/` |
| TabPFN training | `train_tabpfn_predictor.py`, `tabpfn_report.md` |
| Conformal prediction | `conformal_prediction.py`, `conformal_report.md`, `intervals_test_*.csv` |
| Paper figures (static) | `generate_figures.py` → `figures/fig_*.png` |
| SHAP | `shap_analysis.py`, `shap_summary.md`, `shap_values.csv` |
| Daily process logs (chronological, if you want the "how we got here" narrative) | `progress_2026-08-06.md`, `progress_2026-08-07.md`, `progress_2026-08-08.md` |
| Interactive artifacts (your own reference while writing, not paper deliverables) | Prediction Review, Prediction Review — Full Comparison, Conformal Prediction Results, SHAP Explanations, Color Swap Simulator |
