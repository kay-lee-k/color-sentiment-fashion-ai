"""
Trains the sentiment predictor: 11 independent LightGBM regressors (one per
bipolar sentiment scale) for two feature sets, to produce the ablation
comparison the paper needs:
  - color-only  (20d)         -- reproduces the baseline paper's arm
  - multi-modal (20d + 512d)  -- color + Fashion-CLIP, the paper's contribution

Only 11 of the 22 sentiment columns are used as targets: each bipolar pair
(e.g. fancy/simple) sums to 10, so the second half is fully determined by
the first (10 - prediction). Training on all 22 would let the model learn
two independent, potentially inconsistent predictions for the same scale.

Split is three-way (60/20/20, stratified by category): train / calibration
/ test. The calibration set isn't used for anything yet -- it's held out
now so next week's Conformal Prediction step doesn't require re-splitting.

Run: python3 train_sentiment_predictor.py
Outputs:
  models/color_only_<target>.joblib, models/multimodal_<target>.joblib
  predictions_test.csv        - true values + both models' predictions, test set
  predictions_calibration.csv - true values + both models' predictions, calibration set
                                 (saved now so Conformal Prediction can reuse it directly)
  training_report.md          - ablation table (MAE/RMSE/Pearson r), per target and averaged
"""
import re
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
COMBINED_CSV = BASE_DIR / "combined_features.csv"
MODELS_DIR = BASE_DIR / "models"
PRED_TEST_CSV = BASE_DIR / "predictions_test.csv"
PRED_CAL_CSV = BASE_DIR / "predictions_calibration.csv"
REPORT_PATH = BASE_DIR / "training_report.md"

TARGET_COLS = [
    "classic", "simple", "elegant", "demure", "calm", "dark",
    "hard", "premium", "life", "normal", "mannish",
]
COLOR_COLS = [f"c{i}_{ch}" for i in range(1, 6) for ch in ("r", "g", "b", "palette_idx")]
CLIP_COLS = [f"clip_{i}" for i in range(512)]

TRAIN_FRAC = 0.6
CAL_FRAC = 0.2
TEST_FRAC = 0.2
SEED = 42


def category_of(file_name):
    return re.sub(r" \(\d+\)$", "", file_name)


def three_way_split(df):
    category = df["fileName"].map(category_of)
    trainval_df, test_df = train_test_split(
        df, test_size=TEST_FRAC, stratify=category, random_state=SEED
    )
    trainval_category = trainval_df["fileName"].map(category_of)
    train_df, cal_df = train_test_split(
        trainval_df, test_size=CAL_FRAC / (TRAIN_FRAC + CAL_FRAC),
        stratify=trainval_category, random_state=SEED,
    )
    return train_df, cal_df, test_df


def train_and_eval(train_df, cal_df, test_df, feature_cols, model_prefix):
    cal_preds = {"fileName": cal_df["fileName"].values}
    test_preds = {"fileName": test_df["fileName"].values}
    metrics = []

    # carve an internal validation split out of train, used only for early
    # stopping -- never touches calibration/test, so it can't leak into the
    # reported metrics or next week's conformal prediction step.
    fit_df, es_df = train_test_split(train_df, test_size=0.15, random_state=SEED)

    X_fit = fit_df[feature_cols]
    X_es = es_df[feature_cols]
    X_train = train_df[feature_cols]
    X_cal = cal_df[feature_cols]
    X_test = test_df[feature_cols]

    for target in TARGET_COLS:
        y_test = test_df[target].to_numpy()

        model = LGBMRegressor(
            n_estimators=1000, learning_rate=0.05, max_depth=4,
            num_leaves=7, min_child_samples=20,
            reg_alpha=1.0, reg_lambda=1.0,
            feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
            random_state=SEED, verbosity=-1,
        )
        model.fit(
            X_fit, fit_df[target],
            eval_set=[(X_es, es_df[target])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        joblib.dump(model, MODELS_DIR / f"{model_prefix}_{target}.joblib")

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        pred_cal = model.predict(X_cal)
        cal_preds[f"{target}_pred"] = pred_cal
        cal_preds[f"{target}_true"] = cal_df[target].to_numpy()
        test_preds[f"{target}_pred"] = pred_test
        test_preds[f"{target}_true"] = y_test

        mae = mean_absolute_error(y_test, pred_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred_test))
        r, p = pearsonr(y_test, pred_test)
        train_r, _ = pearsonr(train_df[target], pred_train)
        metrics.append({
            "target": target, "mae": mae, "rmse": rmse, "pearson_r": r, "p_value": p,
            "train_r": train_r, "overfit_gap": train_r - r,
            "best_iteration": model.best_iteration_,
        })

    return pd.DataFrame(metrics), pd.DataFrame(cal_preds), pd.DataFrame(test_preds)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(COMBINED_CSV)
    train_df, cal_df, test_df = three_way_split(df)
    print(f"Split: train={len(train_df)}, calibration={len(cal_df)}, test={len(test_df)}")

    t0 = time.time()
    print("Training color-only models (20d)...")
    color_metrics, color_cal_preds, color_test_preds = train_and_eval(
        train_df, cal_df, test_df, COLOR_COLS, "color_only"
    )

    print("Training multi-modal models (532d)...")
    mm_metrics, mm_cal_preds, mm_test_preds = train_and_eval(
        train_df, cal_df, test_df, COLOR_COLS + CLIP_COLS, "multimodal"
    )
    total_time = time.time() - t0
    print(f"Done in {total_time:.1f}s")

    # merge predictions from both models into single test/cal csvs
    color_test_preds = color_test_preds.add_prefix("color_")
    color_test_preds = color_test_preds.rename(columns={"color_fileName": "fileName"})
    mm_test_preds = mm_test_preds.add_prefix("mm_")
    mm_test_preds = mm_test_preds.rename(columns={"mm_fileName": "fileName"})
    test_combined = color_test_preds.merge(mm_test_preds, on="fileName")
    test_combined.to_csv(PRED_TEST_CSV, index=False)

    color_cal_preds = color_cal_preds.add_prefix("color_")
    color_cal_preds = color_cal_preds.rename(columns={"color_fileName": "fileName"})
    mm_cal_preds = mm_cal_preds.add_prefix("mm_")
    mm_cal_preds = mm_cal_preds.rename(columns={"mm_fileName": "fileName"})
    cal_combined = color_cal_preds.merge(mm_cal_preds, on="fileName")
    cal_combined.to_csv(PRED_CAL_CSV, index=False)

    # report
    lines = []
    lines.append("# Sentiment Predictor Training Report\n")
    lines.append(f"- Split (stratified by category): train={len(train_df)} ({TRAIN_FRAC:.0%}), "
                  f"calibration={len(cal_df)} ({CAL_FRAC:.0%}), test={len(test_df)} ({TEST_FRAC:.0%})")
    lines.append(f"- Targets: {len(TARGET_COLS)} independent sentiment scales (of 22 columns / 11 bipolar pairs)")
    lines.append(f"- Training time: {total_time:.1f}s for {len(TARGET_COLS)*2} models")
    lines.append("")
    lines.append("## Ablation: color-only (20d) vs. multi-modal (532d)")
    lines.append("")
    lines.append("| target | color MAE | mm MAE | color RMSE | mm RMSE | color r | mm r |")
    lines.append("|---|---|---|---|---|---|---|")
    for c, m in zip(color_metrics.itertuples(), mm_metrics.itertuples()):
        lines.append(f"| {c.target} | {c.mae:.3f} | {m.mae:.3f} | {c.rmse:.3f} | {m.rmse:.3f} "
                      f"| {c.pearson_r:.3f} | {m.pearson_r:.3f} |")
    lines.append("")
    lines.append("| **average** | **{:.3f}** | **{:.3f}** | **{:.3f}** | **{:.3f}** | **{:.3f}** | **{:.3f}** |".format(
        color_metrics["mae"].mean(), mm_metrics["mae"].mean(),
        color_metrics["rmse"].mean(), mm_metrics["rmse"].mean(),
        color_metrics["pearson_r"].mean(), mm_metrics["pearson_r"].mean(),
    ))
    lines.append("")
    lines.append(f"Baseline paper (color-only, different pipeline/model): Pearson r=0.13, RMSE=0.24 (on a 0-1 scale; "
                  f"our RMSE/MAE above are on the original 0-10 scale, not directly comparable in magnitude).")
    lines.append("")
    lines.append("## Overfit check: train-set r vs. test-set r (multi-modal model)")
    lines.append("")
    lines.append("Large gaps mean the model is memorizing training data rather than generalizing.")
    lines.append("")
    lines.append("| target | train r | test r | gap | best iteration |")
    lines.append("|---|---|---|---|---|")
    for m in mm_metrics.itertuples():
        lines.append(f"| {m.target} | {m.train_r:.3f} | {m.pearson_r:.3f} | {m.overfit_gap:.3f} | {m.best_iteration} |")
    lines.append("")
    lines.append(f"**Average gap: {mm_metrics['overfit_gap'].mean():.3f}** "
                  f"(was 0.303 before regularization + early stopping).")
    lines.append("")
    lines.append(f"Models saved to `{MODELS_DIR.name}/`. Predictions saved to `{PRED_TEST_CSV.name}` "
                  f"and `{PRED_CAL_CSV.name}` (the latter reserved for next week's Conformal Prediction step).")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
