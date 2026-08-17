"""
Side comparison to train_sentiment_predictor.py: same task, same split,
same 11 targets, same color-only vs. multi-modal ablation -- but using
TabPFN (a pretrained tabular foundation model, in-context learning, no
gradient training) instead of LightGBM.

TabPFN doesn't really "train" in the traditional sense -- .fit() just
caches the training set, and the actual computation happens at .predict()
time (in-context inference over the cached examples). There's no
early-stopping/regularization to tune here, which is part of the appeal:
minimal hyperparameter surface, at the cost of being a much newer, less
battle-tested tool, and (per feasibility check) ~10s of predict time per
target -- slower than LightGBM's near-instant inference, though still
fast enough in absolute terms at this data size.

Run: python3 train_tabpfn_predictor.py
Outputs:
  tabpfn_report.md - ablation table (MAE/RMSE/Pearson r), directly comparable
                      to training_report.md's LightGBM numbers
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNRegressor

BASE_DIR = Path(__file__).parent
COMBINED_CSV = BASE_DIR / "combined_features.csv"
REPORT_PATH = BASE_DIR / "tabpfn_report.md"
PRED_TEST_CSV = BASE_DIR / "predictions_test_tabpfn.csv"
PRED_CAL_CSV = BASE_DIR / "predictions_calibration_tabpfn.csv"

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


def train_and_eval(train_df, cal_df, test_df, feature_cols, label):
    X_train = train_df[feature_cols]
    X_cal = cal_df[feature_cols]
    X_test = test_df[feature_cols]
    metrics = []
    cal_preds = {"fileName": cal_df["fileName"].values}
    test_preds = {"fileName": test_df["fileName"].values}

    for target in TARGET_COLS:
        t0 = time.time()
        model = TabPFNRegressor(random_state=SEED)
        model.fit(X_train, train_df[target])
        pred_train = model.predict(X_train)
        pred_cal = model.predict(X_cal)
        pred_test = model.predict(X_test)
        elapsed = time.time() - t0

        cal_preds[f"{target}_pred"] = pred_cal
        cal_preds[f"{target}_true"] = cal_df[target].to_numpy()
        test_preds[f"{target}_pred"] = pred_test
        test_preds[f"{target}_true"] = test_df[target].to_numpy()

        y_test = test_df[target].to_numpy()
        mae = mean_absolute_error(y_test, pred_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred_test))
        r, p = pearsonr(y_test, pred_test)
        train_r, _ = pearsonr(train_df[target], pred_train)
        metrics.append({
            "target": target, "mae": mae, "rmse": rmse, "pearson_r": r,
            "train_r": train_r, "overfit_gap": train_r - r, "time_s": elapsed,
        })
        print(f"  [{label}] {target}: r={r:.3f} ({elapsed:.1f}s)")

    return pd.DataFrame(metrics), pd.DataFrame(cal_preds), pd.DataFrame(test_preds)


def main():
    df = pd.read_csv(COMBINED_CSV)
    train_df, cal_df, test_df = three_way_split(df)
    print(f"Split: train={len(train_df)}, calibration={len(cal_df)}, test={len(test_df)} "
          f"(calibration unused here -- TabPFN is a comparison run, not the pipeline model)")

    t0 = time.time()
    print("Training color-only TabPFN models (20d)...")
    color_metrics, color_cal_preds, color_test_preds = train_and_eval(
        train_df, cal_df, test_df, COLOR_COLS, "color"
    )

    print("Training multi-modal TabPFN models (532d)...")
    mm_metrics, mm_cal_preds, mm_test_preds = train_and_eval(
        train_df, cal_df, test_df, COLOR_COLS + CLIP_COLS, "multimodal"
    )
    total_time = time.time() - t0
    print(f"Done in {total_time:.1f}s")

    # save predictions in the same shape as train_sentiment_predictor.py's
    # output, so the conformal prediction step can consume either backend
    color_test_preds = color_test_preds.add_prefix("color_").rename(columns={"color_fileName": "fileName"})
    mm_test_preds = mm_test_preds.add_prefix("mm_").rename(columns={"mm_fileName": "fileName"})
    color_test_preds.merge(mm_test_preds, on="fileName").to_csv(PRED_TEST_CSV, index=False)

    color_cal_preds = color_cal_preds.add_prefix("color_").rename(columns={"color_fileName": "fileName"})
    mm_cal_preds = mm_cal_preds.add_prefix("mm_").rename(columns={"mm_fileName": "fileName"})
    color_cal_preds.merge(mm_cal_preds, on="fileName").to_csv(PRED_CAL_CSV, index=False)

    lines = []
    lines.append("# TabPFN Predictor Comparison Report\n")
    lines.append("Side comparison to `training_report.md` (LightGBM) -- same split, same targets, "
                  "same ablation structure. Not used for the actual pipeline unless it clearly wins.")
    lines.append("")
    lines.append(f"- Split (stratified by category): train={len(train_df)}, test={len(test_df)} "
                  f"(calibration set unused in this comparison)")
    lines.append(f"- Total time: {total_time:.1f}s for {len(TARGET_COLS)*2} target/feature-set combos")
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
    lines.append("## Overfit check: train-set r vs. test-set r (multi-modal model)")
    lines.append("")
    lines.append("| target | train r | test r | gap | predict+fit time |")
    lines.append("|---|---|---|---|---|")
    for m in mm_metrics.itertuples():
        lines.append(f"| {m.target} | {m.train_r:.3f} | {m.pearson_r:.3f} | {m.overfit_gap:.3f} | {m.time_s:.1f}s |")
    lines.append("")
    lines.append(f"**Average gap: {mm_metrics['overfit_gap'].mean():.3f}** "
                  f"(LightGBM regularized comparison: 0.213 -- see training_report.md).")
    lines.append("")
    lines.append("## Head-to-head vs. LightGBM (from training_report.md)")
    lines.append("")
    lines.append(f"| model | avg color r | avg mm r | avg mm MAE | avg mm RMSE | avg overfit gap |")
    lines.append(f"|---|---|---|---|---|---|")
    lines.append(f"| LightGBM (regularized) | 0.223 | 0.713 | 1.132 | 1.544 | 0.213 |")
    lines.append(f"| TabPFN | {color_metrics['pearson_r'].mean():.3f} | {mm_metrics['pearson_r'].mean():.3f} "
                  f"| {mm_metrics['mae'].mean():.3f} | {mm_metrics['rmse'].mean():.3f} "
                  f"| {mm_metrics['overfit_gap'].mean():.3f} |")
    lines.append("")
    lines.append(f"Predictions saved to `{PRED_TEST_CSV.name}` and `{PRED_CAL_CSV.name}` -- same shape as "
                  f"the LightGBM predictions files, so Conformal Prediction can wrap either backend.")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
