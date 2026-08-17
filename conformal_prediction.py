"""
Uncertainty layer: normalized (locally-weighted) split conformal prediction,
wrapped around whichever point-predictor backend (LightGBM or TabPFN) --
this is the "works on any model" wrapper, applied to the point predictions
already produced by train_sentiment_predictor.py / train_tabpfn_predictor.py.

Why this instead of Conformalized Quantile Regression (tried first): CQR
needs a model to directly predict quantiles (e.g. the 97.5th percentile) of
the sentiment score itself. That broke here -- roughly half of `classic`'s
labels sit at 8/9/10, so a model can trivially "satisfy" the 97.5th
percentile by predicting a flat 10.0 for every item, with zero incentive to
learn real per-item variation. Confirmed empirically: LightGBM's quantile
model output std=0.00 across the whole test set (a single constant value).

Normalized conformal prediction sidesteps this by never trying to predict
the bounded 0-10 score's quantiles directly. Instead:
  1. Train a small auxiliary model, sigma(x), to predict EXPECTED ERROR
     MAGNITUDE (|true-pred|) from features -- an unbounded, right-skewed
     quantity with no ceiling to collapse toward.
  2. Nonconformity score = |true-pred| / sigma(x)  (normalized residual).
  3. q = the 95th percentile of normalized scores on a calibration split.
  4. Final interval = point_pred +/- q * sigma(x) -- width now genuinely
     varies per item, based on how hard THAT item is predicted to be.

One subtlety that keeps this rigorous: sigma(x) only needs to be FIXED
before touching the calibration-quantile step for the coverage guarantee
to hold -- it doesn't need to be a great difficulty estimator. To keep
sigma(x) honest (not fit on residuals from data the point-model already
memorized, which would be artificially small), it's trained on one half of
the calibration set (never used for point-model training) and the final
quantile q is computed on the OTHER half -- so sigma(x) is a fixed,
independent function by the time it's used for calibration.

"Misclassification" for the risk-coverage curve (regression, not
classification) = point prediction off from true value by more than 2.0
points on the 0-10 scale (agreed with user).

Run: python3 conformal_prediction.py
Outputs:
  conformal_report.md          - coverage validation, avg interval width,
                                  risk-coverage curve, for all 4
                                  backend x feature-set combinations
  intervals_test_<backend>.csv - per-item lower/upper bounds, both feature sets
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).parent
COMBINED_CSV = BASE_DIR / "combined_features.csv"
REPORT_PATH = BASE_DIR / "conformal_report.md"

TARGET_COLS = [
    "classic", "simple", "elegant", "demure", "calm", "dark",
    "hard", "premium", "life", "normal", "mannish",
]
COLOR_COLS = [f"c{i}_{ch}" for i in range(1, 6) for ch in ("r", "g", "b", "palette_idx")]
CLIP_COLS = [f"clip_{i}" for i in range(512)]

ALPHA = 0.05  # 95% target coverage
MISCLASS_TOLERANCE = 2.0
SIGMA_FLOOR = 0.15  # minimum predicted difficulty, avoids degenerate near-zero widths
SEED = 42
FILTER_STEPS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def category_of(file_name):
    return re.sub(r" \(\d+\)$", "", file_name)


def cal_split(cal_df):
    category = cal_df["fileName"].map(category_of)
    fit_df, calib_df = train_test_split(cal_df, test_size=0.5, stratify=category, random_state=SEED)
    return fit_df, calib_df


def run_target(feat_cols, cal_fit, cal_calib, test_df, features_by_name, pred_col, true_col):
    X_fit = features_by_name.loc[cal_fit["fileName"], feat_cols].to_numpy()
    resid_fit = np.abs(cal_fit[true_col].to_numpy() - cal_fit[pred_col].to_numpy())

    diff_model = LGBMRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=4, num_leaves=7,
        min_child_samples=10, random_state=SEED, verbosity=-1,
    )
    diff_model.fit(X_fit, resid_fit)

    X_calib = features_by_name.loc[cal_calib["fileName"], feat_cols].to_numpy()
    X_test = features_by_name.loc[test_df["fileName"], feat_cols].to_numpy()
    sigma_calib = np.clip(diff_model.predict(X_calib), SIGMA_FLOOR, None)
    sigma_test = np.clip(diff_model.predict(X_test), SIGMA_FLOOR, None)

    resid_calib = np.abs(cal_calib[true_col].to_numpy() - cal_calib[pred_col].to_numpy())
    norm_scores = resid_calib / sigma_calib
    n = len(norm_scores)
    level = min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)
    q = float(np.quantile(norm_scores, level))

    pred_test = test_df[pred_col].to_numpy()
    y_true = test_df[true_col].to_numpy()
    # clip to the valid 0-10 sentiment scale for reporting -- can only ever
    # keep or improve coverage, since the true value is itself in [0,10]
    lo = np.clip(pred_test - q * sigma_test, 0, 10)
    hi = np.clip(pred_test + q * sigma_test, 0, 10)
    width = hi - lo
    covered = (y_true >= lo) & (y_true <= hi)

    return {
        "q": q, "coverage": covered.mean(), "avg_width": width.mean(),
        "width": width, "lo": lo, "hi": hi, "y_true": y_true, "point_pred": pred_test,
        "sigma_test_std": sigma_test.std(),
    }


def risk_coverage_curve(results, feat_label):
    subset = [r for k, r in results.items() if k[1] == feat_label]
    widths = np.mean([r["width"] for r in subset], axis=0)
    misclass = np.zeros(len(widths), dtype=bool)
    for r in subset:
        misclass |= np.abs(r["y_true"] - r["point_pred"]) > MISCLASS_TOLERANCE

    order = np.argsort(-widths)
    n = len(widths)
    rows = []
    for frac in FILTER_STEPS:
        n_filtered = int(n * frac)
        kept_idx = order[n_filtered:]
        rate = misclass[kept_idx].mean() if len(kept_idx) > 0 else float("nan")
        rows.append({"filtered_pct": frac, "n_kept": len(kept_idx), "misclass_rate": rate})
    return pd.DataFrame(rows)


def main():
    features_by_name = pd.read_csv(COMBINED_CSV).set_index("fileName")
    lgb_cal = pd.read_csv(BASE_DIR / "predictions_calibration.csv")
    lgb_test = pd.read_csv(BASE_DIR / "predictions_test.csv")
    tab_cal = pd.read_csv(BASE_DIR / "predictions_calibration_tabpfn.csv")
    tab_test = pd.read_csv(BASE_DIR / "predictions_test_tabpfn.csv")

    backends = [("LightGBM", lgb_cal, lgb_test), ("TabPFN", tab_cal, tab_test)]
    results = {}

    for backend_name, cal_df, test_df in backends:
        cal_fit, cal_calib = cal_split(cal_df)
        print(f"\n=== {backend_name} === (cal_fit={len(cal_fit)}, cal_calib={len(cal_calib)}, test={len(test_df)})")
        for feat_label, feat_cols in [("color", COLOR_COLS), ("mm", COLOR_COLS + CLIP_COLS)]:
            for target in TARGET_COLS:
                pred_col, true_col = f"{feat_label}_{target}_pred", f"{feat_label}_{target}_true"
                r = run_target(feat_cols, cal_fit, cal_calib, test_df, features_by_name, pred_col, true_col)
                results[(backend_name, feat_label, target)] = r
                print(f"  [{feat_label}] {target}: coverage={r['coverage']:.3f} avg_width={r['avg_width']:.2f} "
                      f"width_std={r['sigma_test_std']:.3f} q={r['q']:.2f}")

    for backend_name, cal_df, test_df in backends:
        out = {"fileName": test_df["fileName"].values}
        for (b, feat_label, target), r in results.items():
            if b != backend_name:
                continue
            out[f"{feat_label}_{target}_lo"] = r["lo"]
            out[f"{feat_label}_{target}_hi"] = r["hi"]
            out[f"{feat_label}_{target}_true"] = r["y_true"]
        pd.DataFrame(out).to_csv(BASE_DIR / f"intervals_test_{backend_name.lower()}.csv", index=False)

    lines = ["# Conformal Prediction Report (normalized/locally-weighted, 95% target coverage)\n"]
    lines.append(f"- Misclassification tolerance: point prediction off by more than {MISCLASS_TOLERANCE} "
                  f"points (0-10 scale) counts as misclassified.")
    lines.append(f"- sigma(x) floor: {SIGMA_FLOOR} (minimum predicted difficulty, prevents degenerate near-zero widths)")
    lines.append("")

    for backend_name, cal_df, test_df in backends:
        lines.append(f"## {backend_name}\n")
        lines.append("### Coverage validation (should be close to 95%)")
        lines.append("")
        lines.append("| target | feature set | coverage | avg interval width | q | per-item width std |")
        lines.append("|---|---|---|---|---|---|")
        subset = {k: r for k, r in results.items() if k[0] == backend_name}
        for (b, feat_label, target), r in subset.items():
            lines.append(f"| {target} | {feat_label} | {r['coverage']:.1%} | {r['avg_width']:.2f} "
                          f"| {r['q']:.2f} | {np.std(r['width']):.3f} |")
        overall_cov = np.mean([r["coverage"] for r in subset.values()])
        overall_width = np.mean([r["avg_width"] for r in subset.values()])
        lines.append("")
        lines.append(f"**Overall avg coverage: {overall_cov:.1%}** (target: 95%). "
                      f"**Overall avg interval width: {overall_width:.2f}**")
        lines.append("")

        for feat_label in ["color", "mm"]:
            lines.append(f"### Risk-coverage curve ({'color-only' if feat_label=='color' else 'multi-modal'})")
            lines.append("")
            curve = risk_coverage_curve(subset, feat_label)
            lines.append("| filtered (most uncertain) | items kept | misclassification rate |")
            lines.append("|---|---|---|")
            for row in curve.itertuples():
                lines.append(f"| {row.filtered_pct:.0%} | {row.n_kept} | {row.misclass_rate:.1%} |")
            lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
