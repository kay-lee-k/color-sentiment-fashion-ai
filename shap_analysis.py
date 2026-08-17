"""
XAI layer: grouped SHAP values for the multi-modal LightGBM models, computed
exactly (TreeExplainer, no sampling) across the full test set.

Grouping: 532 raw features -> 6 human-meaningful units. Explaining 512
individual CLIP dimensions is not meaningful to an MD ("clip_347 contributed
+0.03" means nothing); explaining "visual style contributed +1.4" does.
SHAP values are additive by construction, so summing a subset's values
gives that subset's total contribution -- grouping is exact, not an
approximation, unlike the KernelExplainer route tested earlier for TabPFN.

Groups:
  dominant_color_1..5  - each color's [R, G, B, palette_index] SHAP values summed
  visual_style          - all 512 Fashion-CLIP embedding dims' SHAP values summed

Run: python3 shap_analysis.py
Outputs:
  shap_values.csv   - long format: fileName, target, group, shap_value (234*11*6 rows)
  shap_summary.md    - global importance ranking per target + additivity check
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).parent
COMBINED_CSV = BASE_DIR / "combined_features.csv"
MODELS_DIR = BASE_DIR / "models"
SHAP_CSV = BASE_DIR / "shap_values.csv"
SUMMARY_PATH = BASE_DIR / "shap_summary.md"

TARGET_COLS = [
    "classic", "simple", "elegant", "demure", "calm", "dark",
    "hard", "premium", "life", "normal", "mannish",
]
COLOR_COLS = [f"c{i}_{ch}" for i in range(1, 6) for ch in ("r", "g", "b", "palette_idx")]
CLIP_COLS = [f"clip_{i}" for i in range(512)]
FEATURE_COLS = COLOR_COLS + CLIP_COLS

GROUPS = {
    **{f"dominant_color_{i}": [f"c{i}_r", f"c{i}_g", f"c{i}_b", f"c{i}_palette_idx"] for i in range(1, 6)},
    "visual_style": CLIP_COLS,
}
GROUP_NAMES = list(GROUPS.keys())


def load_test_split():
    import re
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(COMBINED_CSV)

    def category_of(f):
        return re.sub(r" \(\d+\)$", "", f)

    category = df["fileName"].map(category_of)
    trainval_df, test_df = train_test_split(df, test_size=0.2, stratify=category, random_state=42)
    return test_df


def main():
    test_df = load_test_split()
    X_test = test_df[FEATURE_COLS]

    rows = []
    additivity_checks = []
    importance_rows = []

    for target in TARGET_COLS:
        model = joblib.load(MODELS_DIR / f"multimodal_{target}.joblib")

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test)  # (n_items, n_features)
        base_value = explainer.expected_value

        grouped = np.zeros((len(X_test), len(GROUP_NAMES)))
        for gi, gname in enumerate(GROUP_NAMES):
            col_idx = [FEATURE_COLS.index(c) for c in GROUPS[gname]]
            grouped[:, gi] = sv[:, col_idx].sum(axis=1)

        # additivity check: base_value + sum(all grouped shap) should equal model prediction
        pred = model.predict(X_test)
        reconstructed = base_value + grouped.sum(axis=1)
        max_diff = np.abs(pred - reconstructed).max()
        additivity_checks.append({"target": target, "max_diff": max_diff})

        for i, fname in enumerate(test_df["fileName"].values):
            for gi, gname in enumerate(GROUP_NAMES):
                rows.append({"fileName": fname, "target": target, "group": gname, "shap_value": grouped[i, gi]})

        mean_abs = np.abs(grouped).mean(axis=0)
        for gi, gname in enumerate(GROUP_NAMES):
            importance_rows.append({"target": target, "group": gname, "mean_abs_shap": mean_abs[gi]})

        print(f"{target}: additivity max_diff={max_diff:.2e}, "
              f"top group={GROUP_NAMES[np.argmax(mean_abs)]}")

    shap_df = pd.DataFrame(rows)
    shap_df.to_csv(SHAP_CSV, index=False)

    importance_df = pd.DataFrame(importance_rows)
    additivity_df = pd.DataFrame(additivity_checks)

    lines = ["# SHAP Analysis Summary (grouped, exact via TreeExplainer)\n"]
    lines.append(f"- Groups: {', '.join(GROUP_NAMES)}")
    lines.append(f"- Test items explained: {len(test_df)} (full test set, exact SHAP -- no sampling)")
    lines.append("")
    lines.append("## Additivity check (base_value + sum(group SHAP) should equal model prediction)")
    lines.append("")
    lines.append("| target | max reconstruction error |")
    lines.append("|---|---|")
    for row in additivity_df.itertuples():
        lines.append(f"| {row.target} | {row.max_diff:.2e} |")
    lines.append("")
    lines.append("## Global importance (mean |SHAP|), per target")
    lines.append("")
    pivot = importance_df.pivot(index="group", columns="target", values="mean_abs_shap")
    pivot = pivot.loc[GROUP_NAMES]
    lines.append("| group | " + " | ".join(TARGET_COLS) + " |")
    lines.append("|---|" + "---|" * len(TARGET_COLS))
    for group in GROUP_NAMES:
        vals = " | ".join(f"{pivot.loc[group, t]:.3f}" for t in TARGET_COLS)
        lines.append(f"| {group} | {vals} |")
    lines.append("")
    lines.append("## Top group per target")
    lines.append("")
    for target in TARGET_COLS:
        top = pivot[target].idxmax()
        lines.append(f"- **{target}**: {top} ({pivot.loc[top, target]:.3f})")

    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSHAP values saved to {SHAP_CSV}")
    print(f"Summary saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
