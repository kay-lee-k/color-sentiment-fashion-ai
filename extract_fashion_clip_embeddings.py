"""
Extracts Fashion-CLIP (512d) embeddings for all 1,169 images, and runs the
full-scale version of the validation check the pilot only sampled 12 images
for: does embedding-space similarity actually correlate with sentiment-label
similarity (from keyword.csv)? That's the real evidence for whether
Fashion-CLIP features carry sentiment-relevant signal at all -- category
clustering (checked in the pilot) only proves the embeddings have SOME
structure, not that the structure relates to sentiment.

Run: python3 extract_fashion_clip_embeddings.py
Outputs:
  fashion_clip_embeddings.csv - fileName + 512 numeric embedding columns
  combined_features.csv       - fileName + 20 color cols + 512 embedding cols
                                 + 22 sentiment label cols, all aligned
                                 (this is the model-ready input for week 2)
  fashion_clip_report.md      - timing, category-clustering sanity check,
                                 and the embedding-vs-sentiment correlation
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from scipy.stats import pearsonr

BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "images"
KEYWORD_CSV = BASE_DIR / "keyword.csv"
COLOR_FEATURES_CSV = BASE_DIR / "color_features.csv"
EMBEDDINGS_CSV = BASE_DIR / "fashion_clip_embeddings.csv"
COMBINED_CSV = BASE_DIR / "combined_features.csv"
REPORT_PATH = BASE_DIR / "fashion_clip_report.md"

MODEL_NAME = "patrickjohncyh/fashion-clip"
BATCH_SIZE = 32
SENTIMENT_COLS = [
    "well_deco", "classic", "fancy", "simple", "sexy", "elegant", "lively",
    "demure", "energetic", "calm", "light", "dark", "soft", "hard",
    "pratical", "premium", "party", "life", "standout", "normal",
    "femine", "mannish",
]


def category_of(file_name):
    import re
    return re.sub(r" \(\d+\)$", "", file_name)


def extract_embeddings(file_names, processor, model):
    all_feats = []
    t0 = time.time()
    for start in range(0, len(file_names), BATCH_SIZE):
        batch_names = file_names[start:start + BATCH_SIZE]
        images = [Image.open(IMG_DIR / f"{f}.jpg").convert("RGB") for f in batch_names]
        inputs = processor(images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
        if not torch.is_tensor(feats):
            feats = getattr(feats, "image_embeds", None) or getattr(feats, "pooler_output", None)
        all_feats.append(feats.numpy())

        done = min(start + BATCH_SIZE, len(file_names))
        if done % (BATCH_SIZE * 5) == 0 or done == len(file_names):
            elapsed = time.time() - t0
            rate = done / elapsed
            eta = (len(file_names) - done) / rate if rate > 0 else 0
            print(f"  {done}/{len(file_names)} done ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    return np.concatenate(all_feats, axis=0), time.time() - t0


def main():
    df = pd.read_csv(KEYWORD_CSV)
    file_names = df["fileName"].tolist()

    print(f"Loading {MODEL_NAME}...")
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    print(f"Extracting embeddings for {len(file_names)} images...")
    embeddings, embed_time = extract_embeddings(file_names, processor, model)
    print(f"Done in {embed_time:.1f}s. Shape: {embeddings.shape}")

    embed_df = pd.DataFrame(
        embeddings, columns=[f"clip_{i}" for i in range(embeddings.shape[1])]
    )
    embed_df.insert(0, "fileName", file_names)
    embed_df.to_csv(EMBEDDINGS_CSV, index=False)

    # --- sanity check 1: within vs cross-category similarity (full dataset) ---
    norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    sim_matrix = norm @ norm.T
    categories = np.array([category_of(f) for f in file_names])
    same_cat = categories[:, None] == categories[None, :]
    iu = np.triu_indices(len(file_names), k=1)
    within_sim = sim_matrix[iu][same_cat[iu]]
    cross_sim = sim_matrix[iu][~same_cat[iu]]

    # --- sanity check 2: embedding similarity vs sentiment similarity ---
    sentiment = df[SENTIMENT_COLS].to_numpy(dtype=float) / 10.0
    sent_norm = sentiment / np.linalg.norm(sentiment, axis=1, keepdims=True)
    sent_sim_matrix = sent_norm @ sent_norm.T

    emb_sim_flat = sim_matrix[iu]
    sent_sim_flat = sent_sim_matrix[iu]
    r, p = pearsonr(emb_sim_flat, sent_sim_flat)

    # --- merge combined feature matrix for week-2 modeling ---
    color_df = pd.read_csv(COLOR_FEATURES_CSV)
    combined = df[["fileName"] + SENTIMENT_COLS].merge(color_df, on="fileName", how="inner")
    combined = combined.merge(embed_df, on="fileName", how="inner")
    combined.to_csv(COMBINED_CSV, index=False)

    lines = []
    lines.append("# Fashion-CLIP Full Embedding Extraction Report\n")
    lines.append(f"- Model: `{MODEL_NAME}`")
    lines.append(f"- Images embedded: {len(file_names)}")
    lines.append(f"- Extraction time: {embed_time:.1f}s ({embed_time/len(file_names)*1000:.0f} ms/image)")
    lines.append(f"- Embedding shape: {embeddings.shape}")
    lines.append("")
    lines.append("## Sanity check 1: category clustering (full dataset, not just pilot sample)")
    lines.append(f"- Avg similarity, same category: **{within_sim.mean():.4f}** (n={len(within_sim):,} pairs)")
    lines.append(f"- Avg similarity, different category: **{cross_sim.mean():.4f}** (n={len(cross_sim):,} pairs)")
    lines.append("")
    lines.append("## Sanity check 2: does embedding similarity relate to SENTIMENT similarity?")
    lines.append("This is the real test -- category clustering alone doesn't prove the embeddings")
    lines.append("carry sentiment signal, only that they have some structure.")
    lines.append("")
    lines.append(f"- Pearson r (embedding similarity vs. sentiment-label similarity): **{r:.4f}** (p={p:.2e}, n={len(emb_sim_flat):,} pairs)")
    verdict = (
        "POSITIVE SIGNAL: embedding similarity is meaningfully correlated with sentiment "
        "similarity -- images Fashion-CLIP considers visually similar do tend to get similar "
        "human sentiment ratings. This supports the core multi-modal hypothesis."
        if r > 0.1 else
        "WEAK/NO SIGNAL: correlation is small -- worth investigating before assuming multi-modal "
        "embeddings will outperform the color-only baseline on sentiment prediction specifically."
    )
    lines.append(f"- Verdict: {verdict}")
    lines.append("")
    lines.append(f"For reference, the baseline paper's color-only model achieved Pearson r=0.13 "
                  f"predicting sentiment scores directly (not a similarity-correlation, so not "
                  f"directly comparable in magnitude, but same order of signal to calibrate against).")
    lines.append("")
    lines.append(f"Embeddings saved to `{EMBEDDINGS_CSV.name}` ({embed_df.shape[0]} rows x 512 columns).")
    lines.append(f"Combined model-ready dataset saved to `{COMBINED_CSV.name}` "
                  f"({combined.shape[0]} rows x {combined.shape[1]-1} columns: "
                  f"22 sentiment labels + 20 color features + 512 embedding features).")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
