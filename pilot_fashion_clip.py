"""
Pilot test for the Fashion-CLIP embedding pipeline.

Purpose: sanity-check that we can load Fashion-CLIP, extract 512d image
embeddings, and that similarity between embeddings behaves sensibly
(same-category items should be more similar to each other on average
than cross-category items) BEFORE running this over all 1,169 images.

Run: python3 pilot_fashion_clip.py
Outputs:
  pilot_results.md   - human-readable report (similarity matrix, summary)
  pilot_embeddings.csv - the 12 sample embeddings (512d each)
"""
import random
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "images"
KEYWORD_CSV = BASE_DIR / "keyword.csv"
REPORT_PATH = BASE_DIR / "pilot_results.md"
EMBED_CSV_PATH = BASE_DIR / "pilot_embeddings.csv"

MODEL_NAME = "patrickjohncyh/fashion-clip"
SEED = 0
N_PER_CATEGORY = 4
CATEGORIES = ["W_TOP_KNIT", "W_OUTER_COAT", "W_DRESS_DRESS"]


def main():
    random.seed(SEED)
    df = pd.read_csv(KEYWORD_CSV)

    sample_files = []
    for cat in CATEGORIES:
        matches = df[df["fileName"].str.startswith(cat)]["fileName"].tolist()
        sample_files += random.sample(matches, N_PER_CATEGORY)

    print(f"Pilot sample: {len(sample_files)} images across {CATEGORIES}")

    t0 = time.time()
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    load_time = time.time() - t0
    print(f"Model load time: {load_time:.1f}s")

    images = [Image.open(IMG_DIR / f"{f}.jpg").convert("RGB") for f in sample_files]

    t0 = time.time()
    inputs = processor(images=images, return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = model.get_image_features(**inputs)
    # newer transformers versions may wrap the result; unwrap defensively
    if not torch.is_tensor(feats):
        feats = getattr(feats, "image_embeds", None) or getattr(feats, "pooler_output", None)
    inference_time = time.time() - t0
    print(f"Inference time for {len(images)} images: {inference_time:.2f}s")
    print("Embedding shape:", tuple(feats.shape))

    feats_norm = feats / feats.norm(dim=-1, keepdim=True)
    sim = (feats_norm @ feats_norm.T).tolist()

    # save raw embeddings to csv
    embed_df = pd.DataFrame(feats.numpy(), index=sample_files)
    embed_df.to_csv(EMBED_CSV_PATH)

    # compute within-category vs cross-category average similarity
    cat_of = {f: next(c for c in CATEGORIES if f.startswith(c)) for f in sample_files}
    within, cross = [], []
    for i, fi in enumerate(sample_files):
        for j, fj in enumerate(sample_files):
            if i == j:
                continue
            if cat_of[fi] == cat_of[fj]:
                within.append(sim[i][j])
            else:
                cross.append(sim[i][j])
    within_avg = sum(within) / len(within)
    cross_avg = sum(cross) / len(cross)

    # write markdown report
    lines = []
    lines.append("# Fashion-CLIP Pilot Test Results\n")
    lines.append(f"- Model: `{MODEL_NAME}`")
    lines.append(f"- Model load time: {load_time:.1f}s")
    lines.append(f"- Inference time for {len(images)} images: {inference_time:.2f}s")
    lines.append(f"- Embedding shape: {tuple(feats.shape)}")
    lines.append("")
    lines.append("## Sanity check: within-category vs cross-category cosine similarity")
    lines.append(f"- Avg similarity, same category: **{within_avg:.4f}**")
    lines.append(f"- Avg similarity, different category: **{cross_avg:.4f}**")
    verdict = "PASS (same-category items cluster tighter, as expected)" if within_avg > cross_avg else \
        "CHECK (no clear separation — investigate before scaling up)"
    lines.append(f"- Verdict: **{verdict}**")
    lines.append("")
    lines.append("## Full cosine similarity matrix")
    lines.append("")
    header = "| file | " + " | ".join(sample_files) + " |"
    sep = "|---" * (len(sample_files) + 1) + "|"
    lines.append(header)
    lines.append(sep)
    for i, f in enumerate(sample_files):
        row = " | ".join(f"{v:.2f}" for v in sim[i])
        lines.append(f"| {f} | {row} |")
    lines.append("")
    lines.append(f"Raw embeddings saved to `{EMBED_CSV_PATH.name}`.")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT_PATH}")
    print(f"Embeddings written to {EMBED_CSV_PATH}")


if __name__ == "__main__":
    main()
