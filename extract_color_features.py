"""
Rebuilds the 20-dimensional color feature vector (Python, K-Means-based),
replacing the original TensorFlow.js/DBSCAN pipeline.

Pipeline: run a human clothes-parsing model (mattmdjaga/segformer_b2_clothes,
trained on ATR) per image -> select the pixel classes matching the item's
category from its filename (e.g. W_BOTTOM_PANTS -> Pants/Skirt classes) ->
K-Means (k=5) on ONLY those pixels -> rank clusters by size -> map each
dominant color to the nearest entry in the 25-color fashion palette ->
emit [R/255, G/255, B/255, palette_index/24] per dominant color (20 values).

Two earlier approaches were tried and rejected before this one:
  1. Clustering raw image pixels: background (studio backdrops, or full
     lifestyle scenes with furniture) dominated the "dominant color" in
     ~45% of images.
  2. Generic foreground segmentation (rembg/u2net) and rembg's cloth_seg
     model: these photos are ON-MODEL shots, not flat product shots, so
     generic foreground segmentation grabs the whole person (skin, hair,
     shoes, bag) along with the garment, and rembg's cloth_seg model
     failed outright on a test image (empty mask for the labeled category).
The clothes parser used here explicitly separates Hair/Face/Arms/Legs/
Shoes/Bag from Upper-clothes/Skirt/Pants/Dress, which is what this needs.

Known limitation: this parser has only one generic "Upper-clothes" class
(no separate outerwear class), so a cardigan worn over a blouse will have
both merged into one mask. Acceptable trade-off; worth a one-line mention
in the paper's limitations if it comes up in manual review.

Run: python3 extract_color_features.py
Outputs:
  color_features.csv          - fileName + 20 numeric feature columns (model input)
  color_features_detailed.csv - + palette names/pixel-share/mask info (for inspection)
  color_features_report.md    - timing, palette-usage distribution, sample rows,
                                 and a flag list of images where the target-class
                                 mask was too small (fell back to full image)
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import KMeans
from transformers import SegformerImageProcessor, AutoModelForSemanticSegmentation

BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "images"
KEYWORD_CSV = BASE_DIR / "keyword.csv"
FEATURES_CSV = BASE_DIR / "color_features.csv"
DETAILED_CSV = BASE_DIR / "color_features_detailed.csv"
REPORT_PATH = BASE_DIR / "color_features_report.md"

MODEL_NAME = "mattmdjaga/segformer_b2_clothes"
N_DOMINANT = 5
MAX_PIXELS_FOR_KMEANS = 20000
MIN_MASK_PIXELS = 300  # below this, treat segmentation as failed for this image

# Segformer id2label: 0 Background,1 Hat,2 Hair,3 Sunglasses,4 Upper-clothes,
# 5 Skirt,6 Pants,7 Dress,8 Belt,9 Left-shoe,10 Right-shoe,11 Face,12 Left-leg,
# 13 Right-leg,14 Left-arm,15 Right-arm,16 Bag,17 Scarf
CATEGORY_CLASSES = {
    "W_BOTTOM_PANTS": {5, 6, 7},
    "W_BOTTOM_SKIRT": {5, 6, 7},
    "W_OUTER_CARDIGAN": {4, 7},
    "W_OUTER_COAT": {4, 7},
    "W_OUTER_JACKET": {4, 7},
    "W_TOP_KNIT": {4, 7},
    "W_TOP_BLOUSE": {4, 7},
    "W_TOP_SHIRT": {4, 7},
    "W_TOP_T-SHIRT": {4, 7},
    "W_TOP_VEST": {4, 7},
    "W_DRESS_DRESS": {4, 5, 7},
}

PALETTE = {
    "black": (0, 0, 0), "white": (255, 255, 255),
    "grey": (128, 128, 128), "charcoal": (54, 69, 79),
    "beige": (245, 245, 220), "ivory": (255, 255, 240),
    "tan": (210, 180, 140), "khaki": (195, 176, 145),
    "brown": (150, 75, 0), "olive": (128, 128, 0),
    "red": (255, 0, 0), "burgundy": (128, 0, 32),
    "pink": (255, 192, 203), "coral": (255, 127, 80),
    "magenta": (255, 0, 255), "purple": (128, 0, 128),
    "blue": (0, 0, 255), "navy": (0, 0, 128),
    "sky_blue": (135, 206, 235), "green": (0, 128, 0),
    "yellow": (255, 255, 0), "golden": (255, 215, 0),
    "mustard": (255, 219, 88), "orange": (255, 165, 0),
    "silvers": (192, 192, 192),
}
PALETTE_NAMES = list(PALETTE.keys())
PALETTE_RGB = np.array(list(PALETTE.values()), dtype=float)

RNG = np.random.default_rng(42)


def category_of(file_name):
    return re.sub(r" \(\d+\)$", "", file_name)


def nearest_palette_index(rgb):
    dists = np.linalg.norm(PALETTE_RGB - rgb, axis=1)
    return int(np.argmin(dists))


def segment_pred(img, processor, model):
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = torch.nn.functional.interpolate(
        logits, size=img.size[::-1], mode="bilinear", align_corners=False
    )
    return upsampled.argmax(dim=1)[0].numpy()


def target_pixels(img, pred, target_classes):
    mask = np.isin(pred, list(target_classes))
    mask_pixel_count = int(mask.sum())

    if mask_pixel_count < MIN_MASK_PIXELS:
        arr = np.asarray(img)
        pixels = arr.reshape(-1, 3).astype(float)
        used_fallback = True
    else:
        arr = np.asarray(img)
        pixels = arr[mask].astype(float)
        used_fallback = False

    if len(pixels) > MAX_PIXELS_FOR_KMEANS:
        idx = RNG.choice(len(pixels), MAX_PIXELS_FOR_KMEANS, replace=False)
        pixels = pixels[idx]

    return pixels, mask_pixel_count, used_fallback, mask


def save_mask_preview(img, mask, out_path):
    magenta = Image.new("RGB", img.size, (255, 0, 255))
    comp = Image.composite(img, magenta, Image.fromarray((mask * 255).astype(np.uint8)))
    comp.save(out_path)


def dominant_colors(pixels):
    km = KMeans(n_clusters=N_DOMINANT, n_init=5, random_state=42)
    labels = km.fit_predict(pixels)
    counts = np.bincount(labels, minlength=N_DOMINANT)
    order = np.argsort(-counts)
    centers = km.cluster_centers_[order]
    shares = counts[order] / counts.sum()
    return centers, shares


def main():
    df = pd.read_csv(KEYWORD_CSV)
    file_names = df["fileName"].tolist()

    print(f"Loading {MODEL_NAME}...")
    processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_NAME)
    model.eval()

    feature_rows = []
    detailed_rows = []
    failures = []
    flagged = []  # fell back to full image due to tiny/missing target mask
    unmapped_categories = set()
    preview_dir = BASE_DIR / "mask_previews"
    preview_dir.mkdir(exist_ok=True)

    t0 = time.time()
    for i, fname in enumerate(file_names):
        cat = category_of(fname)
        target_classes = CATEGORY_CLASSES.get(cat)
        if target_classes is None:
            unmapped_categories.add(cat)
            target_classes = {4, 5, 6, 7}  # any garment class, best-effort

        img_path = IMG_DIR / f"{fname}.jpg"
        try:
            img = Image.open(img_path).convert("RGB")
            pred = segment_pred(img, processor, model)
            pixels, mask_px, used_fallback, mask = target_pixels(img, pred, target_classes)
            centers, shares = dominant_colors(pixels)
        except Exception as e:
            failures.append((fname, str(e)))
            continue

        if used_fallback:
            flagged.append((fname, cat, mask_px))

        cat_dir = preview_dir / cat
        cat_dir.mkdir(exist_ok=True)
        save_mask_preview(img, mask, cat_dir / f"{fname}.png")

        feat_row = {"fileName": fname}
        det_row = {
            "fileName": fname, "category": cat,
            "mask_pixel_count": mask_px, "used_fallback": used_fallback,
        }
        for k in range(N_DOMINANT):
            r, g, b = centers[k]
            idx = nearest_palette_index(centers[k])
            feat_row[f"c{k+1}_r"] = round(r / 255, 4)
            feat_row[f"c{k+1}_g"] = round(g / 255, 4)
            feat_row[f"c{k+1}_b"] = round(b / 255, 4)
            feat_row[f"c{k+1}_palette_idx"] = round(idx / (len(PALETTE) - 1), 4)

            det_row[f"c{k+1}_palette_name"] = PALETTE_NAMES[idx]
            det_row[f"c{k+1}_rgb"] = f"({int(r)},{int(g)},{int(b)})"
            det_row[f"c{k+1}_pixel_share"] = round(float(shares[k]), 4)

        feature_rows.append(feat_row)
        detailed_rows.append(det_row)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(file_names) - (i + 1)) / rate
            print(f"  {i+1}/{len(file_names)} done ({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    total_time = time.time() - t0
    print(f"\nDone: {len(feature_rows)} succeeded, {len(failures)} failed. "
          f"Total time: {total_time:.1f}s")

    feat_df = pd.DataFrame(feature_rows)
    det_df = pd.DataFrame(detailed_rows)
    feat_df.to_csv(FEATURES_CSV, index=False)
    det_df.to_csv(DETAILED_CSV, index=False)

    top_color_counts = det_df["c1_palette_name"].value_counts()

    lines = []
    lines.append("# Color Feature Extraction Report (clothes-parsing segmentation)\n")
    lines.append(f"- Images processed: {len(feature_rows)} / {len(file_names)}")
    lines.append(f"- Failures: {len(failures)}")
    if failures:
        for fname, err in failures[:20]:
            lines.append(f"  - {fname}: {err}")
    if unmapped_categories:
        lines.append(f"- WARNING: categories with no class mapping (used best-effort fallback): {sorted(unmapped_categories)}")
    lines.append(f"- Total time: {total_time:.1f}s ({total_time/max(len(feature_rows),1)*1000:.0f} ms/image)")
    lines.append(f"- Palette size: {len(PALETTE)}")
    lines.append(f"- Median target-mask pixel count: {det_df['mask_pixel_count'].median():.0f}")
    lines.append(f"- Images flagged (mask < {MIN_MASK_PIXELS}px, fell back to full image): {len(flagged)}")
    if flagged:
        for fname, cat, px in flagged[:30]:
            lines.append(f"  - {fname} ({cat}): {px}px")
    lines.append("")
    lines.append("## Dominant-color (#1) usage across dataset")
    lines.append("")
    lines.append("| palette color | count | share |")
    lines.append("|---|---|---|")
    for name, count in top_color_counts.items():
        lines.append(f"| {name} | {count} | {count/len(det_df):.1%} |")
    lines.append("")
    lines.append("## Sample rows (first 5, detailed)")
    lines.append("")
    lines.append(det_df.head(5).to_markdown(index=False))
    lines.append("")
    lines.append(f"Numeric feature matrix saved to `{FEATURES_CSV.name}` "
                  f"({feat_df.shape[0]} rows x {feat_df.shape[1]-1} feature columns).")
    lines.append("")
    lines.append(f"Mask-preview image for every processed file (garment isolated, background "
                  f"replaced with magenta) saved to `{preview_dir.name}/<category>/<fileName>.png` "
                  f"for visual QC — browse by category folder to spot which ones need a re-run.")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
