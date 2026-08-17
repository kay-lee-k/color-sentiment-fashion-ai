# Fashion-CLIP Full Embedding Extraction Report

- Model: `patrickjohncyh/fashion-clip`
- Images embedded: 1169
- Extraction time: 14.5s (12 ms/image)
- Embedding shape: (1169, 512)

## Sanity check 1: category clustering (full dataset, not just pilot sample)
- Avg similarity, same category: **0.6975** (n=63,876 pairs)
- Avg similarity, different category: **0.6239** (n=618,820 pairs)

## Sanity check 2: does embedding similarity relate to SENTIMENT similarity?
This is the real test -- category clustering alone doesn't prove the embeddings
carry sentiment signal, only that they have some structure.

- Pearson r (embedding similarity vs. sentiment-label similarity): **0.2800** (p=0.00e+00, n=682,696 pairs)
- Verdict: POSITIVE SIGNAL: embedding similarity is meaningfully correlated with sentiment similarity -- images Fashion-CLIP considers visually similar do tend to get similar human sentiment ratings. This supports the core multi-modal hypothesis.

For reference, the baseline paper's color-only model achieved Pearson r=0.13 predicting sentiment scores directly (not a similarity-correlation, so not directly comparable in magnitude, but same order of signal to calibrate against).

Embeddings saved to `fashion_clip_embeddings.csv` (1169 rows x 512 columns).
Combined model-ready dataset saved to `combined_features.csv` (1169 rows x 554 columns: 22 sentiment labels + 20 color features + 512 embedding features).