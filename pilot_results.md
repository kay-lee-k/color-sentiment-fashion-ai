# Fashion-CLIP Pilot Test Results

- Model: `patrickjohncyh/fashion-clip`
- Model load time: 4.1s
- Inference time for 12 images: 0.12s
- Embedding shape: (12, 512)

## Sanity check: within-category vs cross-category cosine similarity
- Avg similarity, same category: **0.7181**
- Avg similarity, different category: **0.6075**
- Verdict: **PASS (same-category items cluster tighter, as expected)**

## Full cosine similarity matrix

| file | W_TOP_KNIT (90) | W_TOP_KNIT (37) | W_TOP_KNIT (80) | W_TOP_KNIT (95) | W_OUTER_COAT (39) | W_OUTER_COAT (103) | W_OUTER_COAT (20) | W_OUTER_COAT (5) | W_DRESS_DRESS (66) | W_DRESS_DRESS (56) | W_DRESS_DRESS (44) | W_DRESS_DRESS (65) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W_TOP_KNIT (90) | 1.00 | 0.66 | 0.80 | 0.70 | 0.64 | 0.62 | 0.60 | 0.55 | 0.73 | 0.58 | 0.60 | 0.60 |
| W_TOP_KNIT (37) | 0.66 | 1.00 | 0.72 | 0.63 | 0.72 | 0.71 | 0.71 | 0.70 | 0.64 | 0.58 | 0.62 | 0.57 |
| W_TOP_KNIT (80) | 0.80 | 0.72 | 1.00 | 0.75 | 0.64 | 0.65 | 0.62 | 0.61 | 0.67 | 0.61 | 0.63 | 0.62 |
| W_TOP_KNIT (95) | 0.70 | 0.63 | 0.75 | 1.00 | 0.55 | 0.56 | 0.51 | 0.53 | 0.65 | 0.61 | 0.68 | 0.69 |
| W_OUTER_COAT (39) | 0.64 | 0.72 | 0.64 | 0.55 | 1.00 | 0.74 | 0.76 | 0.78 | 0.64 | 0.50 | 0.60 | 0.55 |
| W_OUTER_COAT (103) | 0.62 | 0.71 | 0.65 | 0.56 | 0.74 | 1.00 | 0.85 | 0.82 | 0.59 | 0.59 | 0.64 | 0.56 |
| W_OUTER_COAT (20) | 0.60 | 0.71 | 0.62 | 0.51 | 0.76 | 0.85 | 1.00 | 0.89 | 0.59 | 0.54 | 0.63 | 0.51 |
| W_OUTER_COAT (5) | 0.55 | 0.70 | 0.61 | 0.53 | 0.78 | 0.82 | 0.89 | 1.00 | 0.59 | 0.53 | 0.62 | 0.50 |
| W_DRESS_DRESS (66) | 0.73 | 0.64 | 0.67 | 0.65 | 0.64 | 0.59 | 0.59 | 0.59 | 1.00 | 0.70 | 0.62 | 0.57 |
| W_DRESS_DRESS (56) | 0.58 | 0.58 | 0.61 | 0.61 | 0.50 | 0.59 | 0.54 | 0.53 | 0.70 | 1.00 | 0.70 | 0.54 |
| W_DRESS_DRESS (44) | 0.60 | 0.62 | 0.63 | 0.68 | 0.60 | 0.64 | 0.63 | 0.62 | 0.62 | 0.70 | 1.00 | 0.68 |
| W_DRESS_DRESS (65) | 0.60 | 0.57 | 0.62 | 0.69 | 0.55 | 0.56 | 0.51 | 0.50 | 0.57 | 0.54 | 0.68 | 1.00 |

Raw embeddings saved to `pilot_embeddings.csv`.