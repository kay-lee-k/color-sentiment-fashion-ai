# Color Feature Extraction Report (clothes-parsing segmentation)

- Images processed: 1169 / 1169
- Failures: 0
- Total time: 1324.5s (1133 ms/image)
- Palette size: 25
- Median target-mask pixel count: 174490
- Images flagged (mask < 300px, fell back to full image): 1
  - W_BOTTOM_SKIRT (35) (W_BOTTOM_SKIRT): 252px

## Dominant-color (#1) usage across dataset

| palette color | count | share |
|---|---|---|
| black | 281 | 24.0% |
| silvers | 224 | 19.2% |
| charcoal | 180 | 15.4% |
| grey | 160 | 13.7% |
| khaki | 138 | 11.8% |
| beige | 81 | 6.9% |
| brown | 26 | 2.2% |
| burgundy | 20 | 1.7% |
| tan | 18 | 1.5% |
| pink | 15 | 1.3% |
| ivory | 11 | 0.9% |
| coral | 6 | 0.5% |
| sky_blue | 3 | 0.3% |
| olive | 2 | 0.2% |
| purple | 1 | 0.1% |
| navy | 1 | 0.1% |
| orange | 1 | 0.1% |
| green | 1 | 0.1% |

## Sample rows (first 5, detailed)

| fileName            | category       |   mask_pixel_count | used_fallback   | c1_palette_name   | c1_rgb        |   c1_pixel_share | c2_palette_name   | c2_rgb        |   c2_pixel_share | c3_palette_name   | c3_rgb        |   c3_pixel_share | c4_palette_name   | c4_rgb        |   c4_pixel_share | c5_palette_name   | c5_rgb        |   c5_pixel_share |
|:--------------------|:---------------|-------------------:|:----------------|:------------------|:--------------|-----------------:|:------------------|:--------------|-----------------:|:------------------|:--------------|-----------------:|:------------------|:--------------|-----------------:|:------------------|:--------------|-----------------:|
| W_BOTTOM_PANTS (1)  | W_BOTTOM_PANTS |              34609 | False           | black             | (18,18,23)    |           0.6534 | black             | (24,25,30)    |           0.3238 | charcoal          | (74,67,60)    |           0.0093 | grey              | (116,109,98)  |           0.0091 | grey              | (151,146,135) |           0.0044 |
| W_BOTTOM_PANTS (10) | W_BOTTOM_PANTS |             105965 | False           | charcoal          | (26,43,67)    |           0.3063 | charcoal          | (44,67,97)    |           0.2849 | charcoal          | (64,93,128)   |           0.2495 | grey              | (96,125,159)  |           0.1471 | silvers           | (185,185,187) |           0.0121 |
| W_BOTTOM_PANTS (11) | W_BOTTOM_PANTS |              79036 | False           | silvers           | (201,205,204) |           0.392  | silvers           | (191,195,193) |           0.2901 | beige             | (214,218,217) |           0.1983 | silvers           | (170,174,170) |           0.0837 | grey              | (136,140,139) |           0.0359 |
| W_BOTTOM_PANTS (12) | W_BOTTOM_PANTS |              68743 | False           | black             | (30,24,21)    |           0.504  | black             | (38,30,26)    |           0.3178 | charcoal          | (50,40,35)    |           0.1153 | black             | (13,9,7)      |           0.0408 | charcoal          | (73,62,56)    |           0.0221 |
| W_BOTTOM_PANTS (13) | W_BOTTOM_PANTS |             143463 | False           | beige             | (213,222,230) |           0.3857 | silvers           | (198,207,212) |           0.2681 | ivory             | (232,240,245) |           0.1989 | silvers           | (178,182,178) |           0.1189 | grey              | (132,123,108) |           0.0284 |

Numeric feature matrix saved to `color_features.csv` (1169 rows x 20 feature columns).

Mask-preview image for every processed file (garment isolated, background replaced with magenta) saved to `mask_previews/<category>/<fileName>.png` for visual QC — browse by category folder to spot which ones need a re-run.