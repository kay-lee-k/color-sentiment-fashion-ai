# SHAP Analysis Summary (grouped, exact via TreeExplainer)

- Groups: dominant_color_1, dominant_color_2, dominant_color_3, dominant_color_4, dominant_color_5, visual_style
- Test items explained: 234 (full test set, exact SHAP -- no sampling)

## Additivity check (base_value + sum(group SHAP) should equal model prediction)

| target | max reconstruction error |
|---|---|
| classic | 1.47e-14 |
| simple | 1.42e-14 |
| elegant | 2.04e-14 |
| demure | 1.42e-14 |
| calm | 1.42e-14 |
| dark | 1.07e-14 |
| hard | 1.78e-15 |
| premium | 5.33e-15 |
| life | 1.24e-14 |
| normal | 1.42e-14 |
| mannish | 4.44e-15 |

## Global importance (mean |SHAP|), per target

| group | classic | simple | elegant | demure | calm | dark | hard | premium | life | normal | mannish |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dominant_color_1 | 0.014 | 0.000 | 0.006 | 0.012 | 0.007 | 2.323 | 0.025 | 0.008 | 0.000 | 0.000 | 0.007 |
| dominant_color_2 | 0.000 | 0.000 | 0.005 | 0.004 | 0.005 | 0.937 | 0.078 | 0.002 | 0.000 | 0.000 | 0.003 |
| dominant_color_3 | 0.000 | 0.000 | 0.008 | 0.007 | 0.001 | 0.209 | 0.007 | 0.000 | 0.000 | 0.000 | 0.003 |
| dominant_color_4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.006 | 0.027 | 0.007 | 0.002 | 0.003 | 0.010 | 0.001 |
| dominant_color_5 | 0.024 | 0.027 | 0.009 | 0.008 | 0.000 | 0.061 | 0.006 | 0.004 | 0.002 | 0.003 | 0.003 |
| visual_style | 1.356 | 1.093 | 0.647 | 1.492 | 1.489 | 0.655 | 0.500 | 0.611 | 0.882 | 1.054 | 0.660 |

## Top group per target

- **classic**: visual_style (1.356)
- **simple**: visual_style (1.093)
- **elegant**: visual_style (0.647)
- **demure**: visual_style (1.492)
- **calm**: visual_style (1.489)
- **dark**: dominant_color_1 (2.323)
- **hard**: visual_style (0.500)
- **premium**: visual_style (0.611)
- **life**: visual_style (0.882)
- **normal**: visual_style (1.054)
- **mannish**: visual_style (0.660)