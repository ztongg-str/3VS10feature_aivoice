# Final results – all 14 features (Human vs AI)

Data: 100 recordings (50 Human, 50 AI). Each feature has a box plot (`boxplot_<feature>.png`), a ROC curve and AUC (`roc_<feature>.png`), and a Mann-Whitney U test with Cliff's δ as the effect size.

- **ROC threshold**: chosen from the ROC curve by maximising Youden's J (sensitivity + specificity − 1).
- **Median-midpoint threshold**: halfway between the Human and AI medians, shown for comparison.
- **Bal. acc**: balanced accuracy, the average of sensitivity and specificity at that threshold.
- **BH p**: p-value adjusted for testing 14 features (Benjamini-Hochberg).
- **Decision rule**: AUC ≥ 0.75 → Keep. AUC below that but still significant → Borderline. Close to 0.5 and not significant → Reconsider.

| # | Feature | AUC | Direction | ROC threshold | Bal. acc (ROC) | Median-midpoint threshold | Bal. acc (midpoint) | U | p-value | BH p | Cliff's δ | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lfcc1_std | 0.9684 | AI higher | 74.07 | 0.92 | 69.19 | 0.89 | 2421.0 | 7.08e-16 | 9.91e-15 | +0.937 | Keep |
| 2 | lfcc2_mean | 0.9508 | AI lower | 53.74 | 0.89 | 59.62 | 0.87 | 123.0 | 8.11e-15 | 5.68e-14 | -0.902 | Keep |
| 3 | mfcc6_std | 0.9356 | AI higher | 17.09 | 0.88 | 16.56 | 0.87 | 2339.0 | 6.19e-14 | 2.89e-13 | +0.871 | Keep |
| 4 | spec_bandwidth_mean | 0.8148 | AI higher | 1476 | 0.77 | 1494 | 0.76 | 2037.0 | 5.89e-08 | 1.68e-07 | +0.630 | Keep |
| 5 | syllable_rate | 0.8146 | AI higher | 4.53 | 0.76 | 4.386 | 0.71 | 2036.5 | 6.01e-08 | 1.68e-07 | +0.629 | Keep |
| 6 | pause_mean | 0.7852 | AI higher | 0.256 | 0.74 | 0.3128 | 0.66 | 1963.0 | 8.24e-07 | 1.92e-06 | +0.570 | Keep |
| 7 | pause_max | 0.7720 | AI higher | 0.384 | 0.72 | 0.408 | 0.70 | 1930.0 | 2.53e-06 | 5.05e-06 | +0.544 | Keep |
| 8 | silence_speech_ratio | 0.7640 | AI higher | 0.06084 | 0.74 | 0.1004 | 0.70 | 1910.0 | 5.06e-06 | 8.86e-06 | +0.528 | Keep |
| 9 | spec_centroid_mean | 0.7552 | AI higher | 1422 | 0.74 | 1464 | 0.69 | 1888.0 | 1.11e-05 | 1.72e-05 | +0.510 | Keep |
| 10 | f0_std | 0.6672 | AI higher | 33.31 | 0.66 | 36.06 | 0.63 | 1668.0 | 4.00e-03 | 5.60e-03 | +0.334 | Borderline – keep only for combination |
| 11 | hnr_mean | 0.5932 | AI lower | 12.35 | 0.62 | 13 | 0.59 | 1017.0 | 1.09e-01 | 1.39e-01 | -0.186 | Reconsider (close to 0.5, not significant) |
| 12 | jitter_local | 0.5692 | AI higher | 0.02154 | 0.61 | 0.0234 | 0.57 | 1423.0 | 2.34e-01 | 2.55e-01 | +0.138 | Reconsider (close to 0.5, not significant) |
| 13 | f0_range | 0.5688 | AI higher | 166.3 | 0.61 | 307.3 | 0.56 | 1422.0 | 2.37e-01 | 2.55e-01 | +0.138 | Reconsider (close to 0.5, not significant) |
| 14 | shimmer_local | 0.5608 | AI lower | 0.09347 | 0.57 | 0.09363 | 0.57 | 1098.0 | 2.96e-01 | 2.96e-01 | -0.122 | Reconsider (close to 0.5, not significant) |

## Summary

- **Keep (9 features, AUC ≥ 0.75):** lfcc1_std, lfcc2_mean, mfcc6_std, spec_bandwidth_mean, syllable_rate, pause_mean, pause_max, silence_speech_ratio, spec_centroid_mean. All are significant after correction, with large effects (|δ| > 0.47).
- **Borderline (1):** f0_std (AUC 0.667, medium effect). It is significant but too weak on its own. Keep it only as a possible extra input in a combined model.
- **Reconsider (4):** hnr_mean, jitter_local, f0_range, shimmer_local. Their AUC is 0.56–0.59, close to a coin flip, and they are not significant (BH p > 0.13). A low single-feature AUC does not prove a feature is useless in combination, but none of them separates Human from AI here.
- **ROC threshold vs median midpoint:** the ROC threshold gave equal or higher balanced accuracy for all 14 features. The gain is largest for pause_mean (0.74 vs 0.66) and syllable_rate (0.76 vs 0.71). For skewed features like the pause features, the midpoint between medians is a poor cut-off.

## Caution

The thresholds were chosen on the same 100 recordings, so they are exploratory. Validate them on a separate test set with different speakers before claiming detection performance.
