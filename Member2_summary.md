### Member 2 – Acoustic Feature Analysis

I analyzed four acoustic features to investigate differences between Human and AI-generated speech.

The four features were:

1. Longest pause (`pause_max`)
2. Silence/speech ratio (`silence_speech_ratio`)
3. Syllable rate (`syllable_rate`)
4. Spectral bandwidth mean (`spec_bandwidth_mean`)

**Key findings:**

- Spectral bandwidth mean achieved an AUC of 0.8148.
- Syllable rate achieved an AUC of 0.8146.
- Longest pause achieved an AUC of 0.7720.
- Silence/speech ratio achieved an AUC of 0.7640.

| Feature | AUC | Threshold | U-statistic | p-value | Cliff's δ |
|---|---|---|---|---|---|
| Spectral bandwidth mean | 0.8148 | 1476.0 Hz | 2037.0 | 5.89 × 10⁻⁸ | 0.630 |
| Syllable rate | 0.8146 | 4.53 syll/s | 2036.5 | 6.01 × 10⁻⁸ | 0.629 |
| Longest pause | 0.7720 | 0.384 s | 1930.0 | 2.53 × 10⁻⁶ | 0.544 |
| Silence/speech ratio | 0.7640 | 0.061 | 1910.0 | 5.06 × 10⁻⁶ | 0.528 |

AI recordings had higher values than Human recordings on all four features. All four features showed statistically significant differences between Human and AI recordings in the current dataset, with large effect sizes (Cliff's δ > 0.47).

**Conclusion:**

Spectral bandwidth mean and syllable rate are the strongest individual features among my four assigned features. They are promising candidates for further investigation and combination with other acoustic features. The two pause features were weaker because 19 of the 50 Human recordings contained no detectable pause, and the remaining Human values overlapped with the AI range.

However, further testing on independent recordings is necessary to determine whether these features generalize to unseen synthetic voices.
