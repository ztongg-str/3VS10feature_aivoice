# Feature analysis — initial results

## Dataset checks
- Total recordings: 100
- Human recordings: 50
- AI recordings: 50
- Missing values across the 14 requested features: 0
- Duplicate filenames: 0

## Highest single-feature AUCs
| Feature              |    AUC | AI_Direction                 |   Sensitivity_at_threshold |   Specificity_at_threshold |   P_Value_BH_14 |   Cliffs_Delta_AI_vs_Human |
|:---------------------|-------:|:-----------------------------|---------------------------:|---------------------------:|----------------:|---------------------------:|
| lfcc1_std            | 0.9684 | AI tends higher (AI ≥ Human) |                       0.98 |                       0.86 |     9.90513e-15 |                     0.9368 |
| lfcc2_mean           | 0.9508 | AI tends lower (AI ≤ Human)  |                       0.84 |                       0.94 |     5.67526e-14 |                    -0.9016 |
| mfcc6_std            | 0.9356 | AI tends higher (AI ≥ Human) |                       0.88 |                       0.88 |     2.89033e-13 |                     0.8712 |
| spec_bandwidth_mean  | 0.8148 | AI tends higher (AI ≥ Human) |                       0.9  |                       0.64 |     1.68213e-07 |                     0.6296 |
| syllable_rate        | 0.8146 | AI tends higher (AI ≥ Human) |                       0.66 |                       0.86 |     1.68213e-07 |                     0.6292 |
| pause_mean           | 0.7852 | AI tends higher (AI ≥ Human) |                       0.98 |                       0.5  |     1.92382e-06 |                     0.5704 |
| pause_max            | 0.772  | AI tends higher (AI ≥ Human) |                       0.86 |                       0.58 |     5.051e-06   |                     0.544  |
| silence_speech_ratio | 0.764  | AI tends higher (AI ≥ Human) |                       0.96 |                       0.52 |     8.86258e-06 |                     0.528  |
| spec_centroid_mean   | 0.7552 | AI tends higher (AI ≥ Human) |                       0.86 |                       0.62 |     1.72464e-05 |                     0.5104 |
| f0_std               | 0.6672 | AI tends higher (AI ≥ Human) |                       0.8  |                       0.52 |     0.00559986  |                     0.3344 |
| hnr_mean             | 0.5932 | AI tends lower (AI ≤ Human)  |                       0.5  |                       0.74 |     0.138697    |                    -0.1864 |
| jitter_local         | 0.5692 | AI tends higher (AI ≥ Human) |                       0.76 |                       0.46 |     0.255328    |                     0.1384 |
| f0_range             | 0.5688 | AI tends higher (AI ≥ Human) |                       0.98 |                       0.24 |     0.255328    |                     0.1376 |
| shimmer_local        | 0.5608 | AI tends lower (AI ≤ Human)  |                       0.58 |                       0.56 |     0.296294    |                    -0.1216 |

## Interpretation cautions
1. These are single-feature, in-sample results on the supplied 100-recording dataset.
2. The best thresholds were selected on these same recordings using Youden's J. Do not present them as validated deployment thresholds.
3. The dataset has 50 Human and 50 AI recordings. Filename patterns suggest the AI recordings are Gemini-labelled; confirm the exact generation setup and whether Human/AI recordings use matched scripts, speakers, recording conditions, and duration.
4. A random row split may leak speaker or prompt characteristics. Prefer a speaker-disjoint and, where relevant, prompt-disjoint test split.
5. The 14 p-values are accompanied by Benjamini-Hochberg adjusted p-values (`P_Value_BH_14`).
6. An AUC near 0.5 means little standalone separation; it does not prove the feature is useless in a multivariate model.
