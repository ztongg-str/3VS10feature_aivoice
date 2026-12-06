# 3 cepstral features vs 10 features: accuracy comparison

Date: 2026-12-06 · All numbers come from `compare_3_vs_10.py` (log: `outputs/run_log.txt`).

**Answer.** A majority vote of just the 3 cepstral features (`lfcc1_std`, `lfcc2_mean`, `mfcc6_std`) beats the vote of all 10 features. On unseen speakers, balanced accuracy is **0.94 vs 0.87**, and false alarms on human clips fall from 50 to 28 (out of 250 human test decisions).

## What was compared

| Model | Features | Rule to call a clip AI |
|---|---|---|
| 3-feature vote | lfcc1_std, lfcc2_mean, mfcc6_std | at least 2 of 3 rules say AI |
| 10-feature vote | the 3 above + spec_bandwidth_mean, syllable_rate, pause_mean, pause_max, silence_speech_ratio, spec_centroid_mean, f0_std | at least 6 of 10 rules say AI (a 5–5 tie = Human) |

Both models are built the same way, using the code in `../improved_model/common.py`:
- one Youden-J threshold rule per feature, with the direction taken from the AUC;
- raw feature values, with no pause-zero fix and no correlation pruning.

The feature list is the only difference between them.

Two evaluations:
- **In-sample:** train and test on all 100 clips. This number is optimistic.
- **Unseen speakers:** hold out 1 whole human speaker and 1 whole AI voice, train on the other 7, and test on the 2 held out. This is done for all 4 × 5 = 20 pairs, and every test decision is pooled (450 decisions: each human clip is tested 5 times, each AI clip 4 times).

## Results

![Metrics](outputs/fig1_metrics_3_vs_10.png)

| Model | Evaluation | Acc | Bal. acc | Sens (AI) | Spec (Human) | Precision | F1 | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 features | In-sample | 0.93 | 0.93 | 0.96 | 0.90 | 0.91 | 0.93 | 48 | 45 | 5 | 2 |
| 3 features | In-sample | 0.98 | 0.98 | 1.00 | 0.96 | 0.96 | 0.98 | 50 | 48 | 2 | 0 |
| 10 features | Unseen speakers | 0.86 | 0.87 | 0.94 | 0.80 | 0.79 | 0.86 | 189 | 200 | 50 | 11 |
| **3 features** | **Unseen speakers** | **0.93** | **0.94** | **0.99** | **0.89** | **0.88** | **0.93** | **198** | **222** | **28** | **2** |

On unseen speakers, the 3-feature vote has fewer false alarms (28 vs 50) and fewer misses (2 vs 11).

Per-split balanced accuracy:

| Model | Min | Median | Max |
|---|---|---|---|
| 3 features | 0.75 | 1.00 | 1.00 |
| 10 features | 0.65 | 0.85 | 1.00 |

### Per split

![Per split](outputs/fig3_per_split_3_vs_10.png)

Across the 20 splits, the 3-feature vote is better in 12, equal in 7 and worse in 1 (meng + V1: 0.75 vs 0.80). The median gain is +0.05. A Wilcoxon signed-rank test gives p = 0.003, but treat that p-value as indicative only, because the splits share speakers and are not independent.

### Per unseen speaker

![Per speaker](outputs/fig2_per_speaker_3_vs_10.png)

- **limhak** gains the most (0.64 → 0.94). The 10-feature vote's pause rules called limhak's normal pauses "AI"; the cepstral features don't use pauses.
- **gemini_V2** improves from 0.82 to 0.97, and **devit** and **gemini_V1** reach 1.00.
- **meng** stays near chance for both models (0.50 vs 0.52). On all three cepstral features, meng's median sits between the other humans and the AI voices (for example `lfcc1_std` 70.5, where tong is 49.7, devit 51.7 and the AI voices 81–91). So meng's clips are hard for these rules whatever features are added.

`outputs/clips_where_models_differ.csv` lists the 19 clips whose correct-rate changes between the models. The 3-feature vote does better on 16 of them and worse on 3; it is worse on one AI clip (gemini_V3_19) and two human clips (19_real_Limhak, 23_real_meng).

## Why fewer features do better

- The 7 extra features are individually weaker on unseen speakers (single-feature balanced accuracy 0.56–0.74, against 0.83–0.89 for the cepstral three).
- In a majority vote, every rule gets an equal say. So 7 weaker rules can outvote 3 strong ones.
- Three of the extra rules (`pause_mean`, `pause_max`, `silence_speech_ratio`) share the zero-pause problem. Most of devit's clips have no detected pause, so these rules partly learn speaker identity, and they tend to vote together.

## Caveats

- There are only 4 human speakers, and one generator (Gemini, 5 voices). Neither model has been tested on other TTS systems.
- The 3 features were chosen because they had the top AUCs on these same 100 clips (step 1). That choice used every speaker, so the unseen-speaker result for the 3-feature model is slightly optimistic.
- These numbers match the earlier `improved_model` run: its sensitivity check S2 and the "Previous (10-rule vote)" row in `../improved_model/outputs/exp4_model_comparison.csv` give the same results.

## Files

| File | Contents |
|---|---|
| `compare_3_vs_10.py` | The script; run with `..\.venv\Scripts\python.exe compare_3_vs_10.py` |
| `outputs/comparison_summary.csv` | All metrics for both models and both evaluations |
| `outputs/per_split_paired.csv` | Accuracy and balanced accuracy per split, side by side |
| `outputs/per_speaker_accuracy.csv` | Accuracy per held-out speaker |
| `outputs/clips_where_models_differ.csv` | The 19 clips where the models differ |
| `outputs/confusion_3_features.png`, `outputs/confusion_10_features.png` | Confusion matrices for unseen speakers |
| `outputs/fig1–fig3_*.png` | The figures above |
| `outputs/run_log.txt` | Run log, including the `features.csv` hash before and after (unchanged) |
