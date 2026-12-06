# Human vs AI voice detection: speaker-independent re-evaluation and improved model

Date: 2026-12-05 · All numbers below were produced by the scripts in this folder (`run_all.py`) and are recorded in `logs/experiment_log.txt`.

**How to read this report.**
- **[RESULT]** marks a measured outcome from running the code.
- **[RECOMMENDATION]** marks advice or an untested idea.
- **[EXPLORATORY]** marks a number from a sensitivity check. These checks were *not* used to choose the model.

**Data safety.** `features.csv` was only read, never written. Its SHA-256 hash (`a6a754f9…0721e`) was logged before and after every run, and every run reports `UNCHANGED`. The original code (`feature_analysis.py`) and all earlier result files were not touched. Everything new is inside `improved_model/`.

**Terms used throughout.**
- *Positive class* = **AI**.
- TP = AI correctly called AI.
- TN = Human correctly called Human.
- FP = Human wrongly called AI (a false alarm).
- FN = AI wrongly called Human (a miss).

---

## 1. Speaker-based testing: method and results

### Method (in simple terms)
The dataset has no speaker column, so the speaker is read from the file name. That gives 4 human speakers (devit 20 clips, limhak 10, meng 10, tong 10) and 5 AI voices (Gemini V1 9 clips, V2 10, V3 11, V4 10, V5 10).

For one test, we remove **one whole human speaker and one whole AI voice** from the training data. We train on the other 7 speakers and test only on the 2 removed speakers. No recording from a test speaker is ever seen in training, and the code `assert`s this for every split.

Choosing just one pair would make the result depend on luck: tong is easy and meng is hard. So we ran **every possible pair: 4 × 5 = 20 splits.** Each row of the table below is exactly the test you asked for. The "pooled" numbers add up every test decision from all 20 splits, which is 450 decisions. Each human clip is tested 5 times (once per AI voice) and each AI clip 4 times.

The thresholds, rule directions, and (for the updated model) the feature selection are all learned **inside each split from the training speakers only**.

### Previous model under this test [RESULT]
The previous model uses 10 one-feature threshold rules (Youden's J) combined by majority vote. Its features are the 14 step-1 features minus HNR, jitter, F0 range and shimmer.

| Setting | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| In-sample (trained and tested on all 100 clips) | 48 | 45 | 5 | 2 | 0.930 | 0.906 | 0.960 | 0.932 |
| **Speaker-independent (20 splits, pooled)** | **189** | **200** | **50** | **11** | **0.864** | **0.791** | **0.945** | **0.861** |

- The in-sample figure reproduces the earlier documented result exactly (TP 48 / TN 45 / FP 5 / FN 2), which confirms the re-implementation is faithful.
- On unseen speakers, accuracy falls from 0.93 to 0.86 and precision from 0.91 to 0.79. Part of the in-sample score came from memorising the training speakers.
- The main failure is **false alarms on unseen human speakers**: meng is classified correctly only 52% of the time, limhak 64%.
- Per-split balanced accuracy ranges from 0.65 to 1.00 (median 0.85).

### All 20 splits (previous vs updated model) [RESULT]
Cells give TP/TN/FP/FN and accuracy. "#feat" is the number of features the updated model kept in that split.

| Held-out human | Held-out AI | n train | n test | Previous TP/TN/FP/FN | Prev. acc | Updated TP/TN/FP/FN | Upd. acc | #feat |
|---|---|---|---|---|---|---|---|---|
| devit | gemini_V1 | 71 | 29 | 6/20/0/3 | 0.90 | 6/20/0/3 | 0.90 | 9 |
| devit | gemini_V2 | 70 | 30 | 8/19/1/2 | 0.90 | 8/20/0/2 | 0.93 | 9 |
| devit | gemini_V3 | 69 | 31 | 10/18/2/1 | 0.90 | 11/18/2/0 | 0.94 | 9 |
| devit | gemini_V4 | 70 | 30 | 10/18/2/0 | 0.93 | 10/17/3/0 | 0.90 | 10 |
| devit | gemini_V5 | 70 | 30 | 10/17/3/0 | 0.90 | 9/20/0/1 | 0.97 | 9 |
| limhak | gemini_V1 | 81 | 19 | 9/7/3/0 | 0.84 | 7/8/2/2 | 0.79 | 7 |
| limhak | gemini_V2 | 80 | 20 | 8/9/1/2 | 0.85 | 8/10/0/2 | 0.90 | 9 |
| limhak | gemini_V3 | 79 | 21 | 11/3/7/0 | 0.67 | 11/7/3/0 | 0.86 | 8 |
| limhak | gemini_V4 | 80 | 20 | 10/6/4/0 | 0.80 | 10/10/0/0 | 1.00 | 8 |
| limhak | gemini_V5 | 80 | 20 | 10/7/3/0 | 0.85 | 9/10/0/1 | 0.95 | 8 |
| meng | gemini_V1 | 81 | 19 | 9/6/4/0 | 0.79 | 6/9/1/3 | 0.79 | 8 |
| meng | gemini_V2 | 80 | 20 | 9/6/4/1 | 0.75 | 8/8/2/2 | 0.80 | 9 |
| meng | gemini_V3 | 79 | 21 | 11/4/6/0 | 0.71 | 11/8/2/0 | 0.90 | 8 |
| meng | gemini_V4 | 80 | 20 | 10/5/5/0 | 0.75 | 10/8/2/0 | 0.90 | 9 |
| meng | gemini_V5 | 80 | 20 | 10/5/5/0 | 0.75 | 10/8/2/0 | 0.90 | 9 |
| tong | gemini_V1 | 81 | 19 | 9/10/0/0 | 1.00 | 7/10/0/2 | 0.89 | 8 |
| tong | gemini_V2 | 80 | 20 | 8/10/0/2 | 0.90 | 8/10/0/2 | 0.90 | 9 |
| tong | gemini_V3 | 79 | 21 | 11/10/0/0 | 1.00 | 11/10/0/0 | 1.00 | 8 |
| tong | gemini_V4 | 80 | 20 | 10/10/0/0 | 1.00 | 10/10/0/0 | 1.00 | 8 |
| tong | gemini_V5 | 80 | 20 | 10/10/0/0 | 1.00 | 10/10/0/0 | 1.00 | 8 |

Code: `exp1_speaker_holdout.py` (previous model) and `exp4_updated_model.py` (updated model). The CSVs are `outputs/exp1_previous_model_folds.csv` and `outputs/exp4_updated_model_folds.csv`.

---

## 2. Investigation of `pause_mean = 0`

Code: `exp2_pause_zero_investigation.py`. Figure: `outputs/exp2_pause_zero_evidence.png`.

### What we found [RESULT]
1. **19 clips have `pause_mean = 0`. All 19 are human, and none are AI.** By speaker: devit 15 of 20, limhak 3 of 10, tong 1 of 10, meng 0 of 10.
2. They are **exactly** the clips with `n_pauses = 0`. On those same rows `pause_max = 0` and `silence_speech_ratio = 0`. So the zero does not mean "pauses lasting 0 seconds". It means **"the detector found no pause at all"**, and the code then stored the average of an empty list as 0.
3. **The arithmetic is otherwise correct.** For clips with pauses, `silence_speech_ratio` agrees with `pause_mean × n_pauses / (duration − total pause)` (r = 0.9997). Pause lengths are whole multiples of 32 ms, and the shortest is 0.16 s. So the detector uses 32 ms frames and a 0.16 s minimum pause.
4. **Clip length does not explain the zeros.** The median duration is 10.6 s for zero-pause clips vs 12.4 s for the others (p = 0.72).
5. **Loudness dynamics do explain them.** Zero-pause human clips have much smaller loudness swings: `mfcc1_std` median 77 vs 95 (p < 0.0001) and `lfcc1_std` 50 vs 64 (p = 0.0003). In other words, their quiet parts are not much quieter than their speech.
6. **Several zero-pause clips came through a different recording or export path.** 12 human clips have durations that are not multiples of 32 ms, while every AI clip is aligned. Devit 36–39 also have a very low spectral centroid (~800–900 Hz vs ~1,500 Hz for devit 31–35). That points to a different microphone, codec or session.
7. **Direct audio test.** Only tong's 10 original WAV files exist on this machine; the extraction code and the other speakers' audio were not found. We rebuilt a standard detector that trims the start and end, then counts silent gaps of at least 0.16 s, where "silent" means a frame more than *X* dB below the loudest frame.
   - At **30 dB**, the trimmed durations match the CSV durations within a median of **0.056 s**. This strongly suggests the original pipeline used a ~30 dB relative-to-peak threshold.
   - **tong 10** (CSV: 0 pauses) has a noise floor only **29 dB** below its peak. The other nine tong clips sit 34–40 dB below. So at 30 dB **no frame of tong 10 ever counts as silent**, and the detector reports 0 pauses. At 25 dB, the same clip shows **4 pauses**. The pauses are audible in the recording; the detector simply cannot see them above the background noise.

### Conclusion: genuine or error?
**The zeros are mainly a measurement artifact, not genuine "no pause" speech.**
- **Cause 1 (detector setting).** The silence threshold is relative to the loudest frame (~30 dB). Recordings with a higher background-noise floor, or with gain compression or noise suppression, never drop that far below peak, so no pause can be detected. This is confirmed on tong 10 and is consistent with the reduced loudness dynamics of all 19 clips.
- **Cause 2 (coding choice).** When no pause is found, the code writes 0 for the mean, maximum and ratio instead of "missing". This mixes "unknown" with a real number.
- **Caveat.** Only tong 10 could be checked directly. For devit and limhak the conclusion rests on the statistical signature (low loudness dynamics, different recording path). It is strong evidence, but it should be confirmed on their audio.

**Why this matters.** Because the zeros only occur for some humans, the pause features partly learn *"does this recording have a high noise floor / come from devit's session?"* rather than *"does this voice pause like a human?"*. That is a recording-condition shortcut, and it does not carry over to new speakers.

### Recommended solution [RECOMMENDATION]
1. **Short term (done in the updated model, without editing the CSV).** When `n_pauses = 0`, treat `pause_mean`, `pause_max` and `silence_speech_ratio` as **missing**: the pause rules abstain on those clips. The stored values were not changed.
2. **Proper fix (needs the extraction code and audio).**
   - Re-extract pauses with a threshold relative to each clip's **noise floor**, e.g. silence = below (10th-percentile frame level + 6–10 dB). A real voice-activity detector (e.g. WebRTC VAD or Silero VAD) is another option.
   - Store `NaN` plus a `pause_detected` flag instead of 0.
   - Spot-check pauses by ear on devit 36–50 and limhak 14/15/20.
3. Record the detector settings (frame size, threshold, minimum pause length) with the CSV.

---

## 3. Correlation matrix and redundant features

Code: `exp3_correlation_selection.py`.
- `outputs/exp3_corr_all_features.png`: all 101 numeric columns, descriptive only.
- `outputs/exp3_corr_candidates.png`: the 10 candidate features.

We use **Spearman correlation**. It works on ranks, so it is not distorted by the skewed, tied pause values.

### All extracted columns (descriptive) [RESULT]
12 pairs reach |r| ≥ 0.85. They fall into three groups:
- **Spectral shape:** spec_centroid_mean ↔ spec_rolloff_mean 0.97, mfcc2_mean ↔ spec_centroid_mean −0.95, mfcc2_mean ↔ spec_rolloff_mean −0.94, spec_rolloff_mean ↔ spec_bandwidth_mean 0.92, spec_centroid_mean ↔ spec_bandwidth_mean 0.89, mfcc2_mean ↔ spec_bandwidth_mean −0.89, **lfcc2_mean ↔ spec_bandwidth_mean −0.86**, spec_centroid_std ↔ spec_rolloff_std 0.92.
- **Pauses:** pause_mean ↔ pause_max 0.91, n_pauses ↔ silence_speech_ratio 0.87, pause_max ↔ silence_speech_ratio 0.85.
- **Overall loudness variation:** mfcc1_std ↔ lfcc1_std 0.90.

### The 10 candidate features [RESULT]
The candidates are the 14 step-1 features minus HNR, jitter, F0 range and shimmer. In this table, pause zeros with `n_pauses = 0` are treated as missing.

| Pair | Spearman r (zeros as missing) | r (raw, zeros kept) | Redundant (≥ 0.85)? |
|---|---|---|---|
| spec_bandwidth_mean ↔ spec_centroid_mean | +0.891 | +0.891 | **Yes** |
| lfcc2_mean ↔ spec_bandwidth_mean | −0.857 | −0.857 | **Yes** |
| pause_mean ↔ pause_max | +0.837 | +0.913 | Borderline. Only above 0.85 because of the shared artificial zeros |
| pause_max ↔ silence_speech_ratio | +0.723 | +0.852 | Same as above |
| lfcc2_mean ↔ spec_centroid_mean | −0.708 | −0.708 | No |
| lfcc1_std ↔ lfcc2_mean | −0.700 | −0.700 | No |
| lfcc1_std ↔ mfcc6_std | +0.692 | +0.692 | No |

Note: the 19 artificial zeros make the pause features look more alike than they really are.

### Selection rule (fixed in advance; training data only)
1. Take each pair with |r| ≥ 0.85, starting with the strongest.
2. Drop the member of the pair with the lower **training** AUC.
3. lfcc1_std, lfcc2_mean and mfcc6_std are **never dropped**, as you instructed. If one of them is in a redundant pair, the other feature goes.
4. To prevent leakage, this is re-run inside each of the 20 splits on the training speakers only.

### Which features are removed and why [RESULT]
- **spec_centroid_mean: removed.** It is 0.89 correlated with spectral bandwidth and has the lower AUC (0.755 vs 0.815). The two measure almost the same thing: where the spectral energy sits.
- **spec_bandwidth_mean: removed.** It is −0.86 correlated with lfcc2_mean, which is a forced-keep feature. lfcc2_mean already carries the same spectral-shape information, with a higher AUC (0.951 vs 0.815). It is not removed for being useless: alone it has AUC 0.815.
- **pause_max: kept**, but flagged as borderline. With the artifact removed its correlation with pause_mean is 0.837, just under the threshold. In 3 of 20 training splits it crossed 0.85 and was dropped. In another 4 splits pause_mean was dropped instead.
- **Selection stability across the 20 training-only selections:** lfcc1_std, lfcc2_mean, mfcc6_std, syllable_rate, silence_speech_ratio and f0_std were kept 100% of the time; pause_max 85%, pause_mean 80%, spec_bandwidth_mean 50%, spec_centroid_mean 35%.

**An important side-finding [RESULT].** With the artificial zeros treated as missing, the pause features' own AUC on all clips falls from 0.76–0.79 (raw, zeros kept) to **0.62–0.66** (pause_mean 0.655, pause_max 0.632, silence_speech_ratio 0.619). Much of their apparent power came from the artifact.

---

## 4. Final selected features [RESULT]
This is the selection run on all 100 clips, which is the training set of a deployed model:

| # | Feature | Training AUC | Why kept |
|---|---|---|---|
| 1 | lfcc1_std | 0.968 | Forced keep (cepstral) |
| 2 | lfcc2_mean | 0.951 | Forced keep (cepstral). Also stands in for spectral bandwidth/centroid |
| 3 | mfcc6_std | 0.936 | Forced keep (cepstral) |
| 4 | syllable_rate | 0.815 | Not redundant (max |r| 0.53) |
| 5 | pause_mean | 0.655* | Not redundant once the artifact is removed. Abstains when no pause is detected |
| 6 | pause_max | 0.632* | Borderline redundant with pause_mean (0.84). Abstains when no pause is detected |
| 7 | silence_speech_ratio | 0.619* | Not redundant (max |r| 0.72). Abstains when no pause is detected |
| 8 | f0_std | 0.667 | Not redundant (max |r| 0.54). Weak alone |

\* AUC computed only on clips where a pause was detected.

- **Removed for redundancy:** spec_centroid_mean, spec_bandwidth_mean.
- **Excluded by your instruction:** hnr_mean, jitter_local, f0_range, shimmer_local.

---

## 5. Updated model performance [RESULT]
**Updated model** (fixed before looking at its test results):
- Per split, on training speakers only: pause zeros are treated as missing; correlation pruning; one Youden-threshold rule per kept feature.
- Majority vote. Rules with a missing value abstain. A tie counts as Human.

| Setting | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 | Specificity | Balanced acc. |
|---|---|---|---|---|---|---|---|---|---|---|
| **Updated, speaker-independent (20 splits, 450 decisions)** | **180** | **231** | **19** | **20** | **0.913** | **0.905** | **0.900** | **0.902** | 0.924 | 0.912 |
| Updated, in-sample (8 features, 100 clips) | 41 | 49 | 1 | 9 | 0.900 | 0.976 | 0.820 | 0.891 | 0.980 | 0.900 |

- Per-split balanced accuracy is **0.78–1.00 (median 0.90)**, compared with 0.65–1.00 (median 0.85) before. The worst case is clearly better.
- Accuracy per held-out speaker: devit 0.95, limhak 0.90, meng 0.82, tong 1.00, gemini V1 0.72, V2 0.80, V3 1.00, V4 1.00, V5 0.95.
- The in-sample and speaker-independent numbers are close (0.90 vs 0.91). That is what you want: the model is no longer gaining from memorising speakers. The pooled speaker-independent figure is slightly *higher* because it counts each devit clip 5 times, and devit is classified well.

---

## 6. New confusion matrix [RESULT]
Updated model, speaker-independent, pooled over all 20 splits (`outputs/exp4_confusion_updated.png`):

|  | Predicted Human | Predicted AI |
|---|---|---|
| **Actual Human** (250) | TN = 231 (92%) | FP = 19 (8%) |
| **Actual AI** (200) | FN = 20 (10%) | TP = 180 (90%) |

For comparison, the previous model on the same splits (`outputs/exp1_confusion_previous.png`): TN 200, FP 50, FN 11, TP 189.

---

## 7. Previous vs updated model [RESULT]
Both rows below use the same 20 unseen-speaker splits:

| Model | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| Previous (10 features, raw pause zeros) | 189 | 200 | 50 | 11 | 0.864 | 0.791 | 0.945 | 0.861 |
| **Updated (8 features, pause zeros = missing)** | **180** | **231** | **19** | **20** | **0.913** | **0.905** | **0.900** | **0.902** |
| Change | −9 | +31 | **−31** | +9 | +0.049 | +0.114 | −0.045 | +0.041 |

**What changed, in plain words:**
- **False alarms on real people fell from 50 to 19.** Unseen human speakers are now recognised much better: limhak 0.64 → 0.90, meng 0.52 → 0.82, devit 0.92 → 0.95, tong unchanged at 1.00.
- **The trade-off: misses of AI rose from 11 to 20,** mostly gemini_V1 (0.92 → 0.72) and some V5 (1.00 → 0.95). The old pause rules said "any detected pause looks AI", which caught more AI but also falsely flagged humans who pause normally.
- **Split by split:** the updated model is better in 11, the same in 6, and worse in 3 (devit+V4, limhak+V1, tong+V1).
- **Where the gain comes from [EXPLORATORY]:** pruning alone, with zeros kept, gives 0.880. Adding the missing-value fix gives 0.913. So most of the gain comes from fixing the pause-zero problem.
- **How confident can we be?** There are only 9 speakers, and the 450 decisions are not independent (each clip is re-used 4–5 times). A gain of about 5 accuracy points is encouraging but **not proof**. A new speaker could move these numbers substantially.

### Sensitivity checks [EXPLORATORY: not used to pick the model]
| Variant (same 20 splits) | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| S1 pruning only, pause zeros kept | 191 | 205 | 45 | 9 | 0.880 | 0.809 | 0.955 | 0.876 |
| S2 three cepstral features only (vote) | 198 | 222 | 28 | 2 | 0.933 | 0.876 | 0.990 | 0.930 |
| S3 lfcc1_std alone | 185 | 211 | 39 | 15 | 0.880 | 0.826 | 0.925 | 0.873 |
| S4 logistic regression on the updated features | 199 | 224 | 26 | 1 | 0.940 | 0.884 | 0.995 | 0.936 |
| S5 updated model without pause features | 178 | 209 | 41 | 22 | 0.860 | 0.813 | 0.890 | 0.850 |

S2 and S4 score higher than the updated model. They were tried *after* seeing results on these same 9 speakers, though, so picking one now would be tuning on the test set. Treat them as leads to confirm on new speakers (see section 8).

---

## 8. Recommendations for further improvement [RECOMMENDATION]
1. **Fix pause extraction at the source.** Use a noise-floor-relative threshold or a VAD, store `NaN` + `pause_detected` instead of 0, and log the detector settings. Then re-run `run_all.py`. Until then, treat all pause features as unreliable.
2. **Check for recording-channel shortcuts.** lfcc1_std (the strongest feature) is 0.90 correlated with mfcc1_std, which tracks loudness dynamics, the same property that drives the pause artifact. AI clips are clean digital audio, while human clips vary by device and session. Record a few human clips with the same device and processing as the AI audio (or pass the AI audio through the same microphone or codec) and confirm that the features still separate the classes.
3. **Get more speakers before trusting any single number.** Four human speakers is very few, and devit alone is 40% of the human data. Aim for 10+ human speakers and several TTS systems (not only Gemini), each with similar numbers of clips.
4. **Lock a final test set.** Keep 2–3 human speakers and 1–2 AI voices (ideally from another TTS system) that no one looks at until the end. Use it once to decide between the updated vote, the 3-cepstral vote (S2) and logistic regression (S4).
5. **Report a range, not one number.** Always show the per-split spread (currently 0.78–1.00 balanced accuracy) alongside the pooled figure.
6. **Fix the recording or export path for devit 36–50 and limhak 14/15/20** if possible: same sample rate, no extra processing. Otherwise mark them as a separate recording condition in the analysis.

---

## Reproducing everything
```powershell
cd D:\t\Desktop\feature_analysis_package\feature_analysis_output\improved_model
..\.venv\Scripts\python.exe run_all.py
# or one experiment at a time:
..\.venv\Scripts\python.exe exp1_speaker_holdout.py
..\.venv\Scripts\python.exe exp2_pause_zero_investigation.py  "C:\path\to\tong_wavs"   # audio part optional
..\.venv\Scripts\python.exe exp3_correlation_selection.py
..\.venv\Scripts\python.exe exp4_updated_model.py
```

| File | Purpose |
|---|---|
| `improved_model_analysis.ipynb` | **Everything in one notebook** (self-contained, same results; kernel: Python (member2 venv)) |
| `common.py` | Data loading, speaker parsing, rule/vote model, training-only feature selection, metrics, SHA-256 logging |
| `exp1_speaker_holdout.py` | Section 1: previous model, in-sample and 20 speaker-held-out splits |
| `exp2_pause_zero_investigation.py` | Section 2: pause-zero analysis (CSV + tong audio re-detection) |
| `exp3_correlation_selection.py` | Sections 3–4: correlation matrices, redundancy pruning, selection stability |
| `exp4_updated_model.py` | Sections 5–7: updated model, confusion matrix, comparison and sensitivity checks |
| `run_all.py` | Runs all four and draws `outputs/comparison_by_speaker.png` |
| `logs/experiment_log.txt` | Timestamped log of every run: parameters, per-split results, data hash checks |
| `WORK_LOG.md` | Human-readable log of what was done and decided, and why |
| `outputs/` | All CSVs and figures referenced above |
