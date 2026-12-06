# Project context – Human vs AI speech feature analysis (handoff notes)

Paste this file into a new session to continue the work. Last updated 2026-12-04.

## 1. Project at a glance

- **Goal:** detect AI-generated (synthetic) speech vs genuine human speech using hand-crafted acoustic features and simple threshold rules.
- **Team report sections:** 1.1 devit · **1.2 tong (Member 2 – acoustic features, this work)** · 1.3 mengseang · 1.4 limhak.
- **Member 2's four features:** `pause_max`, `silence_speech_ratio`, `syllable_rate`, `spec_bandwidth_mean`.
- **Working folder:** `D:\t\Desktop\feature_analysis_package\feature_analysis_output\`
- **Environment:** Windows 11. `python` = Python 3.11.9. A global Jupyter kernel called `python3` points to Python 3.14 and takes priority, so register a named venv kernel (see section 8). No LibreOffice and no pandoc on the machine. Microsoft PowerPoint and Word are installed; PowerPoint COM was used to render slides to PNG.

## 2. Data (`features.csv`)

- 100 recordings × 103 columns: `file_name`, `label` (`human` / `ai`), plus F0, pause, syllable, jitter/shimmer/HNR, MFCC1–20 mean/std, LFCC, spectral features, `duration_sec`, `n_pauses`. No missing values.
- **No speaker column:** the speaker is read from the file name.
  - Human: `NN_real_<name>.wav` → `devit` 20 clips, `Limhak` 10, `meng` 10, `tong` 10 (50 total).
  - AI: `gemini_V<k>_NN.wav` → Gemini voices V1 9, V2 10, V3 11, V4 10, V5 10 (50 total). All AI clips appear to come from one generator (Gemini).
- No audio files and no feature-extraction code are in the package. Pause-detector settings are unknown.

## 3. Step 1 – single-feature analysis (14 features)

Script: `feature_analysis.py` (pandas, seaborn, scikit-learn, scipy). For each feature:
- a box plot (`boxplot_<f>.png`);
- a ROC curve with AUC, AI as the positive class (`roc_<f>.png`), and a Youden-J threshold;
- a two-sided Mann–Whitney U test (AI vs Human);
- Cliff's δ = 2U/(50·50) − 1 = 2·AUC − 1;
- BH-adjusted p-values across **14** features.

Decision rule: AUC ≥ 0.75 → Keep; significant but weaker → Borderline; near 0.5 and not significant → Reconsider.

| Feature | AUC | Direction | ROC threshold | Bal. acc ROC / midpoint | U | p | BH p | δ | Decision |
|---|---|---|---|---|---|---|---|---|---|
| lfcc1_std | 0.9684 | AI higher | 74.07 | 0.92 / 0.89 | 2421 | 7.08e-16 | 9.91e-15 | +0.937 | Keep |
| lfcc2_mean | 0.9508 | AI lower | 53.74 | 0.89 / 0.87 | 123 | 8.11e-15 | 5.68e-14 | −0.902 | Keep |
| mfcc6_std | 0.9356 | AI higher | 17.09 | 0.88 / 0.87 | 2339 | 6.19e-14 | 2.89e-13 | +0.871 | Keep |
| spec_bandwidth_mean | 0.8148 | AI higher | 1476.0 Hz | 0.77 / 0.76 | 2037 | 5.89e-08 | 1.68e-07 | +0.630 | Keep |
| syllable_rate | 0.8146 | AI higher | 4.53 syll/s | 0.76 / 0.71 | 2036.5 | 6.01e-08 | 1.68e-07 | +0.629 | Keep |
| pause_mean | 0.7852 | AI higher | 0.256 s | 0.74 / 0.66 | 1963 | 8.24e-07 | 1.92e-06 | +0.570 | Keep |
| pause_max | 0.7720 | AI higher | 0.384 s | 0.72 / 0.70 | 1930 | 2.53e-06 | 5.05e-06 | +0.544 | Keep |
| silence_speech_ratio | 0.7640 | AI higher | 0.0608 | 0.74 / 0.70 | 1910 | 5.06e-06 | 8.86e-06 | +0.528 | Keep |
| spec_centroid_mean | 0.7552 | AI higher | 1422 | 0.74 / 0.69 | 1888 | 1.11e-05 | 1.72e-05 | +0.510 | Keep |
| f0_std | 0.6672 | AI higher | 33.31 | 0.66 / 0.63 | 1668 | 4.00e-03 | 5.60e-03 | +0.334 | Borderline |
| hnr_mean | 0.5932 | AI lower | 12.35 | 0.62 / 0.59 | 1017 | 0.109 | 0.139 | −0.186 | Reconsider |
| jitter_local | 0.5692 | AI higher | 0.0215 | 0.61 / 0.57 | 1423 | 0.234 | 0.255 | +0.138 | Reconsider |
| f0_range | 0.5688 | AI higher | 166.3 | 0.61 / 0.56 | 1422 | 0.237 | 0.255 | +0.138 | Reconsider |
| shimmer_local | 0.5608 | AI lower | 0.0935 | 0.57 / 0.57 | 1098 | 0.296 | 0.296 | −0.122 | Reconsider |

The ROC threshold gave equal or higher balanced accuracy than the median-midpoint threshold for all 14 features.

## 4. Member 2 details (the four assigned features)

| Feature | Human median | AI median | Sens/Spec at ROC thr. | Human IQR | AI IQR |
|---|---|---|---|---|---|
| spec_bandwidth_mean | 1387.1 Hz | 1601.5 Hz (+215) | 0.90 / 0.64 | 312 Hz | 157 Hz |
| syllable_rate | 4.15 | 4.62 (+0.46) | 0.66 / 0.86 | 0.59 | 0.44 (≈¾, not ½) |
| pause_max | 0.320 s | 0.496 s | 0.86 / 0.58 | 0.48 | 0.26 |
| silence_speech_ratio | 0.055 | 0.146 | 0.96 / 0.52 | 0.127 | 0.064 |

- **Box plots:** AI is higher and tighter on all four. Outliers: one slow Human clip at 2.95 syll/s, one Human pause of 1.54 s, AI silence-ratio highs at ≈0.27–0.31; bandwidth has none. The whole AI bandwidth box (1512–1669 Hz) sits above the Human median. No AI clip is below 4.09 syll/s. 19 of 50 Human clips have zero pause.
- **ROC:** bandwidth and syllable rate (≈0.815) beat the pause features (≈0.77).
  - The pause features are zero-inflated and their values are tied (0.032 s steps), which causes the diagonal segments in the `pause_max` curve.
  - The pause curves reach TPR = 1.0 earliest (FPR ≈0.52–0.58, vs ≈0.62 for the top two) but rise slowly at low FPR. At FPR 0.2: syllable rate ≈0.70 TPR, bandwidth ≈0.62, pause features ≈0.50.
  - Operating points (FPR, TPR): bandwidth (0.36, 0.90), syllable rate (0.14, 0.66), pause_max (0.42, 0.86), silence ratio (0.48, 0.96).
- **Acoustic reasons:**
  - Neural vocoders produce clean, full-band audio, so AI bandwidth is higher and more uniform.
  - TTS reads at a fixed, fast tempo with no hesitations.
  - TTS inserts planned pauses at punctuation, while many humans read the short clip in one stretch. The direction "AI pauses more" is specific to this dataset.
- **Limitations:** results are in-sample (thresholds tuned on the same 100 clips); one generator; possible recording-channel confounds; needs testing on unseen synthetic voices.

## 5. Step 2 – leave-one-speaker-out (LOSO) validation, zero pauses, correlation pruning

Notebook: `feature_selection_loso.ipynb`; outputs in `outputs_loso/`.

- **Feature set:** dropped `hnr_mean`, `jitter_local`, `f0_range`, `shimmer_local`. Kept 10, including the three LFCC/MFCC features and `f0_std`.
- **Rules:** one Youden-threshold rule per feature (direction from AUC). The final decision is a majority vote: AI if more than half of the rules say AI, and a tie counts as Human. Thresholds and pruning are learned inside each training fold only.
- **LOSO design:** each fold holds out one whole human speaker and one whole AI voice. That gives 4 × 5 = 20 folds. Each clip's final prediction is its mean vote fraction over its folds, called AI if above 0.5.

**Results**

| Setting | Acc | Bal. acc | Sens (AI) | Spec (Human) | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| Before, 10 features, in-sample | 0.93 | 0.93 | 0.96 | 0.90 | 45 | 5 | 2 | 48 |
| Before, 10 features, LOSO | 0.86 | 0.86 | 0.96 | 0.76 | 38 | 12 | 2 | 48 |
| After, 8 features, in-sample | 0.97 | 0.97 | 1.00 | 0.94 | 47 | 3 | 0 | 50 |
| **After, 8 features, LOSO (new confusion matrix)** | **0.88** | **0.88** | **0.98** | **0.78** | **39** | **11** | **1** | **49** |

- **Per-fold balanced accuracy:** 0.65–1.00. LOSO accuracy for held-out `meng` and `limhak` is 0.50; `devit` 0.90–0.95; `tong` 1.0; AI voices 0.8–1.0.
- **Single-feature LOSO balanced accuracy:** lfcc1_std 0.89, mfcc6_std 0.85, lfcc2_mean 0.83, syllable_rate 0.74, silence_speech_ratio 0.71, pause_mean 0.70, pause_max 0.67, spec_bandwidth_mean 0.67, spec_centroid_mean 0.67, f0_std 0.56. Bandwidth and f0_std drop the most (≈0.10) from in-sample to LOSO.
- **Correlation pruning** (Spearman |r| ≥ 0.85, keep the higher-AUC feature): dropped `pause_max` (r = 0.91 with `pause_mean`) and `spec_bandwidth_mean` (r = 0.86 with `lfcc2_mean`; it is also 0.89 with centroid).
  - Remaining 8: lfcc1_std, lfcc2_mean, mfcc6_std, syllable_rate, pause_mean, silence_speech_ratio, spec_centroid_mean, f0_std.
- **LOSO errors (12):** 5 limhak, 5 meng and 1 devit human clips called AI, plus 1 AI clip (gemini_V2_09) called Human. Many are borderline (vote fraction 0.52–0.55).
  - `pause_mean` votes AI on 100% of the false alarms; f0_std 73%; spec_centroid_mean and silence_speech_ratio 64% each.
- **Zero `pause_mean` (19 human clips):**
  - 0 means no pause was detected: all 19 have `n_pauses = 0`, and `pause_max` and silence ratio are also 0.
  - Speaker effect: devit 15 of 20, limhak 3, tong 1, meng 0, AI 0.
  - Not explained by duration (median 10.65 s vs 12.45 s, p = 0.72).
  - The detector reports pauses ≥ 0.16 s in 0.032 s steps.
  - Consequence: the pause features partly encode "is this devit?", so humans who pause normally get pushed to AI.
- **Key insight:** the 8-rule vote (0.88) does not beat `lfcc1_std` alone (0.89 under LOSO).

## 6. Deliverables made so far

| File / link | What it is |
|---|---|
| `member2_acoustic_analysis.pptx` | 5-slide 16:9 deck made with python-pptx: title/scope; box-plot 2×2 with callouts; ROC 2×2 with reasons; native results table (top 2 highlighted); takeaways and limitations. Detailed speaker notes on every slide. Navy/teal on white, Cambria/Calibri. |
| Claude Doc "Member 2 – Acoustic Feature Analysis Report" (https://claude.ai/artifact/8QiQ4tP8rk4SZquoqx8pcT) | Full written report of step 1 for the four features, with all 8 plots. |
| `feature_selection_loso.ipynb` + `requirements.txt` + `outputs_loso/` | Step 2 notebook (runs top to bottom; executed outputs and summary included), plots and CSVs. |
| `C:\Users\U-ser\Downloads\Follow_up_report 11Am.docx` | Team Word report. Section 1.2 (tong) was reviewed, see section 7. |
| `Member2_findings.md`, `Member2_summary.md`, `other features/FINAL_RESULTS_14_features.md`, `INITIAL_RESULTS_README.md`, `final_results_table.csv`, `feature_analysis_results.csv` | Earlier written results and tables (source of the numbers above). |

The deck's generator script lived in a temporary scratchpad and may be gone. Rebuild from this file if needed.

## 7. Open items and suggested fixes (status not confirmed)

**Word report §1.2:**
- Fix "BH correction across **4** features" to **14**.
- Add an explicit keep/reconsider decision sentence (all four kept; none near 0.5).
- Add a sentence saying the ROC threshold beats the median midpoint (e.g. syllable rate 0.76 vs 0.71).
- Remove the confusing "Before/After" 14-feature image, or crop it to the four features and caption it. Its highlights mark the wrong features.
- Remove the duplicate results table.
- Replace dark-mode screenshots (formula, symbol list, results table) with a native table and a Word equation.
- Move the dataset sentence to the top.
- U definition: add "(ties count ½)".
- Rewritten box-plot and ROC paragraphs were provided in chat. Key points: the syllable-rate IQR ratio is ≈¾, not ½; the pause curves reach TPR 1.0 earliest, not latest.

**Deck:** slide 2 says the AI IQR is "roughly half" on all features. Syllable rate is ≈¾; update it.

**Analysis next steps:**
1. Inspect devit's audio and the pause-detector settings (silence threshold, minimum pause length) before trusting pause features. Consider using `n_pauses` or a "no pause detected" flag instead of treating 0 as a duration.
2. Try LFCC/MFCC-only rules or weighted votes, or logistic regression with LOSO.
3. Report the per-fold range, not one accuracy figure. With only 4 human speakers (devit = 40% of human clips), results are unstable.
4. Test on unseen synthetic voices and other TTS systems; check for recording/channel differences between classes.

## 8. How to run the notebook (venv)

```powershell
cd D:\t\Desktop\feature_analysis_package\feature_analysis_output
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name member2-venv --display-name "Python (member2 venv)"
jupyter notebook feature_selection_loso.ipynb
```

Choose **Kernel → Change kernel → Python (member2 venv)**. The first cell prints `Python used:`, which should point inside `.venv`.

## 9. Glossary

- **AUC:** probability that a random AI clip scores higher than a random Human clip (0.5 = chance).
- **Youden's J:** sensitivity + specificity − 1; its maximum on the ROC curve gives the threshold.
- **Cliff's δ:** effect size from −1 to 1; |δ| > 0.474 is large (Romano et al.).
- **BH:** Benjamini–Hochberg false-discovery-rate correction.
- **LOSO:** leave-one-speaker-out. Whole speakers are held out, so the test uses voices the rules never saw. Here, one human speaker and one AI voice per fold.
- **Balanced accuracy:** (sensitivity + specificity) / 2.
