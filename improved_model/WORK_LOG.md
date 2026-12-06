# Work log: improved Human vs AI model

This file records what was done and why. Add a new dated entry for each future change.
Machine-generated run details (parameters, per-split results, dataset hash checks) are in `logs/experiment_log.txt`.

## 2026-12-05

| Time | Step | What was done / decided | Why |
|---|---|---|---|
| 13:2x | Inventory | Read `PROJECT_CONTEXT.md`, `feature_analysis.py`, `features.csv` (100 × 103), and earlier result files. `feature_selection_loso.ipynb` and `outputs_loso/` mentioned in the context file are **not in the folder**, so the previous model was re-implemented. | Analyse before changing anything |
| 13:2x | Search | No feature-extraction code and no devit/limhak/meng audio were found on the machine. tong's 10 raw WAVs were found in `Downloads/drive-download-20261128T135945Z-1-001`. | Needed to check the pause detector |
| 13:2x | Safety | Original files left untouched. All new work is in `improved_model/`. Every run logs the SHA-256 of `features.csv` at start and end. | "Do not silently modify the dataset" |
| 13:35 | Exp 1 | Previous 10-rule vote re-implemented. In-sample reproduces the documented TP48/TN45/FP5/FN2. Evaluated on all 20 (human speaker × AI voice) held-out pairs. | Speaker-independent test; all pairs used so the result does not depend on one lucky or unlucky pair |
| 13:36 | Exp 2 | Pause zeros = exactly the `n_pauses == 0` rows (19 human, 0 AI). Linked to low loudness dynamics. On tong audio a ~30 dB relative detector reproduces the CSV durations (median diff 0.056 s), and tong 10's noise floor (−29 dB) prevents any detection at 30 dB. | Find the cause before changing how values are used |
| 13:36 | Exp 2 | tong WAV headers have an invalid block-align field, so a lenient reader was written (16-bit stereo, averaged to mono). | scipy refuses these files |
| 13:37 | Exp 3 | Spearman matrices (all 101 columns; 10 candidates). Pruning rule fixed in advance: \|r\| ≥ 0.85, drop the lower-training-AUC feature, never drop the 3 cepstral features, run inside each training split. | Leakage-free redundancy removal |
| 13:37 | Design | **The updated model was fixed before its test results were seen:** pruning + pause-family values treated as missing when `n_pauses == 0` + abstaining vote. Other variants are reported only as labelled sensitivity checks. | Avoid choosing a model on the test speakers |
| 13:37 | Exp 4 | Updated model: Acc 0.913 / F1 0.902 vs previous 0.864 / 0.861 on the same splits. FP 50 → 19, FN 11 → 20. | |
| 13:38 | Figures | Added `run_all.py` and a per-speaker comparison chart. Fixed label/legend overlaps in two figures and re-ran everything. All runs logged the dataset hash as UNCHANGED. | Reproducibility, readability |
| 13:4x | Report | Wrote `REPORT.md` in the requested 8-section order, with RESULT / RECOMMENDATION / EXPLORATORY labels. | Final deliverable |
| 13:47 | Notebook | Created `improved_model_analysis.ipynb`: all experiments in one self-contained notebook, in the 8-section report order. Executed top to bottom with the `member2-venv` kernel. Numbers identical to the scripts (updated acc 0.913, F1 0.902). Hash UNCHANGED. | User asked for an .ipynb version |
| 14:28 | Review | Checked `Downloads/voice_feature_decission.docx` against the results. Mismatches: it called pause zeros "not a bug", the speaker test was only planned (human-only hold-out), and no metrics, confusion matrix or comparison were given. Evaluated its 6-feature set on the same 20 tests: acc 0.876, F1 0.863 (logged as docx_check). | User asked whether the doc matches the results |
| 14:34 | Revised doc | Wrote `Downloads/voice_feature_decission_revised.docx` (7 pages, the 8 requested sections, actual results only, with figures). The original .docx was left unchanged. Rendered through Word to check the layout. | User asked for a corrected version |
| 14:5x | Q&A doc | Wrote `Downloads/voice_feature_decission_QA.docx` (3 pages): short answers to the 4 task questions, a table of all 20 left-out (human, AI) pairs with previous and updated accuracy, 1 conclusion and 2 questions. Saved under a new name so the original .docx is not overwritten. | User asked for a short Q&A version and which speakers were left out |

## Open items
- Confirm the pause-artifact explanation on devit and limhak audio (only tong could be checked).
- Obtain the feature-extraction code and re-extract pauses with a noise-floor-relative threshold or a VAD.
- Validate S2 (3-cepstral vote) and S4 (logistic regression) on new speakers before adopting either.
