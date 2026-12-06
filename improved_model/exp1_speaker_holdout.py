"""
Experiment 1 - Speaker-independent evaluation of the PREVIOUS model.

Previous model = 10 one-feature Youden rules + majority vote
(the 14 step-1 features minus HNR, jitter, F0 range, shimmer). Raw CSV values.

Design: hold out ONE whole human speaker + ONE whole AI voice, train on the rest,
test on the two held-out speakers only. We do this for EVERY possible pair
(4 human speakers x 5 AI voices = 20 splits) so the result does not depend on
which pair we happened to pick.

Run:  python exp1_speaker_holdout.py
"""
import os
import pandas as pd
from common import (CANDIDATES, OUT_DIR, VoteModel, confusion, fmt_metrics, get_logger,
                    load_data, log_run_end, log_run_start, metrics_from_counts,
                    plot_confusion, run_speaker_cv, sha256, summarise, DATA_PATH)

log = get_logger("exp1")


def main():
    h0 = sha256(DATA_PATH)
    log_run_start(log, "exp1_speaker_holdout.py")
    df = load_data()
    log.info("Speakers: " + ", ".join(f"{k}={v}" for k, v in df.speaker.value_counts().sort_index().items()))
    log.info(f"Previous-model features ({len(CANDIDATES)}): {CANDIDATES}")

    # (a) in-sample (trained and tested on all 100 clips) - the optimistic number
    m_in = metrics_from_counts(confusion(df.y, VoteModel(CANDIDATES).fit(df[CANDIDATES], df.y.to_numpy()).predict(df[CANDIDATES])))
    log.info("Previous model IN-SAMPLE: " + fmt_metrics(m_in))

    # (b) speaker-independent
    folds, preds = run_speaker_cv(df, VoteModel, select=None, log=log, tag="prev")
    pooled = summarise(preds)
    log.info("Previous model SPEAKER-INDEPENDENT (pooled over 20 splits, "
             f"{pooled['N']} test decisions): " + fmt_metrics(pooled))
    log.info(f"Per-split balanced accuracy: min={folds.Balanced_acc.min():.3f} "
             f"median={folds.Balanced_acc.median():.3f} max={folds.Balanced_acc.max():.3f}")

    by_spk = preds.assign(correct=preds.y == preds.pred).groupby("speaker").correct.agg(["mean", "size"])
    log.info("Accuracy per held-out speaker:\n" + by_spk.round(3).to_string())

    folds.to_csv(os.path.join(OUT_DIR, "exp1_previous_model_folds.csv"), index=False)
    preds.to_csv(os.path.join(OUT_DIR, "exp1_previous_model_predictions.csv"), index=False)
    by_spk.to_csv(os.path.join(OUT_DIR, "exp1_previous_model_by_speaker.csv"))
    pd.DataFrame([{"setting": "previous_in_sample", **m_in},
                  {"setting": "previous_speaker_independent", **pooled}]).to_csv(
        os.path.join(OUT_DIR, "exp1_previous_model_summary.csv"), index=False)
    plot_confusion(pooled, "Previous model (10-rule vote), speaker-independent",
                   os.path.join(OUT_DIR, "exp1_confusion_previous.png"),
                   f"pooled over 20 held-out speaker pairs, {pooled['N']} test decisions")
    log_run_end(log, "exp1_speaker_holdout.py", h0)


if __name__ == "__main__":
    main()
