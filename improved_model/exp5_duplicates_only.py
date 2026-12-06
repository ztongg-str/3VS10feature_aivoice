"""
Experiment 5 - The model asked for in the task: duplicates removed, NOTHING else changed.

Task wording: "remove duplicated features using a correlation matrix and report the
new confusion matrix". This is the same as sensitivity check S1 in exp4, written out
in full (per split, per speaker, in-sample, figure) so it can be reported as the main
answer:
  - pause zeros are kept as recorded in features.csv (no missing-value fix);
  - inside each split, on TRAINING speakers only: Spearman correlation pruning
    (|r| >= 0.85, keep the higher-AUC feature, never drop the 3 cepstral features);
  - one Youden-threshold rule per kept feature, majority vote, tie = Human.

Run:  python exp5_duplicates_only.py
"""
import os

import pandas as pd

from common import (DATA_PATH, OUT_DIR, VoteModel, confusion, fmt_metrics, get_logger,
                    load_data, log_run_end, log_run_start, metrics_from_counts,
                    plot_confusion, run_speaker_cv, select_features, sha256, summarise)

log = get_logger("exp5")


def main():
    h0 = sha256(DATA_PATH)
    log_run_start(log, "exp5_duplicates_only.py")
    df = load_data()                      # raw values, pause zeros kept

    kept, dropped, corr, auc = select_features(df)
    log.info(f"Full-data selection (zeros kept): kept {len(kept)} = {kept}")
    for loser, winner, r, why in dropped:
        log.info(f"  dropped {loser} (r={r:+.3f} with {winner}; {why})")

    folds, preds = run_speaker_cv(df, VoteModel, select=lambda t: select_features(t)[0],
                                  log=log, tag="dup-only")
    pooled = summarise(preds)
    log.info("DUPLICATES-ONLY SPEAKER-INDEPENDENT (pooled, %d decisions): %s"
             % (pooled["N"], fmt_metrics(pooled)))
    nf = folds.features.str.count(r"\|") + 1
    log.info(f"Features per split: min={nf.min()} max={nf.max()}; "
             f"bal acc min={folds.Balanced_acc.min():.3f} "
             f"median={folds.Balanced_acc.median():.3f} max={folds.Balanced_acc.max():.3f}")
    by_spk = preds.assign(correct=preds.y == preds.pred).groupby("speaker").correct.agg(["mean", "size"])
    log.info("Accuracy per held-out speaker:\n" + by_spk.round(3).to_string())

    m_in = metrics_from_counts(confusion(df.y, VoteModel(kept).fit(
        df[kept], df.y.to_numpy()).predict(df[kept])))
    log.info("DUPLICATES-ONLY IN-SAMPLE: " + fmt_metrics(m_in))

    folds.to_csv(os.path.join(OUT_DIR, "exp5_duplicates_only_folds.csv"), index=False)
    preds.to_csv(os.path.join(OUT_DIR, "exp5_duplicates_only_predictions.csv"), index=False)
    by_spk.to_csv(os.path.join(OUT_DIR, "exp5_duplicates_only_by_speaker.csv"))
    pd.DataFrame([{"model": "Duplicates removed only, speaker-independent", **pooled},
                  {"model": "Duplicates removed only, in-sample", **m_in}]).to_csv(
        os.path.join(OUT_DIR, "exp5_duplicates_only_summary.csv"), index=False)
    pd.DataFrame(dropped, columns=["dropped", "kept_partner", "spearman_r", "reason"]).to_csv(
        os.path.join(OUT_DIR, "exp5_full_data_dropped.csv"), index=False)
    from exp3_correlation_selection import heatmap
    heatmap(corr, os.path.join(OUT_DIR, "exp5_corr_candidates_raw.png"),
            "Spearman correlation, 10 candidate features\n"
            "(raw values, pause zeros unchanged; bold = |r| >= 0.85)", annotate=True)
    plot_confusion(pooled, "Duplicates removed (pause zeros unchanged)",
                   os.path.join(OUT_DIR, "exp5_confusion_duplicates_only.png"),
                   f"pooled over 20 held-out speaker pairs, {pooled['N']} test decisions")
    log_run_end(log, "exp5_duplicates_only.py", h0)


if __name__ == "__main__":
    main()
