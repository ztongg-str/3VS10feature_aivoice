"""
Experiment 4 - Rebuild the detector with the selected features and evaluate it on
unseen speakers (same 20 held-out human-speaker + AI-voice splits as exp1).

UPDATED MODEL (fixed in advance, before looking at its test results):
  1. Inside each split, on the TRAINING speakers only:
       - pause_mean / pause_max / silence_speech_ratio are treated as missing when
         n_pauses == 0 (exp2: these zeros are a detector artifact, not 0-second pauses);
       - correlation pruning (|Spearman r| >= 0.85, keep higher-AUC feature,
         never drop lfcc1_std / lfcc2_mean / mfcc6_std);
       - one Youden-threshold rule per surviving feature.
  2. Majority vote; a rule whose feature is missing abstains; a tie counts as Human.

SENSITIVITY CHECKS (exploratory, reported for transparency, NOT used to pick the
model - choosing among them using these same test speakers would be test-set tuning):
  S1 pruning only, zeros kept as values      -> isolates the effect of the pause fix
  S2 3 cepstral features only (vote)
  S3 lfcc1_std alone
  S4 logistic regression on the updated model's selected features
     (missing pause values imputed with the training median)
  S5 updated model without the pause family

Run:  python exp4_updated_model.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (CANDIDATES, DATA_PATH, FORCED_KEEP, OUT_DIR, PAUSE_FAMILY, VoteModel,
                    confusion, fmt_metrics, get_logger, load_data, log_run_end, log_run_start,
                    metrics_from_counts, pause_as_missing, plot_confusion, run_speaker_cv,
                    select_features, sha256, summarise)

log = get_logger("exp4")


class LogRegModel:
    def __init__(self, features):
        self.features = list(features)

    def fit(self, X, y):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(C=1.0, max_iter=1000))
        self.m.fit(X[self.features], y)
        return self

    def predict(self, X):
        return self.m.predict(X[self.features])


def sel(train):
    return select_features(train)[0]


def sel_no_pause(train):
    return [f for f in select_features(train)[0] if f not in PAUSE_FAMILY]


def main():
    h0 = sha256(DATA_PATH)
    log_run_start(log, "exp4_updated_model.py")
    df = load_data()
    dfm = pause_as_missing(df)

    # ---------------- main updated model
    folds, preds = run_speaker_cv(dfm, VoteModel, select=sel, log=log, tag="updated")
    pooled = summarise(preds)
    log.info("UPDATED model SPEAKER-INDEPENDENT (pooled, %d test decisions): %s"
             % (pooled["N"], fmt_metrics(pooled)))
    log.info(f"Per-split balanced accuracy: min={folds.Balanced_acc.min():.3f} "
             f"median={folds.Balanced_acc.median():.3f} max={folds.Balanced_acc.max():.3f}")
    by_spk = preds.assign(correct=preds.y == preds.pred).groupby("speaker").correct.agg(["mean", "size"])
    log.info("Accuracy per held-out speaker:\n" + by_spk.round(3).to_string())

    final_feats = select_features(dfm)[0]
    m_in = metrics_from_counts(confusion(dfm.y, VoteModel(final_feats).fit(
        dfm[final_feats], dfm.y.to_numpy()).predict(dfm[final_feats])))
    log.info(f"UPDATED model IN-SAMPLE (features {final_feats}): " + fmt_metrics(m_in))

    folds.to_csv(os.path.join(OUT_DIR, "exp4_updated_model_folds.csv"), index=False)
    preds.to_csv(os.path.join(OUT_DIR, "exp4_updated_model_predictions.csv"), index=False)
    by_spk.to_csv(os.path.join(OUT_DIR, "exp4_updated_model_by_speaker.csv"))
    plot_confusion(pooled, "Updated model, speaker-independent",
                   os.path.join(OUT_DIR, "exp4_confusion_updated.png"),
                   f"pooled over 20 held-out speaker pairs, {pooled['N']} test decisions")

    # ---------------- previous model (re-run here so the comparison is in one table)
    _, p_prev = run_speaker_cv(df, VoteModel, select=None)
    prev = summarise(p_prev)
    m_prev_in = metrics_from_counts(confusion(df.y, VoteModel(CANDIDATES).fit(
        df[CANDIDATES], df.y.to_numpy()).predict(df[CANDIDATES])))

    # ---------------- sensitivity checks
    sens = {}
    _, p = run_speaker_cv(df, VoteModel, select=sel)
    sens["S1 pruning only (pause zeros kept)"] = summarise(p)
    _, p = run_speaker_cv(df, lambda f: VoteModel(FORCED_KEEP), select=lambda t: FORCED_KEEP)
    sens["S2 3 cepstral features, vote"] = summarise(p)
    _, p = run_speaker_cv(df, lambda f: VoteModel(["lfcc1_std"]), select=lambda t: ["lfcc1_std"])
    sens["S3 lfcc1_std alone"] = summarise(p)
    _, p = run_speaker_cv(dfm, LogRegModel, select=sel)
    sens["S4 logistic regression, updated features"] = summarise(p)
    _, p = run_speaker_cv(dfm, VoteModel, select=sel_no_pause)
    sens["S5 updated model without pause features"] = summarise(p)

    rows = [{"model": "Previous (10-rule vote), in-sample", **m_prev_in},
            {"model": "Previous (10-rule vote), speaker-independent", **prev},
            {"model": "UPDATED, in-sample", **m_in},
            {"model": "UPDATED, speaker-independent", **pooled}]
    rows += [{"model": k + " [sensitivity], speaker-independent", **v} for k, v in sens.items()]
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT_DIR, "exp4_model_comparison.csv"), index=False)
    cols = ["model", "TP", "TN", "FP", "FN", "Accuracy", "Precision", "Recall", "F1",
            "Specificity", "Balanced_acc"]
    log.info("Model comparison:\n" + comp[cols].round(3).to_string(index=False))
    log_run_end(log, "exp4_updated_model.py", h0)


if __name__ == "__main__":
    main()
