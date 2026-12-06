"""
Experiment 3 - Correlation matrix and redundant-feature removal.

* Spearman correlation (rank-based: robust to the skewed / tied pause values).
* Figure 1: all numeric extracted features (descriptive only, NOT used for selection).
* Figure 2: the 10 candidate features (14 step-1 features minus HNR, jitter,
  F0 range, shimmer).
* Selection rule (common.select_features): |r| >= 0.85 -> drop the member of the pair
  with the lower TRAINING AUC; lfcc1_std, lfcc2_mean, mfcc6_std are never dropped.
* Pause-family values are treated as missing when n_pauses == 0 (see exp2), so the
  correlation is not inflated by the 19 shared artificial zeros.
* Leakage control: the selection is re-run inside each of the 20 speaker splits on
  the training speakers only; we report how often each feature survived.
  The "final" list for a deployed model is the selection on all 100 clips, which is
  the training set of that deployed model.

Run:  python exp3_correlation_selection.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import (CANDIDATES, CORR_THRESHOLD, DATA_PATH, EXCLUDED, INK, INK2, OUT_DIR,
                    get_logger, load_data, log_run_end, log_run_start, pause_as_missing,
                    select_features, sha256, speaker_folds)

log = get_logger("exp3")
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#efefef", "#c62f30"])


def heatmap(corr, path, title, annotate):
    n = len(corr)
    size = max(6, 0.32 * n) if not annotate else 8.2
    fig, ax = plt.subplots(figsize=(size + 1.2, size))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7 if n > 20 else 9, color=INK2)
    ax.set_yticks(range(n), corr.index, fontsize=7 if n > 20 else 9, color=INK2)
    if annotate:
        for i in range(n):
            for j in range(n):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if abs(v) > 0.6 else INK,
                        fontweight="bold" if (i != j and abs(v) >= CORR_THRESHOLD) else "normal")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Spearman r", color=INK2)
    ax.set_title(title, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    h0 = sha256(DATA_PATH)
    log_run_start(log, "exp3_correlation_selection.py")
    df = load_data()
    dfm = pause_as_missing(df)

    # ---- Figure 1: every numeric extracted feature (descriptive)
    feat_cols = [c for c in df.columns if c not in ("file_name", "label", "speaker", "y")]
    full = df[feat_cols].corr(method="spearman")
    full.to_csv(os.path.join(OUT_DIR, "exp3_corr_all_features_spearman.csv"))
    heatmap(full, os.path.join(OUT_DIR, "exp3_corr_all_features.png"),
            f"Spearman correlation, all {len(feat_cols)} extracted columns (all 100 clips, descriptive)",
            annotate=False)
    hi = [(a, b, full.loc[a, b]) for i, a in enumerate(feat_cols) for b in feat_cols[i + 1:]
          if abs(full.loc[a, b]) >= CORR_THRESHOLD]
    log.info(f"All-feature matrix: {len(feat_cols)} columns, {len(hi)} pairs with |r| >= {CORR_THRESHOLD}")

    # ---- Figure 2: the 10 candidates, with pause zeros treated as missing
    cand = dfm[CANDIDATES].corr(method="spearman")
    cand.to_csv(os.path.join(OUT_DIR, "exp3_corr_candidates_spearman.csv"))
    heatmap(cand, os.path.join(OUT_DIR, "exp3_corr_candidates.png"),
            "Spearman correlation, 10 candidate features\n"
            "(pause features: n_pauses = 0 treated as missing; bold = |r| >= 0.85)", annotate=True)
    raw = df[CANDIDATES].corr(method="spearman")
    raw.to_csv(os.path.join(OUT_DIR, "exp3_corr_candidates_spearman_raw_zeros.csv"))
    pairs = []
    for i, a in enumerate(CANDIDATES):
        for b in CANDIDATES[i + 1:]:
            pairs.append({"feature_a": a, "feature_b": b, "r_missing_handled": cand.loc[a, b],
                          "r_raw_with_zeros": raw.loc[a, b]})
    pairs = pd.DataFrame(pairs).assign(absr=lambda d: d.r_missing_handled.abs()).sort_values(
        "absr", ascending=False).drop(columns="absr")
    pairs.to_csv(os.path.join(OUT_DIR, "exp3_candidate_pairs.csv"), index=False)
    log.info("Top candidate pairs (Spearman):\n" + pairs.head(12).round(3).to_string(index=False))
    log.info(f"Excluded by instruction (not candidates): {EXCLUDED}")

    # ---- Selection on all 100 clips (= training set of the final deployed model)
    kept, dropped, _, auc = select_features(dfm)
    log.info("Training AUC of candidates (all clips): " +
             ", ".join(f"{f}={auc[f]:.3f}" for f in CANDIDATES))
    for loser, winner, r, why in dropped:
        log.info(f"DROP {loser}: r={r:+.3f} with {winner}; {why}")
    log.info(f"FINAL selected features ({len(kept)}): {kept}")
    pd.DataFrame({"feature": CANDIDATES,
                  "train_auc_all_clips": [auc[f] for f in CANDIDATES],
                  "selected": [f in kept for f in CANDIDATES]}).to_csv(
        os.path.join(OUT_DIR, "exp3_final_selection.csv"), index=False)

    # ---- Leakage-free check: selection inside each speaker split (training rows only)
    counts = pd.Series(0, index=CANDIDATES)
    for h, a, tr, te in speaker_folds(dfm):
        k, d, _, _ = select_features(dfm[tr])
        counts[k] += 1
        log.info(f"split human={h:7s} ai={a}: kept {len(k)} -> dropped "
                 + (", ".join(f"{x[0]}(r={x[2]:+.2f} w/ {x[1]})" for x in d) or "none"))
    freq = (counts / 20).rename("fraction_of_20_splits_selected")
    freq.to_csv(os.path.join(OUT_DIR, "exp3_selection_frequency.csv"))
    log.info("Selection frequency across 20 training-only selections:\n" + freq.to_string())
    log_run_end(log, "exp3_correlation_selection.py", h0)


if __name__ == "__main__":
    main()
