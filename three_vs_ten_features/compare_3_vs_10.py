"""
3 cepstral features vs the 10-feature set - accuracy comparison.

  3-feature model : lfcc1_std, lfcc2_mean, mfcc6_std
  10-feature model: the 10 features in the single-feature AUC chart
                    (lfcc1_std, lfcc2_mean, mfcc6_std, spec_bandwidth_mean, syllable_rate,
                     pause_mean, pause_max, silence_speech_ratio, spec_centroid_mean, f0_std)

Both models are built the SAME way (reused from ../improved_model/common.py):
  - one Youden-J threshold rule per feature, direction from AUC;
  - majority vote, AI only if MORE than half of the rules say AI (a tie = Human).
    With 3 rules this means at least 2 of 3; with 10 rules at least 6 of 10.
  - raw feature values (no pause-zero fix, no correlation pruning), so the only
    difference between the two models is the feature list.

Two evaluations:
  (a) in-sample: train and test on all 100 clips (optimistic);
  (b) speaker-independent: hold out 1 whole human speaker + 1 whole AI voice,
      train on the other 7, test on the 2 held out; all 4 x 5 = 20 pairs.
      Pooled over the 20 splits = 450 test decisions (each human clip is tested
      5 times, each AI clip 4 times).

features.csv is only read. Its SHA-256 is checked before and after.

Run (from this folder):
    ..\\.venv\\Scripts\\python.exe compare_3_vs_10.py
"""
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "improved_model"))
from common import (CANDIDATES, DATA_PATH, VoteModel, confusion, load_data,  # noqa: E402
                    metrics_from_counts, plot_confusion, run_speaker_cv, sha256, summarise)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

THREE = ["lfcc1_std", "lfcc2_mean", "mfcc6_std"]
TEN = list(CANDIDATES)
assert len(TEN) == 10 and set(THREE) <= set(TEN)
MODELS = {"3 features": THREE, "10 features": TEN}

# colours: same entity colours as improved_model figures (orange = 10-rule vote)
C10, C3 = "#f47230", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COL = {"10 features": C10, "3 features": C3}

LOG_LINES = []


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line)
    LOG_LINES.append(line)


def fixed(features):
    return lambda f: VoteModel(features)


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.set_axisbelow(True)


def main():
    h0 = sha256(DATA_PATH)
    log(f"features.csv sha256 = {h0}")
    df = load_data()
    log("Speakers: " + ", ".join(f"{k}={v}" for k, v in df.speaker.value_counts().sort_index().items()))

    rows, folds_all, preds_all = [], {}, {}
    for name, feats in MODELS.items():
        # (a) in-sample
        m_in = metrics_from_counts(confusion(df.y, VoteModel(feats).fit(
            df[feats], df.y.to_numpy()).predict(df[feats])))
        # (b) speaker-independent
        folds, preds = run_speaker_cv(df, fixed(feats), select=lambda t, f=feats: f)
        m_si = summarise(preds)
        folds_all[name], preds_all[name] = folds, preds
        rows.append({"model": name, "evaluation": "in-sample (100 clips)", **m_in})
        rows.append({"model": name, "evaluation": "speaker-independent (20 splits, pooled)", **m_si,
                     "fold_bal_acc_min": folds.Balanced_acc.min(),
                     "fold_bal_acc_median": folds.Balanced_acc.median(),
                     "fold_bal_acc_max": folds.Balanced_acc.max()})
        log(f"{name}: in-sample acc={m_in['Accuracy']:.3f} bal={m_in['Balanced_acc']:.3f} | "
            f"speaker-indep acc={m_si['Accuracy']:.3f} bal={m_si['Balanced_acc']:.3f} "
            f"sens={m_si['Recall']:.3f} spec={m_si['Specificity']:.3f} "
            f"TP={m_si['TP']} TN={m_si['TN']} FP={m_si['FP']} FN={m_si['FN']}")

    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT, "comparison_summary.csv"), index=False)

    # ---- per split (paired)
    f3, f10 = folds_all["3 features"], folds_all["10 features"]
    assert (f3[["held_out_human", "held_out_ai"]].values == f10[["held_out_human", "held_out_ai"]].values).all()
    paired = f3[["held_out_human", "held_out_ai"]].copy()
    for name, f in folds_all.items():
        paired[f"acc_{name.split()[0]}"] = f.Accuracy.values
        paired[f"bal_acc_{name.split()[0]}"] = f.Balanced_acc.values
    paired["bal_acc_diff_3_minus_10"] = paired["bal_acc_3"] - paired["bal_acc_10"]
    paired.to_csv(os.path.join(OUT, "per_split_paired.csv"), index=False)
    d = paired["bal_acc_diff_3_minus_10"]
    w = wilcoxon(paired["bal_acc_3"], paired["bal_acc_10"], zero_method="wilcox")
    log(f"Per split: 3 better in {(d > 0).sum()}, tie {(d == 0).sum()}, 10 better in {(d < 0).sum()} "
        f"of 20; median diff = {d.median():+.3f}; Wilcoxon p = {w.pvalue:.4f} "
        f"(splits share speakers, so treat p as indicative only)")

    # ---- per held-out speaker
    by_spk = pd.concat({name: p.assign(correct=p.y == p.pred).groupby("speaker").correct.mean()
                        for name, p in preds_all.items()}, axis=1)
    by_spk["n_clips"] = df.speaker.value_counts()
    by_spk.to_csv(os.path.join(OUT, "per_speaker_accuracy.csv"))
    log("Accuracy per held-out speaker:\n" + by_spk.round(3).to_string())

    # ---- per clip: share of its test decisions that were correct, and where the models differ
    clip = pd.concat({name: p.assign(correct=(p.y == p.pred).astype(float))
                      .groupby(["file_name", "speaker", "y"]).correct.mean()
                      for name, p in preds_all.items()}, axis=1).reset_index()
    clip["label"] = np.where(clip.y == 1, "ai", "human")
    diff = clip[clip["3 features"] != clip["10 features"]].drop(columns="y")
    diff = diff.sort_values(["label", "speaker", "file_name"])
    diff.to_csv(os.path.join(OUT, "clips_where_models_differ.csv"), index=False)
    log(f"Clips whose correct-rate differs between models: {len(diff)} "
        f"(3 better on {(diff['3 features'] > diff['10 features']).sum()}, "
        f"10 better on {(diff['3 features'] < diff['10 features']).sum()})")

    # ---- confusion matrices
    for name in MODELS:
        m = summ[(summ.model == name) & summ.evaluation.str.startswith("speaker")].iloc[0]
        plot_confusion(m, f"{name} vote, speaker-independent",
                       os.path.join(OUT, f"confusion_{name.split()[0]}_features.png"),
                       f"pooled over 20 held-out speaker pairs, {int(m['N'])} test decisions")

    figure_metrics(summ)
    figure_speakers(by_spk)
    figure_splits(paired)

    h1 = sha256(DATA_PATH)
    log(f"features.csv sha256 = {h1} ({'UNCHANGED' if h1 == h0 else 'CHANGED!'})")
    with open(os.path.join(OUT, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG_LINES) + "\n")


# ----------------------------------------------------------------- figures
def figure_metrics(summ):
    metrics = [("Accuracy", "Accuracy"), ("Balanced_acc", "Balanced accuracy"),
               ("Recall", "Sensitivity (AI caught)"), ("Specificity", "Specificity (Human kept)"),
               ("Precision", "Precision"), ("F1", "F1")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, ev, ttl in zip(axes, ["in-sample", "speaker-independent"],
                           ["In-sample (train = test, 100 clips)", "Unseen speakers (20 splits, 450 decisions)"]):
        y = np.arange(len(metrics))
        h = 0.38
        for k, name in enumerate(["10 features", "3 features"]):
            r = summ[(summ.model == name) & summ.evaluation.str.startswith(ev)].iloc[0]
            vals = [r[m] for m, _ in metrics]
            off = -h / 2 - 0.01 if k == 0 else h / 2 + 0.01
            bars = ax.barh(y + off, vals, h, color=COL[name], label=name + " vote")
            for b, v in zip(bars, vals):
                ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                        va="center", fontsize=8, color=INK2)
        ax.set_yticks(y, [lab for _, lab in metrics], color=INK)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, .25, .5, .75, 1.0])
        ax.grid(axis="x", color=GRID)
        ax.set_title(ttl, fontsize=10.5, color=INK)
        style(ax)
    axes[0].invert_yaxis()          # shared y: invert once, applies to both panels
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.05, -0.08), ncol=2, fontsize=9)
    fig.suptitle("The 3 cepstral features beat the 10-feature vote on every metric, in-sample and on unseen speakers",
                 fontsize=12, color=INK)
    fig.savefig(os.path.join(OUT, "fig1_metrics_3_vs_10.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_speakers(by_spk):
    order = ["devit", "limhak", "meng", "tong",
             "gemini_V1", "gemini_V2", "gemini_V3", "gemini_V4", "gemini_V5"]
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for k, name in enumerate(["10 features", "3 features"]):
        off = -w / 2 - 0.01 if k == 0 else w / 2 + 0.01
        bars = ax.bar(x + off, by_spk.loc[order, name], w, color=COL[name], label=name + " vote")
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axvline(3.5, color="#c2c2c2", lw=1)
    ax.text(1.5, 1.09, "Human speakers (held out)", ha="center", color=INK, fontsize=9)
    ax.text(6, 1.09, "AI voices (held out)", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, order)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_ylabel("accuracy on the held-out speaker", color=INK2)
    ax.set_title("Accuracy per unseen speaker: the 3-feature vote fixes most human false alarms",
                 fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID)
    style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_per_speaker_3_vs_10.png"), dpi=200)
    plt.close(fig)


def figure_splits(paired):
    p = paired.sort_values("bal_acc_10").reset_index(drop=True)
    labels = [f"{h} + {a.replace('gemini_', '')}" for h, a in zip(p.held_out_human, p.held_out_ai)]
    y = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, r in p.iterrows():
        ax.plot([r.bal_acc_10, r.bal_acc_3], [i, i], color="#c2c2c2", lw=2, zorder=1)
    ax.scatter(p.bal_acc_10, y, s=60, color=C10, edgecolor="white", linewidth=2, zorder=2, label="10 features vote")
    ax.scatter(p.bal_acc_3, y, s=60, color=C3, edgecolor="white", linewidth=2, zorder=3, label="3 features vote")
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_xlim(0.45, 1.03)
    ax.axvline(0.5, color="#c2c2c2", lw=1, ls="--")
    ax.text(0.505, len(p) - 0.4, "chance", fontsize=8, color=INK2)
    ax.set_xlabel("balanced accuracy on the held-out pair", color=INK2)
    better = (p.bal_acc_3 > p.bal_acc_10).sum()
    worse = (p.bal_acc_3 < p.bal_acc_10).sum()
    ax.set_title(f"Per split (held-out human + AI voice): 3 features better in {better}, "
                 f"worse in {worse}, equal in {20 - better - worse} of 20", fontsize=10.5, color=INK)
    ax.grid(axis="x", color=GRID)
    style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_per_split_3_vs_10.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
