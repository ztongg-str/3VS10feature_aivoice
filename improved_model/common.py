"""
Shared helpers for the improved Human-vs-AI experiments.

Nothing here writes to the original dataset. features.csv is only READ, and its
SHA-256 hash is logged before and after every experiment to prove it was not changed.
"""
import hashlib
import logging
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "..", "features.csv")      # original, read-only
OUT_DIR = os.path.join(HERE, "outputs")
LOG_DIR = os.path.join(HERE, "logs")
LOG_PATH = os.path.join(LOG_DIR, "experiment_log.txt")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# The 14 features from step 1, minus the 4 the user asked to exclude
# (HNR, jitter, F0 range, shimmer). This is the "previous model" feature set.
EXCLUDED = ["hnr_mean", "jitter_local", "f0_range", "shimmer_local"]
CANDIDATES = [
    "lfcc1_std", "lfcc2_mean", "mfcc6_std",            # the 3 cepstral features (always kept)
    "spec_bandwidth_mean", "syllable_rate", "pause_mean", "pause_max",
    "silence_speech_ratio", "spec_centroid_mean", "f0_std",
]
FORCED_KEEP = ["lfcc1_std", "lfcc2_mean", "mfcc6_std"]
# Pause-family features are undefined (not "0 seconds") when no pause was detected.
PAUSE_FAMILY = ["pause_mean", "pause_max", "silence_speech_ratio"]
CORR_THRESHOLD = 0.85     # |Spearman r| at or above this = redundant pair (same rule as step 2)

# Colors (dataviz reference palette)
BLUE, ORANGE, GRAY_MID = "#257de0", "#f47230", "#efefef"
INK, INK2 = "#191919", "#666666"


# ---------------------------------------------------------------- logging
def get_logger(name):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_run_start(log, script):
    log.info("=" * 70)
    log.info(f"START {script}  (python {sys.version.split()[0]}, "
             f"pandas {pd.__version__}, numpy {np.__version__})")
    log.info(f"features.csv sha256 = {sha256(DATA_PATH)}")


def log_run_end(log, script, start_hash):
    end_hash = sha256(DATA_PATH)
    log.info(f"features.csv sha256 = {end_hash}  "
             f"({'UNCHANGED' if end_hash == start_hash else 'CHANGED!'})")
    log.info(f"END {script}")


# ---------------------------------------------------------------- data
def speaker_of(file_name):
    """Speaker ID from the file name (there is no speaker column).
    Human: NN_real_<name>.wav  -> <name> (lower case)
    AI:    gemini_V<k>_NN.wav  -> gemini_V<k>
    """
    m = re.match(r"^\d+_real_(\w+)\.wav$", file_name)
    if m:
        return m.group(1).lower()
    m = re.match(r"^gemini_(V\d+)_\d+\.wav$", file_name)
    if m:
        return "gemini_" + m.group(1)
    raise ValueError(f"Cannot parse speaker from {file_name}")


def load_data():
    df = pd.read_csv(DATA_PATH).copy()          # .copy(): we never write back
    df["label"] = df["label"].str.strip().str.lower()
    df["speaker"] = df["file_name"].map(speaker_of)
    df["y"] = (df["label"] == "ai").astype(int)  # AI = positive class
    return df


def pause_as_missing(df):
    """Return a COPY where pause-family values are NaN when n_pauses == 0.
    The CSV is untouched; this only changes how the model reads those rows."""
    d = df.copy()
    d.loc[d["n_pauses"] == 0, PAUSE_FAMILY] = np.nan
    return d


def speaker_folds(df):
    """Every (held-out human speaker, held-out AI voice) pair."""
    humans = sorted(df.loc[df.y == 0, "speaker"].unique())
    ais = sorted(df.loc[df.y == 1, "speaker"].unique())
    for h in humans:
        for a in ais:
            test = df["speaker"].isin([h, a]).to_numpy()
            yield h, a, ~test, test


# ---------------------------------------------------------------- rule model
def fit_rule(x, y):
    """One-feature threshold rule fitted with Youden's J (same method as
    feature_analysis.py). NaNs are ignored. Returns dict(direction, threshold, auc)."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    raw = roc_auc_score(y, x)
    sign = 1.0 if raw >= 0.5 else -1.0
    fpr, tpr, thr = roc_curve(y, sign * x)
    j = tpr - fpr
    cands = np.flatnonzero(np.isclose(j, j.max()))
    finite = [i for i in cands if np.isfinite(thr[i])]
    i = finite[0] if finite else cands[0]
    return {"sign": sign, "thr": thr[i], "auc": max(raw, 1 - raw)}


def rule_votes(x, rule):
    """1 = AI, 0 = Human, NaN = abstain (missing value)."""
    v = (rule["sign"] * x >= rule["thr"]).astype(float)
    v[np.isnan(x)] = np.nan
    return v


class VoteModel:
    """Majority vote of one-feature rules. AI only if more than half of the
    non-abstaining rules say AI (a tie counts as Human)."""

    def __init__(self, features):
        self.features = list(features)

    def fit(self, X, y):
        self.rules = {f: fit_rule(X[f].to_numpy(float), y) for f in self.features}
        return self

    def vote_fraction(self, X):
        V = np.column_stack([rule_votes(X[f].to_numpy(float), self.rules[f])
                             for f in self.features])
        return np.nanmean(V, axis=1)

    def predict(self, X):
        return (self.vote_fraction(X) > 0.5).astype(int)


# ---------------------------------------------------------------- feature selection
def select_features(train, log=None, threshold=CORR_THRESHOLD):
    """Correlation pruning on TRAINING rows only.
    1. Spearman |r| among candidates (pairwise-complete, so NaN pause values are skipped).
    2. Walk pairs from the most to the least correlated. If |r| >= threshold and both
       features are still in the set, drop the one with the lower training AUC.
       The 3 forced cepstral features are never dropped.
    Returns (kept, dropped list of (feature, partner, r, reason))."""
    X = train[CANDIDATES]
    y = train["y"].to_numpy()
    corr = X.corr(method="spearman")
    auc = {f: fit_rule(X[f].to_numpy(float), y)["auc"] for f in CANDIDATES}
    pairs = []
    for i, a in enumerate(CANDIDATES):
        for b in CANDIDATES[i + 1:]:
            pairs.append((abs(corr.loc[a, b]), a, b, corr.loc[a, b]))
    pairs.sort(reverse=True)
    kept, dropped = set(CANDIDATES), []
    for absr, a, b, r in pairs:
        if absr < threshold:
            break
        if a not in kept or b not in kept:
            continue
        fa, fb = a in FORCED_KEEP, b in FORCED_KEEP
        if fa and fb:
            continue                                  # both forced: keep both
        if fa or fb:
            loser, winner = (b, a) if fa else (a, b)
            why = "partner is a forced cepstral feature"
        else:
            loser, winner = (a, b) if auc[a] < auc[b] else (b, a)
            why = f"lower train AUC ({auc[loser]:.3f} vs {auc[winner]:.3f})"
        kept.discard(loser)
        dropped.append((loser, winner, r, why))
    kept = [f for f in CANDIDATES if f in kept]
    return kept, dropped, corr, auc


# ---------------------------------------------------------------- metrics
def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"TP": int(((y == 1) & (p == 1)).sum()), "TN": int(((y == 0) & (p == 0)).sum()),
            "FP": int(((y == 0) & (p == 1)).sum()), "FN": int(((y == 1) & (p == 0)).sum())}


def metrics_from_counts(c):
    tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
    n = tp + tn + fp + fn
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {**c, "N": n, "Accuracy": (tp + tn) / n, "Precision": prec,
            "Recall": rec, "Specificity": spec, "F1": f1,
            "Balanced_acc": (rec + spec) / 2}


def run_speaker_cv(df, make_model, select=None, log=None, tag=""):
    """Leave-one-human-speaker + one-AI-voice-out, over all 20 pairs.
    make_model(features) -> model with fit/predict. select(train) -> features.
    Returns (per-fold DataFrame, per-test-prediction DataFrame)."""
    folds, preds = [], []
    for h, a, tr, te in speaker_folds(df):
        train, test = df[tr], df[te]
        # leakage guard: no speaker in both sets
        assert not set(train.speaker) & set(test.speaker)
        feats = select(train) if select else CANDIDATES
        model = make_model(feats).fit(train[feats], train["y"].to_numpy())
        p = model.predict(test[feats])
        m = metrics_from_counts(confusion(test["y"], p))
        folds.append({"held_out_human": h, "held_out_ai": a,
                      "n_train": int(tr.sum()), "n_test": int(te.sum()),
                      "features": "|".join(feats), **m})
        preds.append(pd.DataFrame({"held_out_human": h, "held_out_ai": a,
                                   "file_name": test.file_name, "speaker": test.speaker,
                                   "y": test["y"], "pred": p}))
        if log:
            log.info(f"{tag} fold human={h:7s} ai={a}: n_test={m['N']:2d} "
                     f"TP={m['TP']} TN={m['TN']} FP={m['FP']} FN={m['FN']} "
                     f"acc={m['Accuracy']:.3f} bal_acc={m['Balanced_acc']:.3f} "
                     f"features={len(feats)}")
    return pd.DataFrame(folds), pd.concat(preds, ignore_index=True)


def summarise(preds):
    """Pooled metrics over every test decision from every fold."""
    return metrics_from_counts(confusion(preds["y"], preds["pred"]))


def fmt_metrics(m):
    return (f"TP={m['TP']} TN={m['TN']} FP={m['FP']} FN={m['FN']} | "
            f"Acc={m['Accuracy']:.3f} Prec={m['Precision']:.3f} Rec={m['Recall']:.3f} "
            f"F1={m['F1']:.3f} Spec={m['Specificity']:.3f} BalAcc={m['Balanced_acc']:.3f}")


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- plotting
def plot_confusion(m, title, path, subtitle=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#519ced", "#1757ac"])
    M = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    rowpct = M / M.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(rowpct, cmap=cmap, vmin=0, vmax=1)
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ink = "#ffffff" if rowpct[i, j] > 0.55 else INK
            ax.text(j, i, f"{names[i][j]}\n{M[i, j]}\n({rowpct[i, j]:.0%} of row)",
                    ha="center", va="center", color=ink, fontsize=11)
    ax.set_xticks([0, 1], ["Predicted Human", "Predicted AI"], color=INK2)
    ax.set_yticks([0, 1], ["Actual Human", "Actual AI"], color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title + ("\n" + subtitle if subtitle else ""), fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
