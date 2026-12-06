"""
Human vs AI acoustic feature analysis
Run: python feature_analysis.py
Required: pandas numpy matplotlib seaborn scikit-learn scipy
Install: pip install pandas numpy matplotlib seaborn scikit-learn scipy

Edit DATA_PATH, LABEL_COLUMN, HUMAN_LABEL, AI_LABEL, and FEATURES below.
The ROC threshold is selected on this same dataset (Youden's J), so treat it
as exploratory. Validate the final threshold on a separate speaker-disjoint
test set before claiming detector performance.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import mannwhitneyu

DATA_PATH = "features.csv"
LABEL_COLUMN = "label"
HUMAN_LABEL = "human"
AI_LABEL = "ai"
OUTPUT_DIR = "feature_analysis_output"

FEATURES = [
    "lfcc1_std", "lfcc2_mean", "mfcc6_std", "pause_mean",
    "pause_max", "silence_speech_ratio", "syllable_rate",
    "spec_bandwidth_mean", "spec_centroid_mean", "f0_std",
    "f0_range", "jitter_local", "shimmer_local", "hnr_mean"
]

def bh_adjust(p_values):
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted_sorted = ranked * n / np.arange(1, n + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)
    adjusted = np.empty(n)
    adjusted[order] = adjusted_sorted
    return adjusted

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    required = [LABEL_COLUMN] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()
    human_label = HUMAN_LABEL.strip().lower()
    ai_label = AI_LABEL.strip().lower()
    df = df[df[LABEL_COLUMN].isin([human_label, ai_label])].copy()
    df["target"] = (df[LABEL_COLUMN] == ai_label).astype(int)

    print("Rows:", len(df))
    print("Class counts:")
    print(df[LABEL_COLUMN].value_counts().to_string())

    output = []
    for feature in FEATURES:
        sub = df[[LABEL_COLUMN, "target", feature]].copy()
        sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
        sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
        human = sub.loc[sub.target == 0, feature].to_numpy()
        ai = sub.loc[sub.target == 1, feature].to_numpy()
        if len(human) == 0 or len(ai) == 0:
            print(f"Skipping {feature}: one class has no usable values.")
            continue

        y = sub["target"].to_numpy()
        scores = sub[feature].to_numpy()
        raw_auc = roc_auc_score(y, scores)
        if raw_auc >= 0.5:
            oriented = scores
            direction = "AI tends higher (AI >= Human)"
            reverse = False
        else:
            oriented = -scores
            direction = "AI tends lower (AI <= Human)"
            reverse = True

        auc = roc_auc_score(y, oriented)
        fpr, tpr, thresholds = roc_curve(y, oriented)
        youden = tpr - fpr
        best = np.max(youden)
        candidates = np.flatnonzero(np.isclose(youden, best))
        finite = [i for i in candidates if np.isfinite(thresholds[i])]
        best_i = finite[0] if finite else candidates[0]
        oriented_threshold = thresholds[best_i]
        original_threshold = -oriented_threshold if reverse else oriented_threshold

        # U is calculated with AI as the first sample; delta > 0 means AI values
        # tend to be larger than Human values; delta < 0 means smaller.
        u_stat, p_value = mannwhitneyu(ai, human, alternative="two-sided")
        delta = 2 * u_stat / (len(ai) * len(human)) - 1

        plot_data = sub.copy()
        plot_data["Class"] = plot_data[LABEL_COLUMN].map({
            human_label: "Human", ai_label: "AI"
        })
        plt.figure(figsize=(6.5, 4.5))
        sns.boxplot(data=plot_data, x="Class", y=feature,
                    order=["Human", "AI"])
        sns.stripplot(data=plot_data, x="Class", y=feature,
                      order=["Human", "AI"], color="black",
                      alpha=0.4, size=3)
        plt.title(f"Human vs AI: {feature}")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"boxplot_{feature}.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(5.2, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC: {feature}")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"roc_{feature}.png"), dpi=200)
        plt.close()

        output.append({
            "Feature": feature, "Human_N": len(human), "AI_N": len(ai),
            "AUC": auc, "Raw_AUC_AI_positive": raw_auc,
            "Best_Threshold_Youden": original_threshold,
            "AI_Direction": direction,
            "Sensitivity_at_threshold": tpr[best_i],
            "Specificity_at_threshold": 1 - fpr[best_i],
            "U_Statistic_AI_vs_Human": u_stat,
            "P_Value": p_value,
            "Cliffs_Delta_AI_vs_Human": delta
        })

    results = pd.DataFrame(output)
    results["P_Value_BH_14"] = bh_adjust(results["P_Value"])
    results = results.sort_values("AUC", ascending=False)
    results.to_csv(os.path.join(OUTPUT_DIR, "feature_analysis_results.csv"),
                   index=False)
    print("\nResults:")
    print(results.to_string(index=False))
    print(f"\nSaved outputs in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
