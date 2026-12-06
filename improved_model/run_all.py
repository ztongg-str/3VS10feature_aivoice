"""
Re-run every experiment in order and draw the summary comparison figure.

Run (from this folder):
    ..\\.venv\\Scripts\\python.exe run_all.py
All outputs -> outputs/, full log -> logs/experiment_log.txt (appended).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import exp1_speaker_holdout
import exp2_pause_zero_investigation
import exp3_correlation_selection
import exp4_updated_model
import exp5_duplicates_only
from common import BLUE, INK, INK2, ORANGE, OUT_DIR, get_logger

log = get_logger("run_all")


def speaker_figure():
    prev = pd.read_csv(os.path.join(OUT_DIR, "exp1_previous_model_by_speaker.csv"), index_col=0)
    upd = pd.read_csv(os.path.join(OUT_DIR, "exp4_updated_model_by_speaker.csv"), index_col=0)
    order = ["devit", "limhak", "meng", "tong",
             "gemini_V1", "gemini_V2", "gemini_V3", "gemini_V4", "gemini_V5"]
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    b1 = ax.bar(x - w / 2 - 0.01, prev.loc[order, "mean"], w, color=ORANGE, label="Previous model")
    b2 = ax.bar(x + w / 2 + 0.01, upd.loc[order, "mean"], w, color=BLUE, label="Updated model")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axvline(3.5, color="#c2c2c2", lw=1)
    ax.text(1.5, 1.09, "Human speakers (held out)", ha="center", color=INK, fontsize=9)
    ax.text(6, 1.09, "AI voices (held out)", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, order, color=INK2)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_ylabel("accuracy on the held-out speaker", color=INK2)
    ax.set_title("Accuracy per unseen speaker, previous vs updated model", fontsize=11, color=INK)
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "comparison_by_speaker.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    log.info("run_all.py: running exp1 -> exp5")
    exp1_speaker_holdout.main()
    exp2_pause_zero_investigation.main()
    exp3_correlation_selection.main()
    exp4_updated_model.main()
    exp5_duplicates_only.main()
    speaker_figure()
    log.info("run_all.py: finished; figures and CSVs in outputs/")
