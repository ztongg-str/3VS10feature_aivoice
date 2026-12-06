"""
Experiment 2 - Why do many human clips have pause_mean == 0 ?

Part A (features.csv only):
  * Is pause_mean == 0 always the same rows as n_pauses == 0?
  * Which speakers? Is it explained by clip duration?
  * Do the zero-pause clips differ in loudness dynamics (mfcc1_std / lfcc1_std),
    which is what a silence detector depends on?
  * What is the smallest detected pause and the time step?

Part B (raw audio - only tong's 10 WAV files are available on this machine):
  * Re-run a standard "relative-to-peak dB" silence detector at several thresholds
    and compare with the CSV (trimmed duration and n_pauses).
  * Measure each clip's noise floor (10th percentile frame level vs the loudest frame).

The original feature-extraction code is NOT available, so Part B is a
reconstruction, not the original detector. It is evidence, not proof.

Run:  python exp2_pause_zero_investigation.py [path/to/tong_wav_folder]
"""
import glob
import os
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from common import (BLUE, DATA_PATH, INK, INK2, ORANGE, OUT_DIR, get_logger, load_data,
                    log_run_end, log_run_start, sha256)

TONG_DIR = (sys.argv[1] if len(sys.argv) > 1 else
            r"C:/Users/U-ser/Downloads/drive-download-20261128T135945Z-1-001")
FRAME_S, HOP_S = 0.064, 0.016     # analysis window for our re-implementation
MIN_PAUSE_S = 0.16                # = smallest pause found in features.csv
TOP_DB_GRID = [20, 25, 30, 35, 40]

log = get_logger("exp2")


# ------------------------------------------------------------------ Part A
def part_a(df):
    z = df.pause_mean == 0
    log.info(f"pause_mean==0: {int(z.sum())} clips "
             f"({int((z & (df.y == 0)).sum())} human, {int((z & (df.y == 1)).sum())} AI)")
    same = ((df.n_pauses == 0) == z).all()
    log.info(f"pause_mean==0 rows identical to n_pauses==0 rows: {same}")
    log.info("On those rows pause_max==0: %s, silence_speech_ratio==0: %s" % (
        bool((df.loc[z, 'pause_max'] == 0).all()), bool((df.loc[z, 'silence_speech_ratio'] == 0).all())))

    by_spk = pd.crosstab(df.speaker, z.map({True: "zero", False: "non_zero"}))
    log.info("Zero pause_mean by speaker:\n" + by_spk.to_string())
    by_spk.to_csv(os.path.join(OUT_DIR, "exp2_zero_pause_by_speaker.csv"))

    zfiles = df.loc[z, "file_name"].tolist()
    log.info("Zero-pause files: " + ", ".join(zfiles))

    nz = df.loc[df.pause_max > 0, "pause_max"]
    steps = nz / 0.032
    log.info(f"Smallest non-zero pause_max = {nz.min():.3f}s; all pause_max are whole multiples "
             f"of 0.032 s: {bool(np.allclose(steps, steps.round(), atol=1e-6))} "
             f"-> detector uses 32 ms frames and a minimum pause of ~0.16 s (5 frames)")

    # silence_speech_ratio consistency check (calculation sanity)
    p = df[df.n_pauses > 0]
    total = p.pause_mean * p.n_pauses
    implied = total / (p.duration_sec - total)
    log.info(f"Sanity: silence_speech_ratio vs total_pause/(duration-total_pause): "
             f"r={np.corrcoef(p.silence_speech_ratio, implied)[0, 1]:.4f}, "
             f"max abs diff={np.abs(p.silence_speech_ratio - implied).max():.4f} "
             f"-> the three pause features are computed consistently from one pause list")

    h = df[df.y == 0].copy()
    h["zero"] = h.n_pauses == 0
    rows = []
    for c in ["duration_sec", "mfcc1_std", "lfcc1_std", "mfcc1_mean",
              "spec_centroid_mean", "syllable_rate"]:
        a, b = h.loc[h.zero, c], h.loc[~h.zero, c]
        rows.append({"feature": c, "median_zero_pause": a.median(),
                     "median_has_pause": b.median(),
                     "mannwhitney_p": mannwhitneyu(a, b).pvalue})
    comp = pd.DataFrame(rows)
    log.info("Human clips, zero-pause (n=%d) vs has-pause (n=%d):\n%s" % (
        h.zero.sum(), (~h.zero).sum(), comp.round(4).to_string(index=False)))
    comp.to_csv(os.path.join(OUT_DIR, "exp2_zero_vs_nonzero_human.csv"), index=False)

    frames = h.duration_sec / 0.032
    h["duration_on_32ms_grid"] = np.isclose(frames, frames.round(), atol=1e-3)
    log.info("Human clips whose duration is NOT a multiple of 32 ms (different "
             "recording/export path): " + ", ".join(h.loc[~h.duration_on_32ms_grid, "file_name"]))
    log.info("All AI clips on the 32 ms grid: %s" % bool(np.isclose(
        df[df.y == 1].duration_sec / 0.032, (df[df.y == 1].duration_sec / 0.032).round(), atol=1e-3).all()))
    return h


# ------------------------------------------------------------------ Part B
def read_wav_lenient(path):
    """Some of these WAVs have an inconsistent header (block-align field = 2 for
    16-bit stereo), which scipy rejects. Read the fmt/data chunks directly."""
    b = open(path, "rb").read()
    i, fmt, data = 12, None, None
    while i < len(b) - 8:
        cid = b[i:i + 4]
        size = struct.unpack("<I", b[i + 4:i + 8])[0]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", b[i + 8:i + 24])
        elif cid == b"data":
            data = b[i + 8:i + 8 + size]
            break
        i += 8 + size + (size & 1)
    _, ch, sr, _, _, bits = fmt
    assert bits == 16, f"unexpected bit depth {bits}"
    n = len(data) // (2 * ch) * 2 * ch
    y = np.frombuffer(data[:n], dtype="<i2").reshape(-1, ch).astype(float).mean(axis=1)
    return sr, y


def frame_db(y, sr):
    w, h = int(FRAME_S * sr), int(HOP_S * sr)
    n = 1 + (len(y) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    rms = np.sqrt((y[idx] ** 2).mean(axis=1)) + 1e-9
    return 20 * np.log10(rms / rms.max())


def detect(db, top_db):
    """Trim leading/trailing silence, then count internal silent runs >= MIN_PAUSE_S.
    Silence = frame more than top_db below the loudest frame (librosa-style)."""
    speech = db > -top_db
    first, last = np.flatnonzero(speech)[[0, -1]]
    seg = speech[first:last + 1]
    pauses, run = [], 0
    for s in seg:
        if not s:
            run += 1
        elif run:
            pauses.append(run * HOP_S)
            run = 0
    pauses = [p for p in pauses if p >= MIN_PAUSE_S]
    return len(pauses), (last - first + 1) * HOP_S


def part_b(df):
    files = sorted(glob.glob(os.path.join(TONG_DIR, "real_tong_*.wav")))
    if not files:
        log.warning(f"No tong audio found in {TONG_DIR}; skipping Part B")
        return None
    rows, curves = [], {}
    for f in files:
        num = os.path.basename(f)[len("real_tong_"):len("real_tong_") + 2]
        name = f"{num}_real_tong.wav"
        row = df[df.file_name == name].iloc[0]
        sr, y = read_wav_lenient(f)
        db = frame_db(y, sr)
        r = {"file": name, "raw_duration_s": len(y) / sr, "csv_duration_s": row.duration_sec,
             "csv_n_pauses": int(row.n_pauses),
             "noise_floor_p10_dB": np.percentile(db, 10)}
        for t in TOP_DB_GRID:
            n, d = detect(db, t)
            r[f"n_pauses@{t}dB"], r[f"trimmed_dur@{t}dB"] = n, d
        rows.append(r)
        curves[name] = db
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "exp2_tong_audio_redetection.csv"), index=False)
    log.info("Tong audio re-detection (our reconstruction):\n" + res.round(2).to_string(index=False))
    err = (res["trimmed_dur@30dB"] - res["csv_duration_s"]).abs()
    log.info(f"Trimmed duration at 30 dB vs CSV duration: median abs diff = {err.median():.3f}s "
             f"(max {err.max():.3f}s) -> CSV durations are consistent with a ~30 dB "
             f"relative trim")
    return res, curves


def plot(h, b):
    fig, axes = plt.subplots(1, 2 if b else 1, figsize=(11 if b else 5.5, 4.2))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    grp = [h.loc[~h.zero, "mfcc1_std"], h.loc[h.zero, "mfcc1_std"]]
    bp = ax.boxplot(grp, widths=0.5, patch_artist=True, medianprops={"color": INK})
    for patch, c in zip(bp["boxes"], [BLUE, ORANGE]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for k, g in enumerate(grp, start=1):
        ax.scatter(np.full(len(g), k) + np.random.default_rng(0).uniform(-0.08, 0.08, len(g)),
                   g, s=14, color=INK, alpha=0.5, zorder=3)
    ax.set_xticks([1, 2], [f"Pause detected\n(n={len(grp[0])})", f"No pause detected\n(n={len(grp[1])})"])
    ax.set_ylabel("mfcc1_std (loudness variation)", color=INK2)
    ax.set_title("Human clips: no-pause clips have\nsmaller loudness swings", fontsize=10.5, color=INK)
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)
    if b:
        res, curves = b
        ax = axes[1]
        for name, c, lab in [("05_real_tong.wav", BLUE, "tong 05 (CSV: 5 pauses)"),
                             ("10_real_tong.wav", ORANGE, "tong 10 (CSV: 0 pauses)")]:
            t = np.arange(len(curves[name])) * HOP_S
            ax.plot(t, curves[name], color=c, lw=1.2, label=lab)
        ax.axhline(-30, color=INK, ls="--", lw=1)
        ax.text(0.2, -50, "dashed line: silence threshold,\n30 dB below the loudest frame", color=INK, fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_ylim(-60, 2)
        ax.set_xlabel("time (s)", color=INK2)
        ax.set_ylabel("frame level relative to loudest frame (dB)", color=INK2)
        ax.set_title("tong 10's quiet gaps never drop 30 dB below peak,\nso no pause is detected",
                     fontsize=10.5, color=INK)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False)
        ax.grid(axis="y", color="#e7e7e7")
    for a in axes:
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "exp2_pause_zero_evidence.png"), dpi=200)
    plt.close(fig)


def main():
    h0 = sha256(DATA_PATH)
    log_run_start(log, "exp2_pause_zero_investigation.py")
    df = load_data()
    h = part_a(df)
    b = part_b(df)
    plot(h, b)
    log_run_end(log, "exp2_pause_zero_investigation.py", h0)


if __name__ == "__main__":
    main()
