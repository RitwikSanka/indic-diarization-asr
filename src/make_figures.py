"""Figures for the writeup (PNG, 200 dpi, white background, print-friendly).

All numbers are read from results/ so the figures always match the tables.
Colours: validated reference palette (slot 1 blue = improved/highlight, slot 2 orange = baseline
or comparison), grey for context. Every series is also direct-labelled, so colour is never the
only cue.

Outputs results/figures/:
  fig1_label_shift.png        measured label delay per clip (start_sec = 0 vs > 0)
  fig2_der_by_overlap.png     DER rises with the share of overlapping speech
  fig3_asr_models.png         cpWER and CER of every ASR system on the same 53 clips
  fig4_baseline_vs_improved.png  DER (3 label versions) and cpWER, baseline vs improved
  fig5_per_language.png       cpWER per language for the three open ASR models
  fig6_diarizers_by_speakers.png  pyannote community-1 vs Sortformer, clips with <=4 vs 5+ speakers

Usage: uv run python src/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
OUT = ROOT / "results/figures"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 11, "axes.titleweight": "bold"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig1():
    o = pd.read_csv(ROOT / "results/offsets.csv")
    zero, later = o[o.start_sec == 0].best_shift, o[o.start_sec > 0].best_shift
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    bins = np.arange(-0.5, 7.01, 0.25)
    ax.hist([later, zero], bins=bins, stacked=True, color=[ORANGE, BLUE], edgecolor="white", linewidth=1)
    ax.set_xlabel("Measured delay of the labels vs the audio (s)")
    ax.set_ylabel("Clips")
    ax.set_title("Labels run late only in clips that don't start at 0 s", loc="left")
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))  # clip counts: whole numbers only
    ax.text(0.35, ax.get_ylim()[1] * 0.85, f"Clips cut from 0 s: {len(zero)},\nall within ±{zero.abs().max():.1f} s",
            color=BLUE, fontsize=9)
    ax.text(3.0, ax.get_ylim()[1] * 0.55, f"Clips cut later: {len(later)},\nmedian {later.median():.1f} s, max {later.max():.1f} s",
            color=ORANGE, fontsize=9)
    save(fig, "fig1_label_shift.png")


def fig2():
    f = pd.read_csv(T / "failure_by_ov_bin.csv")
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    x = np.arange(len(f))
    ax.bar(x, f.DER_mean, color=[GREY] * (len(f) - 1) + [BLUE], width=0.62)
    for i, v in enumerate(f.DER_mean):
        ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [f"{b.replace('<', 'under ').replace('>', 'over ')}\n{n} clips" for b, n in zip(f.ov_bin, f.clips)])
    ax.set_ylim(0, max(f.DER_mean) * 1.2)
    ax.set_ylabel("Mean DER per clip (%)")
    ax.set_xlabel("Share of overlapping speech in the clip")
    ax.set_title("Diarization error rises with overlap", loc="left")
    save(fig, "fig2_der_by_overlap.png")


def fig3():
    a = pd.read_csv(T / "asr_summary.csv")
    a = a[(a.scope == "saaras subset") & (a.labels == "corrected") & (a.punct == "removed")].set_index("system")
    names = {"saaras-v4__pyannote-community-1": "Saaras v4 (API)",
             "indicconformer-ctc__pyannote-community-1": "IndicConformer-600M (open)",
             "mms-1b-all__pyannote-community-1": "MMS-1B",
             "omni-omniASR_CTC_1B_v2+script__pyannote-community-1": "Omnilingual CTC-1B + script repair",
             "omni-omniASR_CTC_1B_v2__pyannote-community-1": "Omnilingual CTC-1B (raw)",
             "whisper-large-v3__pyannote-community-1": "Whisper large-v3",
             "whisper-large-v3-turbo__pyannote-community-1": "Whisper large-v3-turbo"}
    d = a.loc[list(names)].rename(index=names)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    y = np.arange(len(d))[::-1]
    ax.barh(y + 0.18, d["cpWER_%"], height=0.34, color=BLUE, label="cpWER (words + speakers)")
    ax.barh(y - 0.18, d["CER_%"], height=0.34, color=ORANGE, label="CER (characters)")
    for yi, cp, ce in zip(y, d["cpWER_%"], d["CER_%"]):
        ax.text(cp + 1, yi + 0.18, f"{cp:.1f}", va="center", fontsize=8, color=INK)
        ax.text(ce + 1, yi - 0.18, f"{ce:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, d.index)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Error (%), lower is better. Same 53 clips, pyannote community-1 diarization")
    ax.set_title("Saaras leads; IndicConformer is the best open model", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_asr_models.png")


def fig4():
    s = pd.read_csv(T / "final_summary.csv")
    t = s[s.scope == "test 79"].set_index("pipeline")
    rows = [("DER, labels as given", "DER_asgiven_%"), ("DER, time-corrected labels", "DER_corrected_%"),
            ("DER, corrected, 0.25 s collar", "DER_c025_corrected_%"), ("cpWER", "cpWER_%"), ("WER", "WER_%")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, (lab, col) in enumerate(rows[::-1]):
        b, o, im = t.loc["baseline", col], t.loc["best off-the-shelf", col], t.loc["improved", col]
        ax.plot([min(b, o, im), max(b, o, im)], [i, i], color=GREY, linewidth=2, zorder=1)
        # small vertical offsets so equal values don't hide each other
        ax.scatter([b], [i + 0.16], s=44, color=ORANGE, zorder=2, edgecolor="white", linewidth=1.2)
        ax.scatter([o], [i], s=44, color="#6a4ce2", zorder=3, edgecolor="white", linewidth=1.2)
        ax.scatter([im], [i - 0.16], s=44, color=BLUE, zorder=4, edgecolor="white", linewidth=1.2)
        ax.text(max(b, o, im) + 1.5, i, f"{b:.1f} / {o:.1f} / {im:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(0, 88)
    ax.set_xlabel("Error (%), 79 held-out test clips")
    ax.scatter([], [], color=ORANGE, label="baseline (first benchmark: Saaras / MMS)")
    ax.scatter([], [], color="#6a4ce2", label="best off-the-shelf (Saaras / IndicConformer)")
    ax.scatter([], [], color=BLUE, label="improved (our pipeline)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, frameon=False, fontsize=8)
    ax.set_title("Baseline vs improved pipeline", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_baseline_vs_improved.png")


def fig5():
    b = pd.read_csv(T / "asr_by_language.csv")
    b = b[(b.labels == "corrected") & (b.punct == "removed")].pivot(index="language", columns="system", values="cpWER_%")
    cols = [("indicconformer-ctc__pyannote-community-1", "IndicConformer", BLUE),
            ("mms-1b-all__pyannote-community-1", "MMS-1B", ORANGE),
            ("omni-omniASR_CTC_1B_v2+script__pyannote-community-1", "Omnilingual CTC + script repair", "#00b894")]
    d = b[[c for c, _, _ in cols]].sort_values(cols[0][0])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (lang, r) in enumerate(d.iterrows()):
        ax.plot([r.min(), r.max()], [i, i], color=GREY, linewidth=2, zorder=1)
        for col, lab, c in cols:
            ax.scatter([r[col]], [i], s=40, color=c, zorder=2, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(d)), d.index)
    ax.set_xlabel("cpWER (%), all clips of each language (lower is better)")
    for col, lab, c in cols:
        ax.scatter([], [], color=c, label=lab)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, frameon=False, fontsize=8)
    ax.set_title("IndicConformer is the best open model in every language", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_per_language.png")


def fig6():
    d = pd.read_csv(T / "diar_per_clip.csv")
    d = d[(d["labels"] == "corrected") & (d["split"] == "test")]
    d["grp"] = ["up to 4 speakers" if n <= 4 else "5 or more speakers" for n in d["n_ref_speakers"]]
    systems = [("pyannote-community-1", "pyannote community-1", BLUE), ("sortformer-4spk-v2", "Sortformer 4spk-v2", ORANGE)]
    groups = ["up to 4 speakers", "5 or more speakers"]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    x = np.arange(len(groups))
    for k, (sysname, label, c) in enumerate(systems):
        vals = []
        for gname in groups:
            g = d[(d["system"] == sysname) & (d["grp"] == gname)]
            vals.append(100 * g.err_time.sum() / g.ref_speech.sum())
        ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=c, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.36, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8, color=INK)
    n = [d[(d["system"] == systems[0][0]) & (d["grp"] == gname)].shape[0] for gname in groups]
    ax.set_xticks(x, [f"{gname}\n{k} test clips" for gname, k in zip(groups, n)])
    ax.set_ylabel("DER (%), corrected labels")
    ax.set_ylim(0, 40)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title("Sortformer matches pyannote until its 4-speaker limit", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig6_diarizers_by_speakers.png")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
