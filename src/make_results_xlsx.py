"""Deliverable 2: one Excel workbook with baseline vs improved metrics, per model and per video.

Sheets:
  About                       what each sheet and column means
  Summary                     baseline / best off-the-shelf / improved (test 79 and all 99)
  Per video (all models)      one row per video: every diarizer's DER/JER/speaker count, every
                              ASR system's cpWER/WDER, and baseline vs improved
  Diarization per clip        long format, every system x label version
  ASR per clip                long format, every system (corrected labels; punctuation removed/kept)
  Significance                paired bootstrap 95% CIs for every improvement

Output: results/tables/results_per_model_per_video.xlsx (spreadsheet version of the results tables)
"""
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
OUT = ROOT / "results/tables/results_per_model_per_video.xlsx"

ABOUT = [
    ("Sheet", "Contents"),
    ("Summary", "Baseline vs best off-the-shelf vs improved pipeline. Test = 79 held-out clips (dev = 20 clips used only for tuning). All values in %."),
    ("Per video (all models)", "One row per video. DER_*/JER_*/spk_* = diarization per system (corrected labels); cpWER_*/WDER_* = ASR per system (blank = system not run on that clip, e.g. Saaras on 53 clips); final_* = baseline vs improved pipeline."),
    ("Diarization per clip", "Every diarization system x label version (asgiven = labels as provided; corrected = time-offset corrected; corrected_speech = also without <noise>/<background_speech> segments)."),
    ("ASR per clip", "Every ASR system (corrected labels). punct = removed (headline) or kept."),
    ("Significance", "Paired bootstrap over clips (10,000 resamples): mean change (improved - baseline, negative = better) with 95% CI and clips better/worse."),
    ("", ""),
    ("Systems", ""),
    ("c1 / pyannote-community-1", "pyannote speaker-diarization-community-1"),
    ("p31 / pyannote-3.1", "pyannote speaker-diarization-3.1"),
    ("sortformer", "NVIDIA Streaming Sortformer 4spk-v2"),
    ("c1+bridge", "community-1 + same-speaker pause merging (< 0.75 s)"),
    ("fusion / dover3", "DOVER-Lap fusion of community-1, 3.1 and Sortformer (each with pause merging) = improved diarization"),
    ("saaras", "Sarvam Saaras v4 (API), per diarized speaker chunk"),
    ("saaras-windows", "Saaras v4 on <= 28 s windows with word timestamps, words assigned with the fused diarization"),
    ("indicconformer", "AI4Bharat IndicConformer-600M (CTC), per chunk"),
    ("mms / omni+script / whisper-v3 / whisper-turbo", "Meta MMS-1B; Meta Omnilingual CTC-1B with Indic script repair; OpenAI Whisper large-v3 / turbo"),
    ("", ""),
    ("Metrics", ""),
    ("DER", "diarization error rate (collar 0, overlap scored): missed + false alarm + speaker confusion, / reference speech"),
    ("JER", "Jaccard error rate (mean over speakers)"),
    ("spk", "number of speakers predicted (reference count in n_ref_speakers)"),
    ("cpWER", "concatenated minimum-permutation WER (MeetEval)"),
    ("WDER", "word diarization error rate: share of aligned words given to the wrong speaker"),
    ("WER / CER", "speaker-agnostic word / character error rate"),
]


def style(ws, df_cols):
    bold = Font(bold=True)
    fill = PatternFill("solid", fgColor="E8EEF7")
    for c in ws[1]:
        c.font = bold
        c.fill = fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    for i, col in enumerate(df_cols, 1):
        width = max(10, min(38, len(str(col)) + 2))
        ws.column_dimensions[get_column_letter(i)].width = width


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(T / "final_summary.csv")
    per_video = pd.read_csv(T / "results_per_video.csv")
    diar = pd.read_csv(T / "diar_per_clip.csv")
    diar = diar[["labels", "system", "clip", "language", "split", "clip_len", "der", "der_c025", "miss",
                 "false_alarm", "confusion", "jer", "n_ref_speakers", "n_hyp_speakers", "count_correct"]].copy()
    for c in ["der", "der_c025", "miss", "false_alarm", "confusion", "jer"]:
        diar[c] = (100 * diar[c]).round(2)
    asr = pd.read_csv(T / "asr_per_clip.csv")
    asr = asr[asr["labels"] == "corrected"][["system", "punct", "clip", "language", "split", "in_saaras_subset",
                                             "ref_words", "cpwer", "wer", "cer", "wder"]].copy()
    for c in ["cpwer", "wer", "cer", "wder"]:
        asr[c] = (100 * asr[c]).round(2)
    sig = pd.read_csv(T / "significance.csv")
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        pd.DataFrame(ABOUT[1:], columns=ABOUT[0]).to_excel(xw, sheet_name="About", index=False)
        summary.round(2).to_excel(xw, sheet_name="Summary", index=False)
        per_video.round(2).to_excel(xw, sheet_name="Per video (all models)", index=False)
        diar.to_excel(xw, sheet_name="Diarization per clip", index=False)
        asr.to_excel(xw, sheet_name="ASR per clip", index=False)
        sig.round(2).to_excel(xw, sheet_name="Significance", index=False)
        for name, df in [("Summary", summary), ("Per video (all models)", per_video), ("Diarization per clip", diar),
                         ("ASR per clip", asr), ("Significance", sig)]:
            style(xw.sheets[name], df.columns)
        ws = xw.sheets["About"]
        ws.column_dimensions["A"].width = 42
        ws.column_dimensions["B"].width = 120
        for row in ws.iter_rows():
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
            if row[0].value in ("Sheet", "Systems", "Metrics"):
                for c in row:
                    c.font = Font(bold=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
