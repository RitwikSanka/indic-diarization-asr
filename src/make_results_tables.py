"""Deliverable 2 as pictures: per-video results tables rendered to PDF and PNG pages.

Tables (all on time-corrected labels unless stated; values in %; '--' = system not run on that clip):
  1. Baseline vs. improved per video: DER (corrected and original labels), cpWER, WDER.
  2. Diarization per model per video: DER of every diarizer, reference vs. predicted speaker count.
  3. ASR per model per video: cpWER of every ASR system (with community-1 diarization; Saaras
     windows with the fused diarization).
Each table ends with an overall row (time-weighted DER, word-weighted cpWER/WDER).

Outputs: deliverables/02_Results_tables/Results_tables.pdf and page_<n>.png
Usage: uv run python src/make_results_tables.py
"""
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
W = ROOT / "writeup"
OUT = ROOT / "deliverables/02_Results_tables"

DIAR = [("pyannote-community-1", "community-1"), ("pyannote-3.1", "pyannote 3.1"),
        ("sortformer-4spk-v2", "Sortformer"), ("diarizen-large-s80-v2", "DiariZen"),
        ("pyannote-community-1+bridge0.75", "c-1 + merging"), ("dover3", "Fusion of 3"), ("dover4", "Fusion of 4 (proposed)")]
ASR = [("saaras-v4__pyannote-community-1", "Saaras"), ("saaras-v4-words__dover4", "Saaras windows"),
       ("indicconformer-ctc__pyannote-community-1", "IndicConformer"),
       ("omni-omniASR_LLM_3B_v2__pyannote-community-1", "Omni LLM-3B"),
       ("omni-omniASR_LLM_1B_v2__pyannote-community-1", "Omni LLM-1B"),
       ("mms-1b-all__pyannote-community-1", "MMS-1B"),
       ("omni-omniASR_CTC_1B_v2+script__pyannote-community-1", "Omni CTC + script"),
       ("whisper-large-v3__pyannote-community-1", "Whisper v3"),
       ("whisper-large-v3-turbo__pyannote-community-1", "Whisper turbo")]
LANG = {"Bengali": "bn", "Gujarati": "gu", "Hindi": "hi", "Kannada": "kn", "Malayalam": "ml", "Marathi": "mr",
        "Odia": "or", "Punjabi": "pa", "Tamil": "ta", "Telugu": "te"}


def esc(s):
    return str(s).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def num(x):
    return "--" if pd.isna(x) else f"{x:.1f}"


def longtable(title, cols, rows, overall, note):
    spec = "ll" + "r" * (len(cols) - 2)
    head = " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\"
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    over = " & ".join(overall) + " \\\\"
    return (f"\\section*{{{title}}}\n{{\\footnotesize {note}}}\n\n"
            f"\\begin{{longtable}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n\\endhead\n"
            f"{body}\n\\midrule\n{over}\n\\bottomrule\n\\end{{longtable}}\n\\clearpage\n")


def main():
    d = pd.read_csv(T / "diar_per_clip.csv")
    a = pd.read_csv(T / "asr_per_clip.csv")
    f = pd.read_csv(T / "final_per_video.csv")
    dc = d[d["labels"] == "corrected"]
    ac = a[(a["labels"] == "corrected") & (a["punct"] == "removed")]
    diar_sys = [(s, n) for s, n in DIAR if s in set(dc["system"])]
    asr_sys = [(s, n) for s, n in ASR if s in set(ac["system"])]
    clips = f.sort_values(["language", "clip"])
    vid = lambda c: esc(c.rsplit("_", 2)[0])

    # 1. baseline vs improved
    rows = []
    for _, r in clips.iterrows():
        rows.append([vid(r["clip"]), LANG[r["language"]] + ("" if r["split"] == "test" else "*"),
                     num(100 * r["DER_base_corrected"]), num(100 * r["DER_impr_corrected"]),
                     num(100 * r["DER_base_asgiven"]), num(100 * r["DER_impr_asgiven"]),
                     num(100 * r["cpWER_base"]), num(100 * r["cpWER_impr"]),
                     num(100 * r["WDER_base"]), num(100 * r["WDER_impr"])])
    fs = pd.read_csv(T / "final_summary.csv").set_index(["scope", "pipeline"])
    g = lambda p, c: num(fs.loc[("all 99", p), c])
    overall = ["\\textbf{All 99 clips}", "", g("baseline", "DER_corrected_%"), g("improved", "DER_corrected_%"),
               g("baseline", "DER_asgiven_%"), g("improved", "DER_asgiven_%"), g("baseline", "cpWER_%"),
               g("improved", "cpWER_%"), g("baseline", "WDER_%"), g("improved", "WDER_%")]
    t1 = longtable("Table 1. Baseline vs.\\ proposed pipeline, per video",
                   ["Video", "Lang", "DER base", "DER prop.", "DER orig.\\ base", "DER orig.\\ prop.",
                    "cpWER base", "cpWER prop.", "WDER base", "WDER prop."], rows, overall,
                   "Baseline: pyannote community-1; Saaras v4 where available, otherwise MMS-1B. Proposed: pause merging + "
                   "DOVER-Lap fusion of 4 diarizers (3 where DiariZen was not run); Saaras on longer windows where run, otherwise language-routed open ASR (IndicConformer). "
                   "DER on time-corrected labels; ``orig.'' = original labels. * = dev clip (used for tuning). Values in \\%.")

    # 2. diarization per model
    rows = []
    for _, r in clips.iterrows():
        c = r["clip"]
        x = dc[dc["clip"] == c].set_index("system")
        row = [vid(c), LANG[r["language"]] + ("" if r["split"] == "test" else "*")]
        row += [num(100 * x.loc[s, "der"]) if s in x.index else "--" for s, _ in diar_sys]
        row += [str(int(x.loc["pyannote-community-1", "n_ref_speakers"])),
                str(int(x.loc["pyannote-community-1", "n_hyp_speakers"])), str(int(x.loc["dover4", "n_hyp_speakers"]))]
        rows.append(row)
    ov = ["\\textbf{All 99 clips}", ""]
    for s, _ in diar_sys:
        x = dc[dc["system"] == s]
        ov.append(num(100 * x["err_time"].sum() / x["ref_speech"].sum()))
    ov += ["", "", ""]
    t2 = longtable("Table 2. Diarization DER per model, per video",
                   ["Video", "Lang"] + [n for _, n in diar_sys] + ["Spk ref", "Spk c-1", "Spk fusion"], rows, ov,
                   "DER (\\%) on time-corrected labels, collar 0, overlap scored. Spk = number of speakers (reference, "
                   "community-1, fusion). Overall row: total error time / total reference speech.")

    # 3. ASR per model
    rows = []
    for _, r in clips.iterrows():
        c = r["clip"]
        x = ac[ac["clip"] == c].set_index("system")
        row = [vid(c), LANG[r["language"]] + ("" if r["split"] == "test" else "*")]
        row += [num(100 * x.loc[s, "cpwer"]) if s in x.index else "--" for s, _ in asr_sys]
        rows.append(row)
    ov = ["\\textbf{All available}", ""]
    for s, _ in asr_sys:
        x = ac[ac["system"] == s]
        ov.append(num(100 * x["cpwer_errors"].sum() / x["ref_words"].sum()))
    t3 = longtable("Table 3. ASR cpWER per model, per video",
                   ["Video", "Lang"] + [n for _, n in asr_sys], rows, ov,
                   "cpWER (\\%), time-corrected labels, punctuation removed. Saaras ran on a 53-clip subset (windows: 28 clips); "
                   "``--'' = not run on that clip. Overall rows are word-weighted over the clips each system covers, so they are "
                   "comparable only on common clips (see the report).")

    tex = ("\\documentclass[9pt]{extarticle}\n\\usepackage[a4paper,landscape,margin=1.2cm]{geometry}\n"
           "\\usepackage{booktabs,longtable}\n\\pagestyle{plain}\n\\setlength{\\LTpre}{2pt}\n"
           "\\begin{document}\n" + t1 + t2 + t3 + "\\end{document}\n")
    (W / "results_tables.tex").write_text(tex)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "results_tables.tex"], cwd=W, capture_output=True)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "results_tables.tex"], cwd=W, capture_output=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()
    (OUT / "Results_tables.pdf").write_bytes((W / "results_tables.pdf").read_bytes())
    subprocess.run(["pdftoppm", "-r", "110", "-png", str(OUT / "Results_tables.pdf"), str(OUT / "page")], check=True)
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
