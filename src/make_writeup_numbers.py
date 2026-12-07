"""Write writeup/numbers.tex: every number the LaTeX report quotes, read from results/tables.

Each number becomes a LaTeX macro (e.g. \\derBaseTest), so re-scoring never leaves a stale
number in the text: re-run this script and re-upload numbers.tex to Overleaf.

Usage: uv run python src/make_writeup_numbers.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
OUT = ROOT / "writeup/numbers.tex"


def f1(x):
    return f"{x:.1f}"


def main():
    m = {}
    fs = pd.read_csv(T / "final_summary.csv")
    g = lambda scope, pipe, col: fs[(fs.scope == scope) & (fs.pipeline == pipe)][col].iloc[0]
    for tag, pipe in [("Base", "baseline"), ("Best", "best off-the-shelf"), ("Impr", "improved")]:
        for scope, s in [("test 79", "Test"), ("all 99", "All")]:
            m[f"der{tag}{s}"] = f1(g(scope, pipe, "DER_corrected_%"))
            m[f"derAsgiven{tag}{s}"] = f1(g(scope, pipe, "DER_asgiven_%"))
            m[f"derCollar{tag}{s}"] = f1(g(scope, pipe, "DER_c025_corrected_%"))
            m[f"jer{tag}{s}"] = f1(g(scope, pipe, "JER_%"))
            m[f"spk{tag}{s}"] = f1(g(scope, pipe, "spk_count_acc_%"))
            m[f"cpwer{tag}{s}"] = f1(g(scope, pipe, "cpWER_%"))
            m[f"wer{tag}{s}"] = f1(g(scope, pipe, "WER_%"))
            m[f"cer{tag}{s}"] = f1(g(scope, pipe, "CER_%"))
            m[f"wder{tag}{s}"] = f1(g(scope, pipe, "WDER_%"))
        m[f"cpwer{tag}Saw"] = f1(g("Saaras-words clips (28)", pipe, "cpWER_%"))
        m[f"wer{tag}Saw"] = f1(g("Saaras-words clips (28)", pipe, "WER_%"))

    ds = pd.read_csv(T / "diar_summary.csv")
    d = lambda sysn, col, lab="corrected", scope="test 79": ds[(ds.scope == scope) & (ds.labels == lab) & (ds.system == sysn)][col].iloc[0]
    for sysn, s in [("pyannote-community-1", "Cone"), ("pyannote-3.1", "Pthree"), ("sortformer-4spk-v2", "Sort"),
                    ("pyannote-community-1+bridge0.75", "ConeBridge"), ("dover3", "FusionThree"), ("dover4", "Fusion")]:
        m[f"der{s}"] = f1(d(sysn, "DER_overall_%"))
        m[f"derAsgiven{s}"] = f1(d(sysn, "DER_overall_%", "asgiven"))
        m[f"derCollar{s}"] = f1(d(sysn, "DER_c025_overall_%"))
        m[f"miss{s}"] = f1(d(sysn, "miss_%")); m[f"fa{s}"] = f1(d(sysn, "false_alarm_%"))
        m[f"conf{s}"] = f1(d(sysn, "confusion_%")); m[f"jer{s}"] = f1(d(sysn, "JER_mean_%"))
        m[f"spk{s}"] = f1(d(sysn, "spk_count_acc_%"))

    # DiariZen ran only on the 53-clip subset (Colab): compare systems on exactly those clips
    dpc = pd.read_csv(T / "diar_per_clip.csv")
    dpc = dpc[dpc["labels"] == "corrected"]
    dzc = set(dpc[dpc["system"] == "diarizen-large-s80-v2"]["clip"])
    for split, sp in [("dev", "Dev"), ("test", "Test")]:
        x = dpc[dpc["clip"].isin(dzc) & (dpc["split"] == split)]
        m[f"dzN{sp}"] = str(x[x["system"] == "diarizen-large-s80-v2"].shape[0])
        for sysn, k in [("diarizen-large-s80-v2", "Diarizen"), ("diarizen-large-s80-v2+bridge0.75", "DiarizenBridge"),
                        ("pyannote-community-1", "Cone"), ("dover3", "FusionThree"), ("dover4", "Fusion")]:
            g_ = x[x["system"] == sysn]
            m[f"dz{k}{sp}"] = f1(100 * g_["err_time"].sum() / g_["ref_speech"].sum())
            m[f"dzSpk{k}{sp}"] = f1(100 * g_["count_correct"].mean())

    # IndicConformer on fused-diarization chunks / relabelled chunks (tested on dev, not adopted)
    apc = pd.read_csv(T / "asr_per_clip.csv")
    apc = apc[(apc["labels"] == "corrected") & (apc["punct"] == "removed")]
    spl = pd.read_csv(ROOT / "data/labels/split.csv").set_index("clip")["split"]
    apc = apc.assign(split=apc["clip"].map(spl))
    for sysn, k in [("indicconformer-ctc__pyannote-community-1", "Cone"), ("indicconformer-ctc__dover4", "Fused"),
                    ("indicconformer-ctc+relabel__dover4", "Relabel")]:
        for split, sp in [("dev", "Dev"), ("test", "Test")]:
            x = apc[(apc["system"] == sysn) & (apc["split"] == split)]
            m[f"ic{k}Cp{sp}"] = f1(100 * x["cpwer_errors"].sum() / x["ref_words"].sum())
            m[f"ic{k}Wer{sp}"] = f1(100 * x["wer_errors"].sum() / x["ref_words"].sum())
            m[f"ic{k}Wder{sp}"] = f1(100 * x["wder_errors"].sum() / x["aligned"].sum())

    asum = pd.read_csv(T / "asr_summary.csv")
    a = lambda scope, sysn, col: asum[(asum.scope == scope) & (asum.labels == "corrected") & (asum.punct == "removed") & (asum.system == sysn)][col].iloc[0]
    for sysn, s in [("saaras-v4__pyannote-community-1", "Saaras"), ("indicconformer-ctc__pyannote-community-1", "Indic"),
                    ("mms-1b-all__pyannote-community-1", "Mms"), ("omni-omniASR_CTC_1B_v2__pyannote-community-1", "Omni"),
                    ("omni-omniASR_CTC_1B_v2+script__pyannote-community-1", "OmniScript"),
                    ("whisper-large-v3__pyannote-community-1", "Whisper"), ("whisper-large-v3-turbo__pyannote-community-1", "Turbo"),
                    ("saaras-v4+ovl__pyannote-community-1", "SaarasOvl"), ("saaras-v4+ovlf__pyannote-community-1", "SaarasOvlf"),
                    ("saaras-v4+smooth__pyannote-community-1", "SaarasSmooth")]:
        for col, c in [("cpWER_%", "cpwer"), ("WER_%", "wer"), ("CER_%", "cer"), ("WDER_%", "wder")]:
            m[f"{c}{s}Sub"] = f1(a("saaras subset", sysn, col))
    for sysn, s in [("indicconformer-ctc__pyannote-community-1", "Indic"), ("mms-1b-all__pyannote-community-1", "Mms"),
                    ("omni-omniASR_CTC_1B_v2__pyannote-community-1", "Omni"),
                    ("omni-omniASR_CTC_1B_v2+script__pyannote-community-1", "OmniScript"),
                    ("whisper-large-v3__pyannote-community-1", "Whisper"), ("mms-1b-all-words__pyannote-community-1", "MmsWords")]:
        m[f"cpwer{s}All"] = f1(a("all available", sysn, "cpWER_%"))
        m[f"cer{s}All"] = f1(a("all available", sysn, "CER_%"))
    m["punctSaaras"] = f1(asum[(asum.scope == "saaras subset") & (asum.labels == "corrected") & (asum.punct == "kept") & (asum.system == "saaras-v4__pyannote-community-1")]["WER_%"].iloc[0] - float(m["werSaarasSub"]))

    sg = pd.read_csv(T / "significance.csv")
    s = lambda metric, col, scope="test": sg[(sg.metric == metric) & (sg.scope == scope)][col].iloc[0]
    for metric, k in [("DER (corrected)", "Der"), ("DER (asgiven)", "DerAsgiven"), ("JER (corrected)", "Jer"),
                      ("cpWER (open-source, routed vs MMS)", "Route"), ("WER (Saaras-words clips)", "SawWer"),
                      ("CER (Saaras-words clips)", "SawCer"), ("WDER (Saaras-words clips)", "SawWder"),
                      ("cpWER (Saaras-words clips)", "SawCpwer")]:
        m[f"sig{k}"] = f1(s(metric, "diff_pp")); m[f"sig{k}Lo"] = f1(s(metric, "ci95_lo_pp"))
        m[f"sig{k}Hi"] = f1(s(metric, "ci95_hi_pp")); m[f"sig{k}Better"] = str(int(s(metric, "better")))
        m[f"sig{k}Worse"] = str(int(s(metric, "worse"))); m[f"sig{k}N"] = str(int(s(metric, "clips")))

    fo = pd.read_csv(T / "failure_by_ov_bin.csv")
    for b, k in zip(fo.ov_bin, ["A", "B", "C", "D"]):
        m[f"derOv{k}"] = f1(fo[fo.ov_bin == b].DER_mean.iloc[0])
    fsb = pd.read_csv(T / "failure_by_spk_bin.csv")
    m["derFivePlus"] = f1(fsb.DER_mean.iloc[-1]); m["wderFivePlus"] = f1(fsb.WDER_mean.iloc[-1])
    txt = (T / "failure_analysis.txt").read_text()
    import re
    mm = re.search(r"overlap regions: ([\d.]+)%.*?regions: ([\d.]+)%", txt)
    m["derInOverlap"], m["derOutOverlap"] = mm.group(1), mm.group(2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% generated by src/make_writeup_numbers.py from results/tables -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(m)} numbers)")


if __name__ == "__main__":
    main()
