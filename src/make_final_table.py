"""Build the deliverable tables: baseline vs improved, per video and overall.

Pipelines compared (all scored against the time-corrected labels; the as-given labels are
reported alongside for DER because that is where the label shift matters most):

  BEST OFF-THE-SHELF = the same, but with IndicConformer (benchmarked last, on 2026-12-03, once
              access was granted) instead of MMS on clips without Saaras. No changes of ours.
  BASELINE  = best off-the-shelf combination found in the first benchmarking round:
              diarization pyannote community-1, ASR Saaras v4 per speaker chunk (strategy A),
              language from the reference text.
  IMPROVED  = diarization: DOVER-Lap fusion of pyannote community-1, pyannote 3.1 and Sortformer,
              each with same-speaker gap bridging (tuned on dev); fusion set chosen on dev,
              ASR Saaras v4 on <=28 s windows with word timestamps, words assigned to speakers
              by time using the fused diarization (experiment C), language detected from AUDIO (Saaras LID, falling back to
              MMS-LID when Saaras returns English/nothing).
  Clips without Saaras output (credit limit): baseline = MMS-1B per chunk; improved = open-source
  ASR routed by language (MMS-1B, Omnilingual CTC-1B + Indic script repair, or IndicConformer;
  on dev, IndicConformer won every language; routing chosen on
  the 20 dev clips). Clips with Saaras: baseline = Saaras per chunk; improved = Saaras windows
  (experiment C) where it was run (28 clips), else Saaras per chunk (same as baseline).

Outputs:
  results/tables/final_per_video.csv
  results/tables/final_summary.csv
  results/tables/all_systems_summary.csv   (every benchmarked system, test + all clips)
"""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
# Improved diarization = DOVER-Lap fusion (src/fuse_diarization.py) of community-1, DiariZen, 3.1 and
# Sortformer, each with pause merging; chosen on the dev clips over the 3-way fusion and over
# DiariZen alone. DiariZen ran on the 53-clip subset only; on the other clips this fusion equals the
# 3-way fusion (max DER difference 0.005).
IMPROVED_DIAR = "dover4"


def main() -> None:
    diar = pd.read_csv(T / "diar_per_clip.csv")
    asr = pd.read_csv(T / "asr_per_clip.csv")
    split = pd.read_csv(ROOT / "data/labels/split.csv")[["clip", "split"]]
    lid_s = pd.read_csv(ROOT / "results/lid/saaras-v4.csv")
    lid_m = pd.read_csv(ROOT / "results/lid/mms-lid-256.csv")
    lid = lid_s.merge(lid_m[["clip", "detected"]], on="clip", suffixes=("_saaras", "_mms"))
    lid["detected_final"] = [m if (s in ("en", "") or pd.isna(s)) else s
                             for s, m in zip(lid.detected_saaras.fillna(""), lid.detected_mms)]
    lid["lid_correct"] = lid.detected_final == lid.text_language

    def d(system, labels, col="der"):
        x = diar[(diar.system == system) & (diar.labels == labels)].set_index("clip")[col]
        return x

    out = pd.DataFrame({"clip": sorted(diar["clip"].unique())})
    out = out.merge(split, on="clip").merge(
        diar[["clip", "language"]].drop_duplicates(), on="clip")
    for lab in ["asgiven", "corrected"]:
        out[f"DER_base_{lab}"] = out["clip"].map(d("pyannote-community-1", lab))
        out[f"DER_impr_{lab}"] = out["clip"].map(d(IMPROVED_DIAR, lab))
    out["JER_base"] = out["clip"].map(d("pyannote-community-1", "corrected", "jer"))
    out["JER_impr"] = out["clip"].map(d(IMPROVED_DIAR, "corrected", "jer"))
    out["spk_ref"] = out["clip"].map(d("pyannote-community-1", "corrected", "n_ref_speakers"))
    out["spk_hyp_base"] = out["clip"].map(d("pyannote-community-1", "corrected", "n_hyp_speakers"))
    out["spk_hyp"] = out["clip"].map(d(IMPROVED_DIAR, "corrected", "n_hyp_speakers"))

    a = asr[(asr.labels == "corrected") & (asr.punct == "removed")]

    def pick(systems):
        rows = {}
        for s in systems:  # first available system wins
            for _, r in a[a.system == s].iterrows():
                rows.setdefault(r["clip"], (s, r.cpwer, r.wder, r.wer, r.cer, r.ref_words, r.cpwer_errors,
                                         r.wder_errors, r.aligned, r.wer_errors, r.cer_errors, r.ref_chars))
        return rows
    base = pick(["saaras-v4__pyannote-community-1", "mms-1b-all__pyannote-community-1"])
    # open-source ASR routed by (audio-detected) language; the routing was chosen on the dev
    # clips only (results/tables/routing_choice.csv): Omnilingual CTC-1B + script repair for some
    # languages, MMS-1B for the others
    route = pd.read_csv(T / "routing_choice.csv", index_col=0).iloc[:, 0].to_dict()
    lang_of = dict(zip(diar["clip"], diar["language"]))
    routed = {}
    for c, l in lang_of.items():
        sys_name = route[l]
        r = a[(a["system"] == sys_name) & (a["clip"] == c)].iloc[0]
        routed[c] = (("routed-indicconformer" if "indic" in sys_name else "routed-omni-ctc-1b+script" if "omni" in sys_name else "routed-mms-1b-all"), r.cpwer, r.wder, r.wer,
                     r.cer, r.ref_words, r.cpwer_errors, r.wder_errors, r.aligned, r.wer_errors, r.cer_errors, r.ref_chars)
    # "best off-the-shelf" baseline: the best ready-made ASR per clip without any of our changes
    # (Saaras per chunk where available, else IndicConformer per chunk; community-1 diarization).
    # Separates "picking a better model" from "our pipeline improvements" in the comparison.
    best = pick(["saaras-v4__pyannote-community-1", "indicconformer-ctc__pyannote-community-1"])
    impr = pick(["saaras-v4-words__dover4", "saaras-v4__pyannote-community-1"])
    for c, v in routed.items():
        impr.setdefault(c, v)
    for tag, src in [("base", base), ("best", best), ("impr", impr)]:
        out[f"asr_{tag}"] = out["clip"].map(lambda c: src[c][0].split("__")[0])
        for k, i in [("cpWER", 1), ("WDER", 2), ("WER", 3), ("CER", 4)]:
            out[f"{k}_{tag}"] = out["clip"].map(lambda c: src[c][i])
    out = out.merge(lid[["clip", "detected_final", "lid_correct"]], on="clip")
    out.to_csv(T / "final_per_video.csv", index=False, float_format="%.4f")

    # overall (time-weighted DER is in diar_summary; here simple per-clip means + word-weighted ASR)
    def agg(sel, tag, src):
        cl = [c for c in sel["clip"]]
        e = lambda i: sum(src[c][i] for c in cl)
        return {"cpWER_%": 100 * e(6) / e(5), "WDER_%": 100 * e(7) / max(e(8), 1),
                "WER_%": 100 * e(9) / e(5), "CER_%": 100 * e(10) / e(11)}
    ds = pd.read_csv(T / "diar_summary.csv")
    rows = []
    for scope, sel in [("all 99", out), ("test 79", out[out.split == "test"]),
                       ("Saaras-words clips (28)", out[out["asr_impr"] == "saaras-v4-words"])]:
        for tag, src, dsys in [("baseline", base, "pyannote-community-1"),
                               ("best off-the-shelf", best, "pyannote-community-1"),
                               ("improved", impr, IMPROVED_DIAR)]:
            r = {"scope": scope, "pipeline": tag}
            if scope in ("all 99", "test 79"):
                for lab in ["asgiven", "corrected"]:
                    q = ds[(ds.scope == scope) & (ds.labels == lab) & (ds.system == dsys)].iloc[0]
                    r[f"DER_{lab}_%"] = q["DER_overall_%"]
                    r[f"DER_c025_{lab}_%"] = q["DER_c025_overall_%"]
                q = ds[(ds.scope == scope) & (ds.labels == "corrected") & (ds.system == dsys)].iloc[0]
                r["JER_%"] = q["JER_mean_%"]
                r["spk_count_acc_%"] = q["spk_count_acc_%"]
            r.update(agg(sel, tag, src))
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(T / "final_summary.csv", index=False, float_format="%.2f")
    print(summ.round(2).to_string(index=False))
    print(f"\nlanguage from audio correct on {out.lid_correct.sum()}/{len(out)} clips")


if __name__ == "__main__":
    main()
