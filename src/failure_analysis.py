"""Failure analysis: which clip properties go with high diarization / ASR error?

Per clip (time-corrected labels, best systems): number of reference speakers, overlap share,
clip length, language, label offset, share of tag-only segments, and the errors. Also DER
inside overlap regions vs single-speaker regions (pyannote community-1 + bridging).

Outputs results/tables/failure_by_*.csv and results/tables/worst_clips.csv; prints a summary.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from score_diarization import load_reference, load_rttm

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
SYS = "pyannote-community-1+bridge0.75"


def overlap_timeline(ann: Annotation) -> Timeline:
    return ann.get_overlap()


def main() -> None:
    refs = load_reference("corrected")
    hyps = {}
    for f in (ROOT / "results/diar" / SYS).glob("*.rttm"):
        if not f.name.endswith(".exclusive.rttm"):
            hyps.update(load_rttm(f))
    lengths = {r["clip"]: float(r["clip_len"]) for r in csv.DictReader(open(ROOT / "results/offsets.csv"))}
    offs = {r["clip"]: float(r["offset"]) for r in csv.DictReader(open(ROOT / "results/offsets.csv"))}
    segs = pd.read_csv(ROOT / "data/labels/corrected/segments.csv")
    tag_only = segs["text"].str.fullmatch(r"\s*(<[^>]*>\s*)+")
    fv = pd.read_csv(T / "final_per_video.csv")

    rows = []
    der_ov = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    der_single = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    for clip, L in lengths.items():
        ref, hyp = refs[clip], hyps.get(clip, Annotation())
        ov = overlap_timeline(ref)
        speech = ref.get_timeline().support()
        ov_dur = sum(s.duration for s in ov.support())
        single = speech.extrude(ov)
        if ov_dur > 0:
            der_ov(ref, hyp, uem=ov.support())
        if single.duration() > 0:
            der_single(ref, hyp, uem=single.support())
        s = segs[segs["clip"] == clip]
        rows.append({"clip": clip, "n_speakers": len(ref.labels()), "len_s": L,
                     "overlap_%": 100 * ov_dur / max(speech.duration(), 1e-9),
                     "offset_s": offs[clip], "tag_only_%": 100 * tag_only[s.index].mean(),
                     "short_turns_%": 100 * ((s["end"] - s["start"]) < 1.0).mean()})
    d = pd.DataFrame(rows).merge(fv, on="clip")
    d["spk_bin"] = pd.cut(d["n_speakers"], [0, 2, 3, 4, 20], labels=["2", "3", "4", "5+"])
    d["ov_bin"] = pd.cut(d["overlap_%"], [-1, 3, 6, 10, 100], labels=["<3%", "3-6%", "6-10%", ">10%"])
    d["len_bin"] = pd.cut(d["len_s"], [0, 120, 600, 3000], labels=["<2 min", "2-10 min", ">10 min"])

    def g(col):
        x = d.groupby(col, observed=True).agg(clips=("clip", "count"), DER_mean=("DER_impr_corrected", "mean"),
                                              cpWER_mean=("cpWER_impr", "mean"), WDER_mean=("WDER_impr", "mean"),
                                              spk_count_correct=("spk_hyp", lambda s: None)).drop(columns="spk_count_correct")
        x[["DER_mean", "cpWER_mean", "WDER_mean"]] *= 100
        x.round(1).to_csv(T / f"failure_by_{col}.csv")
        return x.round(1)
    print("By number of reference speakers:\n", g("spk_bin"))
    print("\nBy overlap share:\n", g("ov_bin"))
    print("\nBy clip length:\n", g("len_bin"))
    print(f"\nDER inside overlap regions: {100*abs(der_ov):.1f}%   vs single-speaker regions: {100*abs(der_single):.1f}%")
    print(f"Spearman DER vs n_speakers {d['DER_impr_corrected'].corr(d['n_speakers'], method='spearman'):.2f}, "
          f"vs overlap {d['DER_impr_corrected'].corr(d['overlap_%'], method='spearman'):.2f}, "
          f"vs short turns {d['DER_impr_corrected'].corr(d['short_turns_%'], method='spearman'):.2f}")
    sc = d.assign(spk_err=d["spk_hyp"] - d["spk_ref"])
    print("\nSpeaker count error (hyp - ref):", sc["spk_err"].value_counts().sort_index().to_dict())
    worst = d.sort_values("DER_impr_corrected", ascending=False).head(12)[
        ["clip", "language", "n_speakers", "spk_hyp", "overlap_%", "len_s", "short_turns_%", "DER_impr_corrected", "cpWER_impr", "asr_impr"]]
    worst.round(3).to_csv(T / "worst_clips.csv", index=False)
    print("\nWorst clips by DER:\n", worst.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
