"""Score diarization outputs (RTTM) against the reference labels: DER, JER, speaker count.

Overlap is ALWAYS scored (skip_overlap=False), as the assignment requires.
The scored region is the whole clip, [0, clip length].

Reference versions (data/labels/<version>/ref.rttm):
  asgiven            labels exactly as provided (minus 2 broken segments, trimmed to the clip)
  corrected          labels moved earlier by the per-clip offset from src/estimate_offsets.py
  corrected_speech   corrected, without segments whose text is ONLY <noise> or
                     <background_speech> (not speech by the main speakers)

Metrics per clip (DER at collar 0 and 0.25 s; JER at collar 0):
  der, der_c025, miss, false_alarm, confusion (as fractions of reference speech time), jer,
  n_ref_speakers, n_hyp_speakers, count_correct (exact match), count_error (hyp - ref)

Totals: DER/JER "overall" = total error time / total reference time over all clips (each second
counts equally); "mean" = average of per-clip values (each clip counts equally).

Usage:
  uv run python src/score_diarization.py pyannote-community-1 pyannote-3.1
Outputs: results/tables/diar_per_clip.csv, results/tables/diar_summary.csv,
         results/tables/diar_by_language.csv
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data/labels"
DIAR = ROOT / "results/diar"
OUT = ROOT / "results/tables"
NOT_MAIN_SPEECH = re.compile(r"^\s*(<(noise|background_speech)>\s*)+$")


def load_rttm(path: Path) -> dict[str, Annotation]:
    anns: dict[str, Annotation] = defaultdict(Annotation)
    for i, line in enumerate(open(path)):
        p = line.split()
        if not p or p[0] != "SPEAKER":
            continue
        clip, start, dur, spk = p[1], float(p[3]), float(p[4]), p[7]
        anns[clip].uri = clip
        anns[clip][Segment(start, start + dur), i] = spk
    return anns


def load_reference(version: str) -> dict[str, Annotation]:
    if version != "corrected_speech":
        return load_rttm(LABELS / version / "ref.rttm")
    anns: dict[str, Annotation] = defaultdict(Annotation)
    for i, r in enumerate(csv.DictReader(open(LABELS / "corrected/segments.csv", encoding="utf-8"))):
        if NOT_MAIN_SPEECH.match(r["text"]):
            continue
        anns[r["clip"]][Segment(float(r["start"]), float(r["end"])), i] = r["speaker"]
    return anns


def main(systems: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lengths = {r["clip"]: float(r["clip_len"]) for r in csv.DictReader(open(ROOT / "results/offsets.csv"))}
    langs = {r["clip"]: r["language"] for r in csv.DictReader(open(LABELS / "clip_language.csv", encoding="utf-8"))}
    split = {r["clip"]: r["split"] for r in csv.DictReader(open(LABELS / "split.csv"))}
    rows = []
    for version in ["asgiven", "corrected", "corrected_speech"]:
        refs = load_reference(version)
        for system in systems:
            hyps_all = {}
            for f in (DIAR / system).glob("*.rttm"):
                if f.name.endswith(".exclusive.rttm"):
                    continue
                hyps_all.update(load_rttm(f))
            for clip in sorted(lengths):
                if clip not in hyps_all:  # system not run on this clip (e.g. DiariZen: 53-clip subset)
                    continue
                ref = refs.get(clip, Annotation(uri=clip))
                hyp = hyps_all[clip]
                uem = Timeline([Segment(0, lengths[clip])])
                d0 = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=uem, detailed=True)
                d25 = DiarizationErrorRate(collar=0.25, skip_overlap=False)(ref, hyp, uem=uem, detailed=True)
                jer = JaccardErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=uem)
                tot = d0["total"] or 1e-9
                nr, nh = len(ref.labels()), len(hyp.labels())
                rows.append({
                    "labels": version, "system": system, "clip": clip, "language": langs.get(clip, ""), "split": split.get(clip, ""),
                    "clip_len": lengths[clip], "ref_speech": round(d0["total"], 2),
                    "der": d0["diarization error rate"], "der_c025": d25["diarization error rate"],
                    "miss": d0["missed detection"] / tot, "false_alarm": d0["false alarm"] / tot,
                    "confusion": d0["confusion"] / tot, "jer": jer,
                    "err_time": d0["missed detection"] + d0["false alarm"] + d0["confusion"],
                    "err_time_c025": d25["diarization error rate"] * d25["total"], "tot_c025": d25["total"],
                    "miss_t": d0["missed detection"], "fa_t": d0["false alarm"], "conf_t": d0["confusion"],
                    "n_ref_speakers": nr, "n_hyp_speakers": nh,
                    "count_correct": int(nr == nh), "count_error": nh - nr,
                })
    df = pd.DataFrame(rows)
    # Merge with earlier results: replace only the systems scored now, keep all others,
    # so scoring a subset of systems never deletes the rest of the table.
    prev_path = OUT / "diar_per_clip.csv"
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        df = pd.concat([prev[~prev["system"].isin(systems)], df], ignore_index=True)
    df.to_csv(prev_path, index=False, float_format="%.4f")

    def summarize(g: pd.DataFrame) -> pd.Series:
        tot = g.ref_speech.sum()
        return pd.Series({
            "clips": len(g),
            "DER_overall_%": 100 * g.err_time.sum() / tot,
            "DER_c025_overall_%": 100 * g.err_time_c025.sum() / g.tot_c025.sum(),
            "miss_%": 100 * g.miss_t.sum() / tot, "false_alarm_%": 100 * g.fa_t.sum() / tot,
            "confusion_%": 100 * g.conf_t.sum() / tot,
            "DER_mean_%": 100 * g.der.mean(), "JER_mean_%": 100 * g.jer.mean(),
            "spk_count_acc_%": 100 * g.count_correct.mean(),
            "spk_count_mean_err": g.count_error.mean(),
        })

    parts = []
    for scope, sel in [("all 99", df), ("test 79", df[df.split == "test"])]:
        s_ = sel.groupby(["labels", "system"]).apply(summarize).reset_index()
        s_.insert(0, "scope", scope)
        parts.append(s_)
    summ = pd.concat(parts)
    summ.to_csv(OUT / "diar_summary.csv", index=False, float_format="%.2f")
    bylang = df.groupby(["labels", "system", "language"]).apply(summarize).reset_index()
    bylang.to_csv(OUT / "diar_by_language.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or ["pyannote-community-1", "pyannote-3.1"])
