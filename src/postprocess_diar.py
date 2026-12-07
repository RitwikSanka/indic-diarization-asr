"""Module 4 (diarization): post-process a diarization output to match the reference convention.

Finding (IndicDiarBench / Anuvani-Diarization, arXiv 2610.20327, and our own labels): human
references are segmented per UTTERANCE: short pauses inside a speaker's turn are not
segment boundaries, so ~95% of each clip is labelled speech. Diarizers instead cut at
every pause, which the scorer counts as missed speech.

Post-processing (no ground truth used; parameters tuned on the 20 dev clips only):
  bridge   for each speaker, merge consecutive segments when the gap between them is
           < GAP seconds (whether or not another speaker talks in the gap; the references
           also keep a long turn going under the other speaker's short "haan").
  min_dur  optionally drop segments shorter than MIN_DUR seconds (spurious blips).

Usage:
  uv run python src/postprocess_diar.py tune  --system pyannote-community-1
  uv run python src/postprocess_diar.py apply --system pyannote-community-1 --gap 1.0 --min-dur 0
      -> writes results/diar/<system>+bridge<gap>/<clip>.rttm (+ .exclusive.rttm copied as-is)
"""
import argparse
import csv
import shutil
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from score_diarization import load_reference, load_rttm

ROOT = Path(__file__).resolve().parent.parent


def bridge(ann: Annotation, gap: float, min_dur: float = 0.0) -> Annotation:
    out = Annotation(uri=ann.uri)
    k = 0
    for spk in ann.labels():
        segs = sorted(ann.label_timeline(spk))
        merged: list[list[float]] = []
        for s in segs:
            if merged and s.start - merged[-1][1] < gap:
                merged[-1][1] = max(merged[-1][1], s.end)
            else:
                merged.append([s.start, s.end])
        for a, b in merged:
            if b - a >= min_dur:
                out[Segment(a, b), k] = spk
                k += 1
    return out


def der_on(clips, hyps, refs, lengths, gap, min_dur, collar=0.0):
    metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
    for c in clips:
        metric(refs[c], bridge(hyps[c], gap, min_dur), uem=Timeline([Segment(0, lengths[c])]))
    return 100 * abs(metric), metric


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "apply"])
    ap.add_argument("--system", default="pyannote-community-1")
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--min-dur", type=float, default=0.0)
    args = ap.parse_args()
    lengths = {r["clip"]: float(r["clip_len"]) for r in csv.DictReader(open(ROOT / "results/offsets.csv"))}
    split = {r["clip"]: r["split"] for r in csv.DictReader(open(ROOT / "data/labels/split.csv"))}
    src = ROOT / "results/diar" / args.system
    hyps = {}
    for f in src.glob("*.rttm"):
        if not f.name.endswith(".exclusive.rttm"):
            hyps.update(load_rttm(f))

    if args.mode == "tune":
        refs = load_reference("corrected")
        dev = [c for c in lengths if split[c] == "dev"]
        print(f"tuning on {len(dev)} dev clips (labels: corrected, collar 0)")
        print(" gap  min_dur   DER%   miss%   FA%   conf%")
        for min_dur in [0.0, 0.2]:
            for gap in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
                d, m = der_on(dev, hyps, refs, lengths, gap, min_dur)
                det = m[:]  # accumulated components
                tot = det["total"]
                print(f"{gap:4.2f}  {min_dur:5.2f}  {d:6.2f}  {100*det['missed detection']/tot:5.2f}  "
                      f"{100*det['false alarm']/tot:5.2f}  {100*det['confusion']/tot:5.2f}")
    else:
        dst = ROOT / "results/diar" / (f"{args.system}+bridge{args.gap:g}" + (f"min{args.min_dur:g}" if args.min_dur else ""))
        dst.mkdir(parents=True, exist_ok=True)
        for clip, ann in hyps.items():
            with open(dst / f"{clip}.rttm", "w") as f:
                bridge(ann, args.gap, args.min_dur).write_rttm(f)
            ex = src / f"{clip}.exclusive.rttm"
            if ex.exists():
                shutil.copy(ex, dst / ex.name)
        print(f"wrote {len(hyps)} clips to {dst}")


if __name__ == "__main__":
    main()
