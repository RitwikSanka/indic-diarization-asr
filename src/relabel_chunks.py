"""Re-attribute existing chunk transcripts to the speakers of another diarization.

Keeps the ASR text of each chunk (cut by diarization A) and replaces its speaker by the speaker
of diarization B that overlaps the chunk most. Tests whether a better diarization helps speaker
attribution without changing the chunks the ASR saw (longer fused chunks transcribe worse).
Output: results/asr/<asr>+relabel__<B>/<clip>.json (same format as the input).
Usage: uv run python src/relabel_chunks.py --asr indicconformer-ctc__pyannote-community-1 --to dover4
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_rttm(path):
    segs = []
    for line in open(path):
        p = line.split()
        if p and p[0] == "SPEAKER":
            segs.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", required=True)
    ap.add_argument("--to", required=True)
    args = ap.parse_args()
    src = ROOT / "results/asr" / args.asr
    asr_name = args.asr.split("__")[0]
    out = ROOT / "results/asr" / f"{asr_name}+relabel__{args.to}"
    out.mkdir(parents=True, exist_ok=True)
    n = changed = 0
    for f in sorted(src.glob("*.json")):
        data = json.loads(f.read_text())
        segs = read_rttm(ROOT / "results/diar" / args.to / f"{f.stem}.rttm")
        for c in data["chunks"]:
            ov = defaultdict(float)
            for s, e, spk in segs:
                ov[spk] += max(0.0, min(e, c["end"]) - max(s, c["start"]))
            if ov and max(ov.values()) > 0:
                new = max(ov, key=ov.get)
                changed += new != c["speaker"]
                c["speaker"] = new
            else:
                c["speaker"] = "orig_" + c["speaker"]  # no overlap with B: keep A's speaker apart
            n += 1
        (out / f.name).write_text(json.dumps(data, ensure_ascii=False))
    print(f"relabelled {n} chunks ({changed} label strings changed) -> {out}")


if __name__ == "__main__":
    main()
