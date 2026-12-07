"""Parse the ground-truth labels from youtube_segments.csv and write them in standard formats.

Each CSV row is one clip. Its `diarization_segments` and `asr_segments` columns share the
same segment boundaries in the same order, so segment n = (speaker n, time n, text n).

Outputs (one folder per label version, e.g. data/labels/asgiven/):
  ref.rttm          "who spoke when" in RTTM, the standard input for DER/JER tools.
                    One line per segment:
                    SPEAKER <clip> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
  ref_seglst.json   segments with text, in meeteval's SegLST format (used for cpWER):
                    [{"session_id", "speaker", "start_time", "end_time", "words"}, ...]
                    `words` holds the RAW reference text; cleanup happens at scoring time.
  segments.csv      the same, as a plain spreadsheet to read by eye.
  dropped.csv       segments removed while parsing, and why.

Rules applied while parsing:
  - Broken segments (end <= start) are dropped (2 in the data).
  - Implausible segments are dropped: longer than 120 s while carrying under 1 character of text
    per second. One in the data: QuA_B6IZ6Ls Speaker D [108.11-1017.40], a single short sentence
    stamped as a 15-minute turn (almost certainly a typo, like [939.09-155.91] in the same clip).
    Left in, it alone moves that clip's DER from ~11% to ~39%.
  - Times are trimmed to the clip [0, clip length]; segments entirely outside are dropped.
  - A version can be shifted by a per-clip offset (labels moved EARLIER by `offset` seconds),
    used for the time-corrected labels.

Usage:
  uv run python src/labels.py                                  # writes data/labels/asgiven
  uv run python src/labels.py --offsets results/offsets.csv --name corrected
"""
import argparse
import csv
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data/raw/youtube_segments.csv"
UNAVAILABLE = {"GUVrL5ltiP4"}  # removed from YouTube; no audio

TURN_RE = re.compile(r"Speaker (\S+) \[([\d.]+)-([\d.]+)\]")
ASR_RE = re.compile(r"\[([\d.]+)-([\d.]+)\]\s*(.*)", re.S)


@dataclass
class Segment:
    clip: str
    speaker: str
    start: float
    end: float
    text: str


def clip_name(video_id: str, start: float, end: float) -> str:
    """Same naming as src/download_audio.py: <video_id>_<start>_<end>."""
    return f"{video_id}_{start:g}_{end:g}"


def load_rows() -> list[dict]:
    return list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))


def parse_row(row: dict) -> list[Segment]:
    """All segments of one CSV row, exactly as given (no trimming, no dropping)."""
    clip = clip_name(row["video_id"], float(row["start_sec"]), float(row["end_sec"]))
    turns = TURN_RE.findall(row["diarization_segments"])
    texts = [ASR_RE.match(s.strip()) for s in row["asr_segments"].split(" | ")]
    assert len(turns) == len(texts), f"{clip}: {len(turns)} turns vs {len(texts)} texts"
    segs = []
    for (spk, a, b), m in zip(turns, texts):
        assert (m.group(1), m.group(2)) == (a, b), f"{clip}: time mismatch {a}-{b}"
        segs.append(Segment(clip, spk, float(a), float(b), m.group(3).strip()))
    return segs


def build(offsets: dict[str, float] | None = None) -> tuple[list[Segment], list[dict], dict[str, float]]:
    """Parse every available clip, apply offset (if any), trim to the clip, drop broken ones.

    Returns (kept segments, dropped records, clip lengths)."""
    kept, dropped, lengths = [], [], {}
    for row in load_rows():
        if row["video_id"] in UNAVAILABLE:
            continue
        dur = float(row["end_sec"]) - float(row["start_sec"])
        for s in parse_row(row):
            lengths[s.clip] = dur
            if s.end <= s.start:
                dropped.append({**asdict(s), "reason": "broken: end <= start"})
                continue
            n_chars = len(re.sub(r"[\(\{][^\)\}]*[\)\}]|<[^>]*>|\s", "", s.text))
            if s.end - s.start > 120 and n_chars / (s.end - s.start) < 1.0:
                dropped.append({**asdict(s), "reason": f"implausible: {s.end - s.start:.0f} s long with {n_chars} characters of text"})
                continue
            off = (offsets or {}).get(s.clip, 0.0)
            a, b = s.start - off, s.end - off
            if b <= 0 or a >= dur:
                dropped.append({**asdict(s), "reason": f"outside clip after offset {off:g}s"})
                continue
            inside = (min(b, dur) - max(a, 0.0)) / (b - a)
            if inside < 0.5:
                # Mostly outside the clip: its time could be trimmed, but its TEXT can't, so keeping
                # it would charge every system for words that are not in the audio.
                dropped.append({**asdict(s), "reason": f"mostly outside clip ({100*inside:.0f}% inside) after offset {off:g}s"})
                continue
            kept.append(Segment(s.clip, s.speaker, round(max(a, 0.0), 3), round(min(b, dur), 3), s.text))
    return kept, dropped, lengths


def write(segs: list[Segment], dropped: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ref.rttm", "w", encoding="utf-8") as f:
        for s in segs:
            f.write(f"SPEAKER {s.clip} 1 {s.start:.3f} {s.end - s.start:.3f} <NA> <NA> {s.speaker} <NA> <NA>\n")
    json.dump([{"session_id": s.clip, "speaker": s.speaker, "start_time": s.start,
                "end_time": s.end, "words": s.text} for s in segs],
              open(out_dir / "ref_seglst.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(out_dir / "segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "speaker", "start", "end", "text"])
        w.writeheader()
        w.writerows(asdict(s) for s in segs)
    with open(out_dir / "dropped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "speaker", "start", "end", "text", "reason"])
        w.writeheader()
        w.writerows(dropped)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", help="CSV with columns clip,offset (labels moved earlier by offset s)")
    ap.add_argument("--name", default="asgiven", help="output folder name under data/labels/")
    args = ap.parse_args()
    offsets = None
    if args.offsets:
        offsets = {r["clip"]: float(r["offset"]) for r in csv.DictReader(open(args.offsets))}
    segs, dropped, lengths = build(offsets)
    out = ROOT / "data/labels" / args.name
    write(segs, dropped, out)
    print(f"{args.name}: {len(lengths)} clips, {len(segs)} segments kept, {len(dropped)} dropped -> {out}")


if __name__ == "__main__":
    main()
