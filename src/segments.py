"""Turn a diarization output into speaker chunks for "segment-then-transcribe" ASR (strategy A).

Strategy A (what the notebook literally asks: "Run ASR on the diarized speaker segments"):
  1. Take the diarization with at most ONE speaker at a time (community-1's
     exclusive_speaker_diarization; for systems without it, the full RTTM is used and
     overlapping parts are given to the segment that started first).
  2. Merge consecutive segments of the same speaker if the gap between them is < MERGE_GAP s.
  3. Split anything longer than MAX_LEN s into equal parts (Saaras' REST API takes <= 30 s,
     and very long inputs hurt most ASR models).
  4. Drop chunks shorter than MIN_LEN s.
Each chunk is then transcribed separately and its text is attributed to the chunk's speaker.

Known limitation (overlap): with one speaker at a time, words of the second speaker in an
overlap region are not transcribed separately. They are either lost or mixed into the
dominant speaker's chunk. This is measured by cpWER/WDER and discussed in the writeup.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MERGE_GAP = 0.5
MAX_LEN = 28.0
MIN_LEN = 0.3


def read_rttm(path: Path) -> list[tuple[float, float, str]]:
    segs = []
    for line in open(path):
        p = line.split()
        if p and p[0] == "SPEAKER":
            segs.append((float(p[3]), float(p[3]) + float(p[4]), p[7]))
    return sorted(segs)


def make_exclusive(segs: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Remove overlap: a later-starting segment is cut to begin where the previous one ended."""
    out = []
    for s, e, spk in sorted(segs):
        if out and s < out[-1][1]:
            s = out[-1][1]
        if e > s:
            out.append((s, e, spk))
    return out


def chunks_for(system: str, clip: str) -> list[dict]:
    d = ROOT / "results/diar" / system
    excl = d / f"{clip}.exclusive.rttm"
    segs = read_rttm(excl) if excl.exists() else make_exclusive(read_rttm(d / f"{clip}.rttm"))
    merged: list[list] = []
    for s, e, spk in segs:
        if merged and merged[-1][2] == spk and s - merged[-1][1] < MERGE_GAP:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, spk])
    chunks = []
    for s, e, spk in merged:
        n = max(1, math.ceil((e - s) / MAX_LEN))
        step = (e - s) / n
        for k in range(n):
            a, b = s + k * step, s + (k + 1) * step
            if b - a >= MIN_LEN:
                chunks.append({"start": round(a, 3), "end": round(b, 3), "speaker": spk})
    return chunks


def hidden_overlap_chunks(system: str, clip: str, min_len: float = 0.3) -> list[dict]:
    """Regions where a speaker is active in the FULL diarization but not in the
    one-speaker-at-a-time version, i.e. the speaker "hidden" under someone else.
    Used by the overlap experiment: these are transcribed separately and attributed to the
    hidden speaker, to recover words (often backchannels) that strategy A drops."""
    from pyannote.core import Annotation, Segment
    d = ROOT / "results/diar" / system
    full, excl = Annotation(), Annotation()
    for i, (s, e, spk) in enumerate(read_rttm(d / f"{clip}.rttm")):
        full[Segment(s, e), i] = spk
    ex_path = d / f"{clip}.exclusive.rttm"
    ex = read_rttm(ex_path) if ex_path.exists() else make_exclusive(read_rttm(d / f"{clip}.rttm"))
    for i, (s, e, spk) in enumerate(ex):
        excl[Segment(s, e), i] = spk
    out = []
    for spk in full.labels():
        hidden = full.label_timeline(spk).support().extrude(excl.label_timeline(spk).support())
        for seg in hidden.support(collar=0.3):
            if seg.duration >= min_len:
                out.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "speaker": spk, "overlap": True})
    return sorted(out, key=lambda c: c["start"])
