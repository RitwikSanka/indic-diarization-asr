"""Build speaker-attributed transcripts (hypotheses) from ASR + diarization outputs.

Two strategies for combining diarization and ASR:

  A "segment-then-transcribe": ASR was run on each diarized speaker chunk (src/segments.py),
    so each chunk's text already belongs to the chunk's speaker. Used for MMS and Saaras.
    Folder: results/asr/<asr>__<diar>/<clip>.json with {"chunks": [{start,end,speaker,text}]}.

  B "transcribe-then-assign": ASR was run on the WHOLE clip with word timestamps (Whisper).
    Each word goes to the speaker who is active at the word's midpoint in the diarization
    (one-speaker-at-a-time version). Words in silence go to the nearest speaker segment.
    Consecutive words of the same speaker are grouped into one segment.
    Inputs: results/asr/<whisper>/<clip>.json + results/diar/<diar>/<clip>(.exclusive).rttm.

System names used everywhere: "<asr>__<diar>", e.g. "whisper-large-v3__pyannote-community-1".

Output format: a list of segments {session_id, speaker, start_time, end_time, words}
(meeteval's SegLST), with RAW text; text cleanup happens at scoring time.
"""
import bisect
import json
from pathlib import Path

from segments import make_exclusive, read_rttm

ROOT = Path(__file__).resolve().parent.parent


def _speaker_lookup(diar: str, clip: str):
    d = ROOT / "results/diar" / diar
    excl = d / f"{clip}.exclusive.rttm"
    segs = read_rttm(excl) if excl.exists() else make_exclusive(read_rttm(d / f"{clip}.rttm"))
    starts = [s for s, _, _ in segs]

    def who(t: float) -> str:
        if not segs:
            return "SPEAKER_00"
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and segs[i][0] <= t < segs[i][1]:
            return segs[i][2]
        # in a gap: nearest segment edge
        cands = []
        if i >= 0:
            cands.append((t - segs[i][1], segs[i][2]))
        if i + 1 < len(segs):
            cands.append((segs[i + 1][0] - t, segs[i + 1][2]))
        return min(cands)[1]

    return who


def strategy_b(asr: str, diar: str, clip: str) -> list[dict]:
    data = json.load(open(ROOT / "results/asr" / asr / f"{clip}.json", encoding="utf-8"))
    who = _speaker_lookup(diar, clip)
    out: list[dict] = []
    for seg in data["segments"]:
        for w in seg["words"]:
            spk = who((w["start"] + w["end"]) / 2)
            if out and out[-1]["speaker"] == spk and w["start"] - out[-1]["end_time"] < 1.0:
                out[-1]["words"] += w["word"]
                out[-1]["end_time"] = w["end"]
            else:
                out.append({"session_id": clip, "speaker": spk, "start_time": w["start"],
                            "end_time": w["end"], "words": w["word"]})
    return out


def strategy_a(folder: str, clip: str) -> list[dict]:
    data = json.load(open(ROOT / "results/asr" / folder / f"{clip}.json", encoding="utf-8"))
    return [{"session_id": clip, "speaker": c["speaker"], "start_time": c["start"],
             "end_time": c["end"], "words": c["text"]} for c in data["chunks"]]


def filtered_overlap(folder: str, clip: str, max_words: int = 2) -> list[dict]:
    """'+ovlf' variant: keep a hidden-speaker (overlap) chunk only if its text is short
    (<= max_words words, i.e. backchannel-like) and its words don't already appear in the
    main chunk(s) it overlaps; otherwise it is most likely the louder speaker transcribed twice."""
    from textnorm import normalize
    data = json.load(open(ROOT / "results/asr" / folder / f"{clip}.json", encoding="utf-8"))
    main = [c for c in data["chunks"] if not c.get("overlap")]
    keep = list(main)
    for c in data["chunks"]:
        if not c.get("overlap"):
            continue
        words = normalize(c["text"]).split()
        if not words or len(words) > max_words:
            continue
        around = " ".join(normalize(m["text"]) for m in main if m["start"] < c["end"] and m["end"] > c["start"]).split()
        if any(w in around for w in words):
            continue
        keep.append(c)
    return [{"session_id": clip, "speaker": c["speaker"], "start_time": c["start"],
             "end_time": c["end"], "words": c["text"]} for c in keep]


def smooth_flips(segs: list[dict], max_dur: float = 1.0) -> list[dict]:
    """'+smooth' variant: a short segment (< max_dur s) whose previous and next segments belong
    to the same OTHER speaker (an A-B-A flip) is re-assigned to that speaker. Such flips are a
    common diarization slip (cf. Jahan et al. 2026 remove A-B-A segments)."""
    segs = sorted(segs, key=lambda x: x["start_time"])
    out = [dict(x) for x in segs]
    for i in range(1, len(out) - 1):
        a, b, c = out[i - 1], out[i], out[i + 1]
        if (b["end_time"] - b["start_time"] < max_dur and a["speaker"] == c["speaker"]
                and b["speaker"] != a["speaker"]):
            b["speaker"] = a["speaker"]
    return out


# Brahmic scripts share one Unicode layout: letter k of Devanagari (U+0900+k) corresponds to
# letter k of Bengali (U+0980+k), Gurmukhi (U+0A00+k), Gujarati (U+0A80+k), Odia (U+0B00+k),
# Tamil (U+0B80+k), Telugu (U+0C00+k), Kannada (U+0C80+k), Malayalam (U+0D00+k).
SCRIPT_BASE = {"hi": 0x0900, "mr": 0x0900, "bn": 0x0980, "pa": 0x0A00, "gu": 0x0A80, "or": 0x0B00,
               "ta": 0x0B80, "te": 0x0C00, "kn": 0x0C80, "ml": 0x0D00}


def to_script(text: str, lang: str) -> str:
    """'+script' variant: move letters written in ANOTHER Indic script into the target language's
    script by code-point offset (a rough transliteration; the language comes from audio LID,
    which matches the text-derived language on all 99 clips). Latin/Arabic letters are untouched.
    Danda (U+0964/5) is shared and left alone."""
    base = SCRIPT_BASE[lang]
    out = []
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp < 0x0D80 and cp not in (0x0964, 0x0965):
            cp = base + (cp - 0x0900) % 0x80
        out.append(chr(cp))
    return "".join(out)


def load_system(system: str, clip: str) -> list[dict] | None:
    """system = "<asr>__<diar>". Returns None if this clip has no output for the system.
    "<asr>+ovlf__<diar>" = the "+ovl" outputs with the backchannel filter applied.
    "<asr>+smooth__<diar>" = the "<asr>__<diar>" outputs with A-B-A flips smoothed."""
    asr, diar = system.split("__")
    if asr.endswith("+script"):
        base = load_system(f"{asr[:-len('+script')]}__{diar}", clip)
        if base is None:
            return None
        import csv
        lang = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}[clip]
        return [{**x, "words": to_script(x["words"], lang)} for x in base]
    if asr.endswith("+smooth"):
        base = load_system(f"{asr[:-len('+smooth')]}__{diar}", clip)
        return smooth_flips(base) if base is not None else None
    if asr.endswith("+ovlf"):
        folder = f"{asr[:-1]}__{diar}"
        if (ROOT / "results/asr" / folder / f"{clip}.json").exists():
            return filtered_overlap(folder, clip)
        return None
    if (ROOT / "results/asr" / system / f"{clip}.json").exists():
        return strategy_a(system, clip)
    if (ROOT / "results/asr" / asr / f"{clip}.json").exists():  # whole-clip/window ASR with word times
        return strategy_b(asr, diar, clip)
    return None
