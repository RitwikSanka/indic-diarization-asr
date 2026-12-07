"""Work out each clip's language from its REFERENCE transcript (for benchmarking/analysis only).

Note: the reference transcript is ground truth. Decision (2026-12-02): for the baseline
benchmarks, ASR models are given this text-derived language (this must be disclosed in the
writeup). The final Step-4 pipeline detects the language from the AUDIO (Whisper) instead.

Method:
  1. Script = the Unicode block most letters belong to (unicodedata), e.g. TELUGU -> Telugu.
     Most Indic scripts map to one language here.
  2. Devanagari is shared by Hindi and Marathi, so count very common function words of each
     (Hindi: है, नहीं, और, ...; Marathi: आहे, नाही, आणि, ...) and pick the larger count.

Output: data/labels/clip_language.csv  (clip, language, iso code, script, hindi/marathi counts)
"""
import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

from labels import clip_name, load_rows, UNAVAILABLE

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/labels/clip_language.csv"

SCRIPT_TO_LANG = {
    "TELUGU": ("Telugu", "te"), "TAMIL": ("Tamil", "ta"), "KANNADA": ("Kannada", "kn"),
    "MALAYALAM": ("Malayalam", "ml"), "GUJARATI": ("Gujarati", "gu"), "GURMUKHI": ("Punjabi", "pa"),
    "ORIYA": ("Odia", "or"), "BENGALI": ("Bengali", "bn"),
}
HINDI_WORDS = {"है", "हैं", "नहीं", "और", "में", "की", "था", "थी", "हूँ", "हम", "क्या", "को", "से", "भी", "तो"}
MARATHI_WORDS = {"आहे", "नाही", "आणि", "मी", "आम्ही", "काय", "होतं", "झालं", "म्हणून", "आहेत", "तर", "पण", "ते", "हे", "का"}


def main_script(text: str) -> str:
    """Unicode block name (first word) that most letters belong to; ignores Latin letters."""
    counts = Counter()
    for ch in text:
        if ch.isalpha():
            block = unicodedata.name(ch, "UNKNOWN").split()[0]
            if block != "LATIN":
                counts[block] += 1
    return counts.most_common(1)[0][0] if counts else "UNKNOWN"


def main() -> None:
    rows_out = []
    for row in load_rows():
        if row["video_id"] in UNAVAILABLE:
            continue
        clip = clip_name(row["video_id"], float(row["start_sec"]), float(row["end_sec"]))
        text = row["asr_segments"]
        script = main_script(text)
        hi = mr = 0
        if script == "DEVANAGARI":
            words = re.findall(r"[ऀ-ॣ०-ॿ]+", text)  # skip danda । ॥
            hi = sum(w in HINDI_WORDS for w in words)
            mr = sum(w in MARATHI_WORDS for w in words)
            lang, code = ("Hindi", "hi") if hi > mr else ("Marathi", "mr")
        else:
            lang, code = SCRIPT_TO_LANG.get(script, ("UNKNOWN", ""))
        rows_out.append({"clip": clip, "language": lang, "code": code, "script": script,
                         "hindi_words": hi, "marathi_words": mr})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(Counter(r["language"] for r in rows_out).most_common())
    print("Devanagari clips (check the split):")
    for r in rows_out:
        if r["script"] == "DEVANAGARI":
            print(f"  {r['clip']:28s} {r['language']:8s} hindi-words={r['hindi_words']:4d} marathi-words={r['marathi_words']:4d}")


if __name__ == "__main__":
    main()
