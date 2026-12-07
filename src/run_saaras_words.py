"""Module 4 (ASR) experiment C: Saaras on longer windows + word timestamps, then assign words.

Strategy A gives Saaras one speaker turn at a time; 25% of those chunks are under 1 s, so the
model hears tiny fragments with no context. Here we instead:
  1. take all speech regions from the FULL diarization (any speaker), join them across gaps
     < 1 s, and cut into windows of <= 28 s (REST limit 30 s);
  2. transcribe each window with timestamp_granularity="word";
  3. give each word to the speaker active at its midpoint (strategy B, src/hypotheses.py).
More context per request; speaker attribution comes from word timing instead of chunk borders.

Output: results/asr/saaras-v4-words/<clip>.json in the same layout as the Whisper outputs
({"segments": [{"start","end","text","words":[{"start","end","word"}]}]}), absolute times.
Scored as system "saaras-v4-words__<diar>".

Usage:
  uv run python src/run_saaras_words.py --clips <clip> ...
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path

import requests
import soundfile as sf
from dotenv import load_dotenv

from run_saaras import BCP47
from segments import read_rttm

ROOT = Path(__file__).resolve().parent.parent
JOIN_GAP = 1.0
MAX_LEN = 28.0


def windows(diar: str, clip: str) -> list[tuple[float, float]]:
    segs = sorted((s, e) for s, e, _ in read_rttm(ROOT / "results/diar" / diar / f"{clip}.rttm"))
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < JOIN_GAP:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        n = max(1, math.ceil((e - s) / MAX_LEN))
        step = (e - s) / n
        out += [(s + k * step, s + (k + 1) * step) for k in range(n)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="+", required=True)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ["SARVAM_API_KEY"]
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/asr/saaras-v4-words"
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip in args.clips:
        if (out_dir / f"{clip}.json").exists():
            continue
        audio, sr = sf.read(ROOT / "data/audio" / f"{clip}.wav", dtype="float32")
        segments = []
        for a, b in windows(args.diar, clip):
            buf = io.BytesIO()
            sf.write(buf, audio[int(a * sr):int(b * sr)], sr, format="WAV", subtype="PCM_16")
            r = requests.post("https://api.sarvam.ai/speech-to-text", headers={"api-subscription-key": key},
                              files={"file": ("w.wav", buf.getvalue(), "audio/wav")},
                              data={"model": "saaras:v4", "mode": "verbatim", "language_code": BCP47[langs[clip]],
                                    "timestamp_granularity": "word"}, timeout=120)
            r.raise_for_status()
            j = r.json()
            words, prev = [], 0.0
            for w in (j.get("words") or []):
                # a few words come back without times: use the previous word's end
                ws = w["start"] if w.get("start") is not None else prev
                we = w["end"] if w.get("end") is not None else ws
                words.append({"start": a + ws, "end": a + we, "word": " " + w["text"]})
                prev = we
            segments.append({"start": a, "end": b, "text": j.get("transcript", ""), "words": words})
        json.dump({"clip": clip, "segments": segments}, open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{clip}: {len(segments)} windows", flush=True)


if __name__ == "__main__":
    main()
