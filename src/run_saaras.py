"""ASR with Sarvam Saaras v4 (REST API) on diarized speaker chunks (strategy A), for a subset.

Budget: the account has Rs 100 of credit (about Rs 30 per audio hour), so only the clips in
data/labels/saaras_subset.csv (about 2 h, all 10 languages) are sent. Every other model is
also scored on this same subset for a fair comparison.

Request: POST https://api.sarvam.ai/speech-to-text, model=saaras:v4, mode=verbatim (exact
words, spoken numbers kept as words, closest to the reference style), language_code from
data/labels/clip_language.csv (reference-derived: baseline decision, disclosed).
The REST API accepts <= 30 s per request; chunks are <= 28 s (src/segments.py).

Outputs results/asr/saaras-v4__<diar system>/<clip>.json:
  {"clip", "language", "chunks": [{"start","end","speaker","text","raw"}]}

Usage:
  uv run python src/run_saaras.py --diar pyannote-community-1
"""
import argparse
import csv
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import soundfile as sf
from dotenv import load_dotenv

from segments import chunks_for

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data/audio"
URL = "https://api.sarvam.ai/speech-to-text"
BCP47 = {"hi": "hi-IN", "mr": "mr-IN", "gu": "gu-IN", "te": "te-IN", "ta": "ta-IN", "kn": "kn-IN",
         "ml": "ml-IN", "bn": "bn-IN", "pa": "pa-IN", "or": "od-IN"}


def transcribe(piece, sr: int, lang: str, key: str) -> dict:
    buf = io.BytesIO()
    sf.write(buf, piece, sr, format="WAV", subtype="PCM_16")
    for attempt in range(6):
        r = requests.post(URL, headers={"api-subscription-key": key},
                          files={"file": ("chunk.wav", buf.getvalue(), "audio/wav")},
                          data={"model": "saaras:v4", "mode": "verbatim", "language_code": lang},
                          timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("too many retries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    key = os.environ["SARVAM_API_KEY"]
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    subset = args.clips or [r["clip"] for r in csv.DictReader(open(ROOT / "data/labels/saaras_subset.csv"))]
    out_dir = ROOT / "results/asr" / f"saaras-v4__{args.diar}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, clip in enumerate(sorted(subset), 1):
        if (out_dir / f"{clip}.json").exists():
            continue
        audio, sr = sf.read(AUDIO_DIR / f"{clip}.wav", dtype="float32")
        lang = BCP47[langs[clip]]
        chunks = chunks_for(args.diar, clip)
        t0 = time.time()

        def run(c):
            res = transcribe(audio[int(c["start"] * sr):int(c["end"] * sr)], sr, lang, key)
            return {**c, "text": res.get("transcript", ""), "raw": res}

        try:
            with ThreadPoolExecutor(args.workers) as pool:
                out = list(pool.map(run, chunks))
        except Exception as e:
            print(f"[{i}/{len(subset)}] {clip}: FAILED {e}", flush=True)
            if "40" in str(e)[:8]:   # 4xx (e.g. out of credits): stop instead of hammering the API
                raise
            continue
        json.dump({"clip": clip, "language": lang, "chunks": out},
                  open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{i}/{len(subset)}] {clip}: {len(out)} chunks, {len(audio)/sr:.0f}s in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
