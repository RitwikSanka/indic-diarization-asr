"""Detect each clip's language from the AUDIO with Saaras v4's own language detection.

Why: MMS-LID (src/detect_language.py) mislabels 6 of the 9 Odia clips (mostly as Assamese).
Saaras supports Odia and returns language_code + language_probability when
language_code="unknown". Cost control: one ~12 s diarized speech piece per clip (~20 min total).

Output: results/lid/saaras-v4.csv (clip, detected, prob, text_language, match)
"""
import csv
import os
from pathlib import Path

import requests
import soundfile as sf
from dotenv import load_dotenv

from segments import chunks_for

ROOT = Path(__file__).resolve().parent.parent
SECONDS = 12.0


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.environ["SARVAM_API_KEY"]
    text_lang = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out = ROOT / "results/lid/saaras-v4.csv"
    done = {r["clip"]: r for r in csv.DictReader(open(out))} if out.exists() else {}
    rows = list(done.values())
    for wav in sorted((ROOT / "data/audio").glob("*.wav")):
        clip = wav.stem
        if clip in done:
            continue
        audio, sr = sf.read(wav, dtype="float32")
        ch = max(chunks_for("pyannote-community-1", clip), key=lambda c: c["end"] - c["start"])
        piece = audio[int(ch["start"] * sr):int(min(ch["end"], ch["start"] + SECONDS) * sr)]
        import io
        buf = io.BytesIO(); sf.write(buf, piece, sr, format="WAV", subtype="PCM_16")
        r = requests.post("https://api.sarvam.ai/speech-to-text", headers={"api-subscription-key": key},
                          files={"file": ("p.wav", buf.getvalue(), "audio/wav")},
                          data={"model": "saaras:v4", "mode": "verbatim", "language_code": "unknown"}, timeout=120)
        r.raise_for_status()
        j = r.json()
        det = (j.get("language_code") or "").split("-")[0].replace("od", "or")
        row = {"clip": clip, "detected": det, "prob": j.get("language_probability"),
               "text_language": text_lang[clip], "match": det == text_lang[clip]}
        rows.append(row)
        print(f"{clip:28s} text={row['text_language']} audio={det} p={row['prob']}", flush=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys())); w.writeheader(); w.writerows(rows)
    acc = sum(str(r["match"]) == "True" for r in rows) / len(rows)
    print(f"\nSaaras LID agrees with text language on {100*acc:.1f}% of {len(rows)} clips")


if __name__ == "__main__":
    main()
