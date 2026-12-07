"""Module 4 (ASR): overlap experiment, "A + hidden speaker".

Strategy A transcribes one speaker at a time, so a second speaker talking underneath (often a
short "haan", "hmm", "ok") is never transcribed. Here we additionally transcribe each region
where the FULL diarization has a speaker that the one-speaker-at-a-time version hides
(src/segments.py: hidden_overlap_chunks), and attribute that text to the hidden speaker.

Risk being tested: the audio in those regions also contains the louder speaker, so the ASR may
transcribe THEIR words again (duplicates = insertion errors). cpWER/WDER decide.

Outputs results/asr/<asr>+ovl__<diar>/<clip>.json = original strategy-A chunks + overlap chunks.

Usage:
  uv run python src/run_overlap_asr.py --asr saaras-v4   # Saaras subset (API, ~3.5 min audio)
  uv run python src/run_overlap_asr.py --asr mms-1b-all  # all clips (GPU)
"""
import argparse
import csv
import json
import os
from pathlib import Path

import soundfile as sf
from dotenv import load_dotenv

from segments import hidden_overlap_chunks

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", choices=["saaras-v4", "mms-1b-all"], required=True)
    ap.add_argument("--diar", default="pyannote-community-1")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    src = ROOT / "results/asr" / f"{args.asr}__{args.diar}"
    dst = ROOT / "results/asr" / f"{args.asr}+ovl__{args.diar}"
    dst.mkdir(parents=True, exist_ok=True)
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}

    if args.asr == "saaras-v4":
        from run_saaras import BCP47, transcribe
        key = os.environ["SARVAM_API_KEY"]

        def asr(piece, sr, code):
            return transcribe(piece, sr, BCP47[code], key).get("transcript", "")
    else:
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        from run_mms import ISO3, MODEL
        processor = AutoProcessor.from_pretrained(MODEL)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
        state = {"lang": None}

        def asr(piece, sr, code):
            if state["lang"] != ISO3[code]:
                processor.tokenizer.set_target_lang(ISO3[code]); model.load_adapter(ISO3[code]); model.half()
                state["lang"] = ISO3[code]
            inp = processor(piece, sampling_rate=sr, return_tensors="pt").input_values.to("cuda", torch.float16)
            with torch.no_grad():
                return processor.decode(torch.argmax(model(inp).logits, dim=-1)[0])

    files = sorted(src.glob("*.json"), key=lambda f: (langs[f.stem], f.stem))  # group by language
    for i, f in enumerate(files, 1):
        clip = f.stem
        if (dst / f.name).exists():
            continue
        data = json.load(open(f, encoding="utf-8"))
        audio, sr = sf.read(ROOT / "data/audio" / f"{clip}.wav", dtype="float32")
        extra = []
        for c in hidden_overlap_chunks(args.diar, clip):
            text = asr(audio[int(c["start"] * sr):int(c["end"] * sr)], sr, langs[clip])
            extra.append({**c, "text": text})
        data["chunks"] = data["chunks"] + extra
        json.dump(data, open(dst / f.name, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{i}/{len(files)}] {clip}: +{len(extra)} overlap chunks", flush=True)


if __name__ == "__main__":
    main()
