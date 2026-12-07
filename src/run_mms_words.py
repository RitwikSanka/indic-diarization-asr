"""Experiment C with an open model: MMS-1B on <=28 s windows with word timestamps (strategy B).

Same idea as src/run_saaras_words.py (more context per call; speaker attribution from word
timing), but free, so it runs on all 99 clips. MMS is CTC: word start/end times come from the
CTC output frames (tokenizer output_word_offsets; 1 frame = 20 ms).

Output: results/asr/mms-1b-all-words/<clip>.json (Whisper-like layout, absolute times).
Scored as system "mms-1b-all-words__<diar>".

Usage:
  uv run python src/run_mms_words.py
"""
import argparse
import csv
import json
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from run_mms import ISO3, MODEL
from run_saaras_words import windows

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/asr/mms-1b-all-words"
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    frame = model.config.inputs_to_logits_ratio / 16000  # seconds per CTC frame
    current = None
    clips = args.clips or sorted(langs)
    for clip in sorted(clips, key=lambda c: (langs[c], c)):   # group by language: fewer adapter reloads
        if (out_dir / f"{clip}.json").exists():
            continue
        lang = ISO3[langs[clip]]
        if lang != current:
            processor.tokenizer.set_target_lang(lang); model.load_adapter(lang); model.half(); current = lang
        audio, sr = sf.read(ROOT / "data/audio" / f"{clip}.wav", dtype="float32")
        segments = []
        for a, b in windows(args.diar, clip):
            inp = processor(audio[int(a * sr):int(b * sr)], sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                ids = torch.argmax(model(inp.input_values.to("cuda", torch.float16)).logits, dim=-1)[0]
            dec = processor.tokenizer.decode(ids, output_word_offsets=True)
            words = [{"start": a + w["start_offset"] * frame, "end": a + w["end_offset"] * frame, "word": " " + w["word"]}
                     for w in dec.word_offsets]
            segments.append({"start": a, "end": b, "text": dec.text, "words": words})
        json.dump({"clip": clip, "segments": segments}, open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"{clip}: {len(segments)} windows", flush=True)


if __name__ == "__main__":
    main()
