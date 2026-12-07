"""ASR with Meta MMS (facebook/mms-1b-all) on diarized speaker chunks (strategy A).

MMS is an open multilingual CTC model (1,100+ languages, including all 10 here, Odia too).
It's used as an ungated open-source alternative to AI4Bharat IndicConformer, whose
Hugging Face repo needs access approval.

Language: from data/labels/clip_language.csv (derived from the reference text; the baseline
decision, disclosed in the writeup), mapped to MMS's ISO 639-3 adapter codes.

Outputs results/asr/mms-1b-all__<diar system>/<clip>.json:
  {"clip", "language", "chunks": [{"start","end","speaker","text"}]}

Usage:
  uv run python src/run_mms.py --diar pyannote-community-1
"""
import argparse
import csv
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from segments import chunks_for

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data/audio"
ISO3 = {"hi": "hin", "mr": "mar", "gu": "guj", "te": "tel", "ta": "tam", "kn": "kan",
        "ml": "mal", "bn": "ben", "pa": "pan", "or": "ory"}
MODEL = "facebook/mms-1b-all"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/asr" / f"mms-1b-all__{args.diar}"
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    current = None
    wavs = sorted(AUDIO_DIR.glob("*.wav"))
    if args.clips:
        wavs = [w for w in wavs if w.stem in set(args.clips)]
    for i, wav in enumerate(wavs, 1):
        clip = wav.stem
        if (out_dir / f"{clip}.json").exists():
            continue
        lang = ISO3[langs[clip]]
        if lang != current:
            processor.tokenizer.set_target_lang(lang)
            model.load_adapter(lang)
            model.half()
            current = lang
        audio, sr = sf.read(wav, dtype="float32")
        t0 = time.time()
        out = []
        for c in chunks_for(args.diar, clip):
            piece = audio[int(c["start"] * sr):int(c["end"] * sr)]
            inputs = processor(piece, sampling_rate=sr, return_tensors="pt")
            with torch.no_grad():
                logits = model(inputs.input_values.to("cuda", torch.float16)).logits
            text = processor.decode(torch.argmax(logits, dim=-1)[0])
            out.append({**c, "text": text})
        json.dump({"clip": clip, "language": lang, "chunks": out},
                  open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{i}/{len(wavs)}] {clip}: {len(out)} chunks, {len(audio)/sr:.0f}s in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
