"""Detect each clip's language from the AUDIO (no ground truth), for the final pipeline.

Model: facebook/mms-lid-256 (Meta MMS language identification, 256 languages incl. Odia).
Whisper's built-in detection can't be used for Odia (Whisper has no Odia).

Method: take up to N_CHUNKS diarized speech chunks of >= 3 s from the clip (pyannote output, so
no labels used), classify each (max 20 s), and average the log-probabilities over chunks.
The decision is over all 256 languages: restricting it to the 10 languages we know are in
the data would use knowledge of the test set. ISO 639-3 codes are mapped to our 2-letter codes.

Output: results/lid/mms-lid-256.csv (clip, detected, prob, text_language, match)
"""
import csv
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification

from segments import chunks_for

ROOT = Path(__file__).resolve().parent.parent
MODEL = "facebook/mms-lid-256"
N_CHUNKS = 6
ISO3_TO_2 = {"hin": "hi", "mar": "mr", "guj": "gu", "tel": "te", "tam": "ta", "kan": "kn",
             "mal": "ml", "ben": "bn", "pan": "pa", "ory": "or", "ori": "or"}


def main() -> None:
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda").eval()
    id2label = model.config.id2label
    text_lang = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/lid"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in sorted((ROOT / "data/audio").glob("*.wav")):
        clip = wav.stem
        audio, sr = sf.read(wav, dtype="float32")
        chunks = [c for c in chunks_for("pyannote-community-1", clip) if c["end"] - c["start"] >= 3]
        chunks = sorted(chunks, key=lambda c: c["start"])[:N_CHUNKS] or [{"start": 0, "end": min(20, len(audio) / sr)}]
        logp = 0
        for c in chunks:
            piece = audio[int(c["start"] * sr):int(min(c["end"], c["start"] + 20) * sr)]
            inp = fe(piece, sampling_rate=sr, return_tensors="pt").input_values.to("cuda", torch.float16)
            with torch.no_grad():
                logp = logp + torch.log_softmax(model(inp).logits.float(), -1)[0]
        logp = logp / len(chunks)
        top = int(logp.argmax())
        code3 = id2label[top]
        det = ISO3_TO_2.get(code3, code3)
        rows.append({"clip": clip, "detected": det, "detected_iso3": code3,
                     "prob": round(float(logp[top].exp()), 3), "text_language": text_lang[clip],
                     "match": det == text_lang[clip]})
        print(f"{clip:28s} text={text_lang[clip]} audio={det} ({code3}, p={rows[-1]['prob']})", flush=True)
    with open(out_dir / "mms-lid-256.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    acc = sum(r["match"] for r in rows) / len(rows)
    print(f"\naudio LID agrees with text language on {100*acc:.1f}% of {len(rows)} clips")


if __name__ == "__main__":
    main()
