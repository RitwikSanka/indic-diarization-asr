"""ASR with Meta Omnilingual ASR (open, Apache-2.0, arXiv 2511.09690) on diarized chunks (strategy A).

Runs in its OWN virtual environment (.venvs/omni: torch 2.8 + fairseq2 0.6), because it needs
different torch/fairseq2 versions than the main environment:
  uv venv .venvs/omni --python 3.11
  uv pip install --python .venvs/omni/bin/python omnilingual-asr soundfile "torchaudio==2.8.0" "numpy>=2,<2.3"

Models: omniASR_LLM_*_v2 (wav2vec2 encoder + LLM decoder, conditioned on a language code) and
omniASR_CTC_*_v2 (CTC, language-agnostic). Inputs must be <= 40 s; our chunks are <= 28 s.
Language: text-derived (baseline decision), mapped to Omnilingual codes like "hin_Deva".

Output: results/asr/omni-<card>__<diar>/<clip>.json  {"clip","language","chunks":[...]}

Usage:
  .venvs/omni/bin/python src/run_omni.py --card omniASR_LLM_1B_v2 [--clips ...]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segments import chunks_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CODES = {"hi": "hin_Deva", "mr": "mar_Deva", "gu": "guj_Gujr", "te": "tel_Telu", "ta": "tam_Taml",
         "kn": "kan_Knda", "ml": "mal_Mlym", "bn": "ben_Beng", "pa": "pan_Guru", "or": "ory_Orya"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="omniASR_LLM_1B_v2")
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16",
                    help="float16 for GPUs without bfloat16 support, e.g. Colab's T4")
    args = ap.parse_args()
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/asr" / f"omni-{args.card}__{args.diar}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = ASRInferencePipeline(model_card=args.card, device="cuda", dtype=getattr(torch, args.dtype))
    clips = args.clips or sorted(langs)
    clips = [c for c in clips if (ROOT / "data/audio" / f"{c}.wav").exists()]
    for i, clip in enumerate(clips, 1):
        if (out_dir / f"{clip}.json").exists():
            continue
        audio, sr = sf.read(ROOT / "data/audio" / f"{clip}.wav", dtype="float32")
        chunks = chunks_for(args.diar, clip)
        t0 = time.time()
        inputs = [{"waveform": torch.from_numpy(audio[int(c["start"] * sr):int(c["end"] * sr)]), "sample_rate": sr}
                  for c in chunks]
        texts = pipe.transcribe(inputs, lang=[CODES[langs[clip]]] * len(inputs), batch_size=args.batch_size)
        out = [{**c, "text": t} for c, t in zip(chunks, texts)]
        json.dump({"clip": clip, "language": CODES[langs[clip]], "chunks": out},
                  open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{i}/{len(clips)}] {clip}: {len(out)} chunks, {len(audio)/sr:.0f}s in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
