"""ASR with AI4Bharat IndicConformer-600M multilingual on diarized speaker chunks (strategy A).

IndicConformer is trained on IndicVoices (natural speech, 22 Indian languages incl. Odia).
Its Hugging Face repo is gated (access granted 2026-12-03).

Loading: the repo's own from_pretrained() always re-downloads into the HF cache, and recent
onnxruntime refuses ONNX external-data files reached through the cache's symlinks
("External data path escapes model directory"). So the repo is downloaded once into a plain
folder (data/models/indic-conformer-600m) and the model class is built directly from it.

Decoding: --decoding rnnt (default) or ctc. Language: text-derived (baseline decision, as for
MMS/Saaras); the final pipeline's audio LID matches it on all 99 clips.

Output: results/asr/indicconformer-<decoding>__<diar>/<clip>.json  {"clip","language","chunks":[...]}

Usage:
  uv run python src/run_indicconformer.py --decoding rnnt [--clips ...]
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# onnxruntime-gpu needs the CUDA libraries shipped as pip packages in the venv
_NV = ROOT / ".venv/lib/python3.11/site-packages/nvidia"
if _NV.exists() and str(_NV) not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = ":".join(str(p) for p in _NV.glob("*/lib")) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.execv(sys.executable, [sys.executable] + sys.argv)  # restart so the loader sees the path

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segments import chunks_for  # noqa: E402

MODEL_DIR = ROOT / "data/models/indic-conformer-600m"


def load_model():
    load_dotenv(ROOT / ".env")
    snapshot_download("ai4bharat/indic-conformer-600m-multilingual", local_dir=str(MODEL_DIR),
                      token=os.environ.get("HF_TOKEN"))
    spec = importlib.util.spec_from_file_location("indic_model_onnx", MODEL_DIR / "model_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IndicASRModel(mod.IndicASRConfig(ts_folder=str(MODEL_DIR)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoding", choices=["rnnt", "ctc"], default="rnnt")
    ap.add_argument("--diar", default="pyannote-community-1")
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    out_dir = ROOT / "results/asr" / f"indicconformer-{args.decoding}__{args.diar}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model()
    clips = args.clips or sorted(langs)
    for i, clip in enumerate(clips, 1):
        if (out_dir / f"{clip}.json").exists():
            continue
        audio, sr = sf.read(ROOT / "data/audio" / f"{clip}.wav", dtype="float32")
        t0 = time.time()
        out = []
        for c in chunks_for(args.diar, clip):
            piece = torch.from_numpy(audio[int(c["start"] * sr):int(c["end"] * sr)]).unsqueeze(0)
            try:
                with torch.no_grad():
                    text = model(piece, langs[clip], args.decoding)
            except Exception as e:  # a very short chunk can fail in the preprocessor
                text = ""
                print(f"  chunk {c['start']:.1f}-{c['end']:.1f} failed: {type(e).__name__}", flush=True)
            out.append({**c, "text": text})
        json.dump({"clip": clip, "language": langs[clip], "chunks": out},
                  open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[{i}/{len(clips)}] {clip}: {len(out)} chunks, {len(audio)/sr:.0f}s in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
