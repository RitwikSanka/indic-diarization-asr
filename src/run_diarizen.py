"""Diarization with DiariZen (BUT, WavLM-Large + pyannote-style clustering).

DiariZen is the strongest open diarizer in the literature we found (IndicDiarBench, arXiv
2610.20327: DER 18.0 vs pyannote community-1 21.2, zero collar, Indian languages). Model
licence: CC BY-NC 4.0 (fine for research).

Runs in its OWN environment (it needs torch 2.1.1, Python 3.10 and its own pyannote fork). It is
meant to run in Colab via notebooks/colab_extras.ipynb, which builds that environment:
  git clone https://github.com/BUTSpeechFIT/DiariZen ; torch 2.1.1 (cu121) ;
  pip install -r requirements.txt -c constraints.txt ; pip install -e . ; pip install -e pyannote-audio
No speaker count is given to the model.

Output: results/diar/diarizen-large-s80-v2/<clip>.rttm (+ timing.csv). Resumable.

Usage (inside the DiariZen environment, from the project folder):
  python src/run_diarizen.py [--clips ...]
"""
import argparse
import csv
import time
from pathlib import Path

import soundfile as sf
import torch
from diarizen.pipelines.inference import DiariZenPipeline

ROOT = Path(__file__).resolve().parent.parent
MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    out_dir = ROOT / "results/diar/diarizen-large-s80-v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = DiariZenPipeline.from_pretrained(MODEL)
    wavs = sorted((ROOT / "data/audio").glob("*.wav"))
    if args.clips:
        wavs = [w for w in wavs if w.stem in set(args.clips)]
    timing = out_dir / "timing.csv"
    new = not timing.exists()
    with open(timing, "a", newline="") as tf:
        tw = csv.writer(tf)
        if new:
            tw.writerow(["clip", "audio_sec", "compute_sec", "status"])
        for i, wav in enumerate(wavs, 1):
            clip = wav.stem
            if (out_dir / f"{clip}.rttm").exists():
                continue
            dur = sf.info(wav).duration
            t0 = time.time()
            try:
                ann = pipe(str(wav), sess_name=clip)
                ann.uri = clip
                with open(out_dir / f"{clip}.rttm", "w") as f:
                    ann.write_rttm(f)
                status = f"ok, {len(ann.labels())} speakers"
            except Exception as e:  # e.g. out of memory on a very long clip: log and continue
                status = f"failed: {type(e).__name__}: {str(e)[:150]}"
                torch.cuda.empty_cache()
            dt = time.time() - t0
            tw.writerow([clip, f"{dur:.1f}", f"{dt:.1f}", status]); tf.flush()
            print(f"[{i}/{len(wavs)}] {clip}: {status} ({dur:.0f}s audio in {dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
