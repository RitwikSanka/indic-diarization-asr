"""Run a pyannote diarization pipeline on every clip and save "who spoke when" as RTTM.

No ground truth is used: the number of speakers is NOT given to the model; it decides itself.

Outputs in results/diar/<name>/:
  <clip>.rttm             full diarization (overlapping speakers allowed)
  <clip>.exclusive.rttm   community-1 only: same, but at most one speaker at a time
                          (handy later for assigning ASR words to speakers)
  timing.csv              clip, seconds of audio, seconds of compute, status

Clips that already have an .rttm are skipped, so the script can be re-run after a crash.

Usage:
  uv run python src/run_diarization.py --model pyannote/speaker-diarization-community-1 --name pyannote-community-1
  uv run python src/run_diarization.py --model pyannote/speaker-diarization-3.1 --name pyannote-3.1
"""
import argparse
import csv
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data/audio"


def write_rttm(annotation, clip: str, path: Path) -> None:
    annotation.uri = clip
    with open(path, "w") as f:
        annotation.write_rttm(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True, help="output folder name under results/diar/")
    ap.add_argument("--clips", nargs="*", help="only these clip names (default: all)")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    out_dir = ROOT / "results/diar" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    # GPU if available; otherwise CPU (slower, same results up to numerics)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    pipe = Pipeline.from_pretrained(args.model, token=os.environ["HF_TOKEN"]).to(device)

    timing_path = out_dir / "timing.csv"
    new_file = not timing_path.exists()
    with open(timing_path, "a", newline="") as tf:
        tw = csv.writer(tf)
        if new_file:
            tw.writerow(["clip", "audio_sec", "compute_sec", "status"])
        wavs = sorted(AUDIO_DIR.glob("*.wav"))
        if args.clips:
            wavs = [w for w in wavs if w.stem in set(args.clips)]
        for i, wav in enumerate(wavs, 1):
            clip = wav.stem
            if (out_dir / f"{clip}.rttm").exists():
                continue
            dur = sf.info(wav).duration
            t0 = time.time()
            try:
                out = pipe(str(wav))
                full = getattr(out, "speaker_diarization", out)       # community-1 vs 3.1 output
                write_rttm(full, clip, out_dir / f"{clip}.rttm")
                excl = getattr(out, "exclusive_speaker_diarization", None)
                if excl is not None:
                    write_rttm(excl, clip, out_dir / f"{clip}.exclusive.rttm")
                status = f"ok, {len(full.labels())} speakers"
            except Exception as e:  # e.g. out of GPU memory on a long clip: log and continue
                status = f"failed: {type(e).__name__}: {str(e)[:150]}"
                torch.cuda.empty_cache()
            dt = time.time() - t0
            tw.writerow([clip, f"{dur:.1f}", f"{dt:.1f}", status]); tf.flush()
            print(f"[{i}/{len(wavs)}] {clip}: {status} ({dur:.0f}s audio in {dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
