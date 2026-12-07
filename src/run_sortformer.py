"""Diarization with NVIDIA Streaming Sortformer 4spk-v2: a non-pyannote, end-to-end diarizer.

Why: pyannote 3.1 and community-1 share one segmentation model, so they aren't independent
baselines. Sortformer is a different design: a single end-to-end network that outputs, frame by
frame, which of up to 4 speakers is active (speakers sorted by arrival time). That gives it
native overlap handling, but a hard limit of 4 speakers (17 of our 99 clips have more).

Runs in its OWN environment (.venvs/nemo: nemo_toolkit[asr]), separate from the main one:
  uv venv .venvs/nemo --python 3.11
  uv pip install --python .venvs/nemo/bin/python "nemo_toolkit[asr]" soundfile

Settings: the streaming configuration from the model card (chunk_len 340, right context 40,
fifo_len 40, spkcache_update_period 300), which handles long recordings in bounded memory.
No speaker count is given to the model.

Output: results/diar/sortformer-4spk-v2/<clip>.rttm (+ timing.csv). Scored with
src/score_diarization.py like every other system.

Usage:
  .venvs/nemo/bin/python src/run_sortformer.py [--clips ...]
"""
import argparse
import csv
import time
from pathlib import Path

import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*")
    args = ap.parse_args()
    out_dir = ROOT / "results/diar/sortformer-4spk-v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SortformerEncLabelModel.from_pretrained("nvidia/diar_streaming_sortformer_4spk-v2")
    model.eval()
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300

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
                with torch.no_grad():
                    segs = model.diarize(audio=[str(wav)], batch_size=1)[0]
                lines, spk = [], set()
                for s in segs:  # "begin end speaker_k"
                    b, e, k = s.split() if isinstance(s, str) else (s[0], s[1], s[2])
                    b, e = float(b), float(e)
                    if e > b:
                        lines.append(f"SPEAKER {clip} 1 {b:.3f} {e - b:.3f} <NA> <NA> {k} <NA> <NA>\n")
                        spk.add(k)
                (out_dir / f"{clip}.rttm").write_text("".join(lines))
                status = f"ok, {len(spk)} speakers"
            except Exception as ex:  # e.g. out of GPU memory: log and continue
                status = f"failed: {type(ex).__name__}: {str(ex)[:150]}"
                torch.cuda.empty_cache()
            dt = time.time() - t0
            tw.writerow([clip, f"{dur:.1f}", f"{dt:.1f}", status]); tf.flush()
            print(f"[{i}/{len(wavs)}] {clip}: {status} ({dur:.0f}s audio in {dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
