"""Estimate, for each clip, how many seconds late the ground-truth labels are.

Idea: line up two speech/silence patterns.
  - From the AUDIO: Silero VAD (a small speech/no-speech detector, not one of the diarization
    or ASR systems we benchmark) gives, every 32 ms, the probability that someone is speaking.
  - From the LABELS: 1 where any labelled segment with real words is active, else 0.
    Tag-only segments (<noise>, <laughter>, ...) are left out because VAD may not call them speech.
Slide the label pattern over the audio pattern in 10 ms steps. The shift where they agree best
(highest correlation) is the estimated offset: label time = audio time + offset.

Output: results/offsets.csv with, per clip:
  overflow      how far labels run past the clip end (for comparison)
  best_shift    shift with the highest correlation
  corr_at_0     correlation with labels as given
  corr_best     correlation at best_shift
  offset        the offset actually applied for the corrected labels (see POLICY below)

Usage:
  uv run python src/estimate_offsets.py
"""
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad

from labels import build, load_rows, clip_name, UNAVAILABLE

ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = ROOT / "data/audio"
OUT = ROOT / "results/offsets.csv"
SR = 16000
STEP = 0.01                     # 10 ms frames
SHIFTS = np.round(np.arange(-2.0, 10.0 + 1e-9, STEP), 2)  # search range, seconds
TAG_ONLY = re.compile(r"^(\s*<[^>]*>\s*)+$")

# POLICY: apply the estimated shift only when it is clearly better than no shift.
MIN_SHIFT = 0.25                # smaller shifts are within normal labelling jitter
MIN_GAIN = 0.02                 # corr_best must beat corr_at_0 by at least this much
MIN_CORR = 0.25                 # below this the VAD fit is too weak to trust -> flag, use fallback
# Allowed range: labels can't be shifted by more than start_sec (the video starts at 0), and
# a clearly negative shift has no physical explanation. Search only within [-0.5, start_sec + 0.5].


def vad_frames(wav_path: Path, model) -> np.ndarray:
    """Speech probability per 10 ms frame for the whole clip."""
    audio, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR
    with torch.no_grad():
        probs = model.audio_forward(torch.from_numpy(audio), sr=SR).squeeze(0).numpy()  # one per 512 samples (32 ms)
    n = int(len(audio) / SR / STEP)
    idx = np.minimum((np.arange(n) * STEP * SR / 512).astype(int), len(probs) - 1)
    return probs[idx]


def label_frames(segs, total_seconds: float) -> np.ndarray:
    """1 where any real-word segment is active, on a 10 ms grid covering total_seconds."""
    lab = np.zeros(int(total_seconds / STEP) + 1, dtype=np.float32)
    for s in segs:
        if TAG_ONLY.match(s.text):
            continue
        lab[int(s.start / STEP):int(s.end / STEP)] = 1.0
    return lab


def best_shift(v: np.ndarray, lab: np.ndarray, max_shift: float) -> tuple[float, float, float, np.ndarray]:
    """Correlate audio frames v[t] with label frames lab[t + shift] for every allowed shift."""
    n = len(v)
    corrs = np.full(len(SHIFTS), np.nan)
    for i, s in enumerate(SHIFTS):
        if s < -0.5 or s > max_shift:
            continue
        k = int(round(s / STEP))
        t0 = max(0, -k)                       # audio frames whose label time is >= 0
        seg_l = lab[t0 + k: n + k]
        seg_v = v[t0: t0 + len(seg_l)]
        if len(seg_l) < n * 0.8 or seg_l.std() == 0 or seg_v.std() == 0:
            continue
        corrs[i] = np.corrcoef(seg_v, seg_l)[0, 1]
    i_best = int(np.nanargmax(corrs))
    i_zero = int(np.where(SHIFTS == 0)[0][0])
    return float(SHIFTS[i_best]), float(corrs[i_zero]), float(corrs[i_best]), corrs


def main() -> None:
    model = load_silero_vad()
    segs_all, _, lengths = build(offsets=None)
    # untrimmed label times are needed to slide past the clip end, so re-parse without trimming
    from labels import parse_row
    rows = {clip_name(r["video_id"], float(r["start_sec"]), float(r["end_sec"])): r
            for r in load_rows() if r["video_id"] not in UNAVAILABLE}
    out = []
    for clip, row in rows.items():
        segs = [s for s in parse_row(row) if s.end > s.start]
        dur = lengths[clip]
        last = max(s.end for s in segs)
        v = vad_frames(AUDIO_DIR / f"{clip}.wav", model)
        lab = label_frames(segs, max(last, dur) + SHIFTS.max() + 1)
        start_sec = float(row["start_sec"])
        shift, c0, cb, _ = best_shift(v, lab, max_shift=min(SHIFTS.max(), start_sec + 0.5))
        overflow = last - dur
        if cb < MIN_CORR:
            # weak fit: fall back to the overflow (how far labels run past the end), if plausible
            apply = round(overflow, 2) if MIN_SHIFT <= overflow <= start_sec else 0.0
            method = "FLAG: weak VAD fit, overflow fallback"
        elif shift >= MIN_SHIFT and cb - c0 >= MIN_GAIN:
            apply, method = shift, "vad"
        else:
            apply, method = 0.0, "vad: no shift needed"
        out.append({"clip": clip, "start_sec": row["start_sec"], "clip_len": dur,
                    "overflow": round(overflow, 2), "best_shift": shift,
                    "corr_at_0": round(c0, 3), "corr_best": round(cb, 3),
                    "gain": round(cb - c0, 3), "offset": apply, "method": method})
        print(f"{clip:28s} overflow {overflow:+6.2f}  best {shift:+6.2f}  corr {c0:.3f} -> {cb:.3f}  applied {apply:+.2f}  {method}", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
