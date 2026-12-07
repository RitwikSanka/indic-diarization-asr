"""Transcribe every WHOLE clip with Whisper (faster-whisper) and save words with timestamps.

Whole clips are transcribed (not diarized segments) so the overlap strategy stays open:
words can be assigned to speakers later using any diarization output.

Language: taken from data/labels/clip_language.csv, which is derived from the REFERENCE text.
This is the decision for baselines (2026-12-02) and must be disclosed in the writeup.
Whisper has no Odia ("or"); for those clips the language is left to Whisper's own detection,
and the detected language is recorded.

Settings: vad_filter=True (faster-whisper's built-in Silero VAD skips silence, which reduces
hallucinated text), condition_on_previous_text=False (reduces repetition loops), beam_size=5.

Outputs in results/asr/whisper-<model>/:
  <clip>.json   {"clip", "language_given", "language_detected", "language_prob",
                 "segments": [{"start","end","text","words":[{"start","end","word","prob"}]}]}
  timing.csv    clip, seconds of audio, seconds of compute, status

Clips that already have a .json are skipped, so the script can be re-run after a crash.

Usage:
  uv run python src/run_whisper.py --model large-v3
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# faster-whisper (CTranslate2) needs CUDA 12 cuBLAS/cuDNN. On the laptop they come from pip
# packages in the venv (torch itself uses CUDA 13), so load them before importing faster_whisper.
# (Setting LD_LIBRARY_PATH from inside Python is too late; preloading the .so files works.)
# On Colab the same pip packages (nvidia-cublas-cu12, nvidia-cudnn-cu12) are installed by the
# notebook's setup cell; search every site-packages folder of the running Python for them.
import ctypes  # noqa: E402
import site  # noqa: E402
_SP = site.getsitepackages() + [site.getusersitepackages(), str(ROOT / ".venv/lib/python3.11/site-packages")]
for _lib in ["cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn.so.9"]:
    for _d in _SP:
        if (Path(_d) / "nvidia" / _lib).exists():
            ctypes.CDLL(str(Path(_d) / "nvidia" / _lib), mode=ctypes.RTLD_GLOBAL)
            break

import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from faster_whisper.tokenizer import _LANGUAGE_CODES  # noqa: E402

AUDIO_DIR = ROOT / "data/audio"
LANG_CSV = ROOT / "data/labels/clip_language.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--compute-type", default="int8_float16")
    ap.add_argument("--name", help="output folder name under results/asr/ (default whisper-<model>)")
    ap.add_argument("--clips", nargs="*", help="only these clip names (default: all)")
    args = ap.parse_args()

    langs = {r["clip"]: r["code"] for r in csv.DictReader(open(LANG_CSV, encoding="utf-8"))}
    out_dir = ROOT / "results/asr" / (args.name or f"whisper-{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    import ctranslate2
    # GPU if available; otherwise CPU with int8 (slower)
    on_gpu = ctranslate2.get_cuda_device_count() > 0
    print("device:", "cuda" if on_gpu else "cpu", flush=True)
    model = WhisperModel(args.model, device="cuda" if on_gpu else "cpu",
                         compute_type=args.compute_type if on_gpu else "int8")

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
            if (out_dir / f"{clip}.json").exists():
                continue
            given = langs.get(clip, "")
            lang = given if given in _LANGUAGE_CODES else None  # None -> Whisper detects
            dur = sf.info(wav).duration
            t0 = time.time()
            try:
                # read the 16 kHz mono WAV ourselves (same samples as faster-whisper's own decoder),
                # so no PyAV is needed: newer PyAV versions break faster-whisper's decode_audio
                audio, sr = sf.read(wav, dtype="float32")
                assert sr == 16000 and audio.ndim == 1, (sr, audio.shape)
                segs, info = model.transcribe(audio, language=lang, word_timestamps=True,
                                              vad_filter=True, condition_on_previous_text=False,
                                              beam_size=5)
                segments = [{"start": s.start, "end": s.end, "text": s.text,
                             "words": [{"start": w.start, "end": w.end, "word": w.word,
                                        "prob": round(w.probability, 3)} for w in (s.words or [])]}
                            for s in segs]
                json.dump({"clip": clip, "language_given": given, "language_used": lang,
                           "language_detected": info.language,
                           "language_prob": round(info.language_probability, 3),
                           "segments": segments},
                          open(out_dir / f"{clip}.json", "w", encoding="utf-8"), ensure_ascii=False)
                status = f"ok, lang {lang or 'auto->' + info.language}, {sum(len(s['words']) for s in segments)} words"
            except Exception as e:
                status = f"failed: {type(e).__name__}: {str(e)[:150]}"
            dt = time.time() - t0
            tw.writerow([clip, f"{dur:.1f}", f"{dt:.1f}", status]); tf.flush()
            print(f"[{i}/{len(wavs)}] {clip}: {status} ({dur:.0f}s audio in {dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
