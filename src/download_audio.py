"""Download and cut the audio clips for the assignment.

For every row of youtube_segments.csv:
  1. yt-dlp downloads the FULL audio track of the video once (best audio, no re-encoding)
     to data/full/<video_id>.<ext>. This is much faster than downloading only the window
     (--download-sections streams at ~2x real time; full download is a plain file fetch).
  2. ffmpeg cuts exactly [start_sec, end_sec] and saves 16 kHz mono 16-bit WAV
     (what the assignment asks for): data/audio/<video_id>_<start>_<end>.wav
     `-ss/-to` placed AFTER `-i` makes ffmpeg decode and cut on the exact sample.
  3. The WAV's duration is checked against end_sec - start_sec.

Several videos are processed in parallel (--jobs). Clips that already exist are skipped,
so the script can be re-run after a failure. Results go to results/download_log.csv.

Checked on 9 clips (2026-12-01): this method and the window-only method
(yt-dlp --download-sections --force-keyframes-at-cuts) give the same audio to within 0.001 s.

Usage:
  uv run python src/download_audio.py                                  # all rows
  uv run python src/download_audio.py --ids LctYmmr9-Vg Iqhnt8ENm3U    # only these videos
  uv run python src/download_audio.py --jobs 8
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data/raw/youtube_segments.csv"
FULL_DIR = ROOT / "data/full"
CLIP_DIR = ROOT / "data/audio"
LOG_PATH = ROOT / "results/download_log.csv"
SAMPLE_RATE = 16000


def clip_name(video_id: str, start: float, end: float) -> str:
    """Unique name per row (one video appears twice with different windows)."""
    return f"{video_id}_{start:g}_{end:g}"


def download_full(video_id: str) -> Path:
    """Download the full best-quality audio track once; return its path."""
    def done():
        return [p for p in FULL_DIR.glob(f"{video_id}.*") if not p.name.endswith((".part", ".ytdl"))]
    if done():
        return done()[0]
    subprocess.run(
        ["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", "bestaudio",
         "-o", str(FULL_DIR / f"{video_id}.%(ext)s"),
         f"https://www.youtube.com/watch?v={video_id}"],
        check=True, capture_output=True, text=True,
    )
    return done()[0]


def cut_clip(full_path: Path, start: float, end: float, out_path: Path) -> None:
    """Cut [start, end] seconds from full_path into a 16 kHz mono 16-bit WAV."""
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-i", str(full_path),
         "-ss", f"{start}", "-to", f"{end}",   # after -i => sample-accurate cut
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
         str(out_path)],
        check=True, capture_output=True, text=True,
    )


def process_video(video_id: str, rows: list[dict]) -> list[dict]:
    """Download one video's audio once and cut every window that the CSV asks for."""
    results = []
    for r in rows:
        start, end = float(r["start_sec"]), float(r["end_sec"])
        name = clip_name(video_id, start, end)
        out = CLIP_DIR / f"{name}.wav"
        status, dur = "ok", None
        try:
            if not out.exists():
                cut_clip(download_full(video_id), start, end, out)
            dur = sf.info(out).duration
            if abs(dur - (end - start)) > 0.05:
                status = f"duration mismatch: got {dur:.2f}s, expected {end - start:.2f}s"
        except subprocess.CalledProcessError as e:
            err = (e.stderr or "").strip().splitlines()
            status = "failed: " + (err[-1][:200] if err else "unknown error")
        except IndexError:
            status = "failed: download produced no file"
        results.append({"clip": name, "video_id": video_id, "start_sec": start, "end_sec": end,
                        "status": status, "wav_duration": f"{dur:.3f}" if dur else ""})
        print(f"{name}: {status}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", help="only process these video ids")
    ap.add_argument("--jobs", type=int, default=6, help="videos downloaded in parallel")
    args = ap.parse_args()

    FULL_DIR.mkdir(parents=True, exist_ok=True)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    if args.ids:
        rows = [r for r in rows if r["video_id"] in set(args.ids)]
    by_video: dict[str, list[dict]] = {}
    for r in rows:
        by_video.setdefault(r["video_id"], []).append(r)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        log = [res for batch in pool.map(lambda kv: process_video(*kv), by_video.items()) for res in batch]

    # merge with any earlier log so partial runs accumulate
    old = {}
    if LOG_PATH.exists():
        old = {row["clip"]: row for row in csv.DictReader(open(LOG_PATH, encoding="utf-8"))}
    old.update({row["clip"]: row for row in log})
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "video_id", "start_sec", "end_sec", "status", "wav_duration"])
        w.writeheader()
        w.writerows(sorted(old.values(), key=lambda x: x["clip"]))
    ok = sum(row["status"] == "ok" for row in old.values())
    print(f"\nDONE: {ok}/{len(old)} clips ok. Log: {LOG_PATH}")


if __name__ == "__main__":
    main()
