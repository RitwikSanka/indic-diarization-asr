"""Module 4 (diarization): tune community-1's clustering on the 20 dev clips.

Failure analysis: community-1 under-counts speakers (14 clips too few, 3 too many) and DER
rises with speaker count. The clustering step decides how many speakers there are:
  threshold (0.6)  agglomerative initialisation threshold (lower -> more clusters)
  Fa (0.07), Fb (0.8)  VBx clustering parameters (acoustic scaling and speaker regularisation)
Segmentation and speaker embeddings are expensive, clustering is cheap, so the first two are
computed once per clip and cached; each parameter set only re-runs clustering.

No ground truth enters the pipeline: the reference is only used to SCORE each setting on dev.
Then the chosen setting is run on all clips: results/diar/pyannote-community-1+tuned/.

Usage:
  uv run python src/tune_pyannote.py tune
  uv run python src/tune_pyannote.py apply --threshold 0.5 --Fa 0.07 --Fb 0.8
"""
import argparse
import csv
import itertools
import os
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline
from pyannote.core import Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

from postprocess_diar import bridge
from score_diarization import load_reference

ROOT = Path(__file__).resolve().parent.parent


def cached_pipeline():
    load_dotenv(ROOT / ".env")
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1",
                                    token=os.environ["HF_TOKEN"]).to(torch.device("cuda"))
    cache: dict = {}
    seg_fn, emb_fn = pipe.get_segmentations, pipe.get_embeddings

    def get_segmentations(file, *a, **k):
        key = ("seg", file["uri"])
        if key not in cache:
            cache[key] = seg_fn(file, *a, **k)
        return cache[key]

    def get_embeddings(file, *a, **k):
        key = ("emb", file["uri"])
        if key not in cache:
            cache[key] = emb_fn(file, *a, **k)
        return cache[key]

    pipe.get_segmentations, pipe.get_embeddings = get_segmentations, get_embeddings
    return pipe


def run(pipe, clip):
    out = pipe({"uri": clip, "audio": str(ROOT / "data/audio" / f"{clip}.wav")})
    return getattr(out, "speaker_diarization", out), getattr(out, "exclusive_speaker_diarization", None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "apply"])
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--Fa", type=float, default=0.07)
    ap.add_argument("--Fb", type=float, default=0.8)
    args = ap.parse_args()
    lengths = {r["clip"]: float(r["clip_len"]) for r in csv.DictReader(open(ROOT / "results/offsets.csv"))}
    split = {r["clip"]: r["split"] for r in csv.DictReader(open(ROOT / "data/labels/split.csv"))}
    pipe = cached_pipeline()

    if args.mode == "tune":
        refs = load_reference("corrected")
        dev = sorted(c for c in lengths if split[c] == "dev")
        grid = list(itertools.product([0.4, 0.5, 0.6, 0.7], [0.07, 0.2], [0.8, 0.4]))
        print("threshold  Fa    Fb   DER%(bridged)  spk_count_correct  mean(hyp-ref)")
        for th, fa, fb in grid:
            pipe.instantiate({"segmentation": {"min_duration_off": 0.0},
                              "clustering": {"threshold": th, "Fa": fa, "Fb": fb}})
            m = DiarizationErrorRate(collar=0.0, skip_overlap=False)
            ok, diff = 0, 0
            t0 = time.time()
            for c in dev:
                full, _ = run(pipe, c)
                m(refs[c], bridge(full, 0.75), uem=Timeline([Segment(0, lengths[c])]))
                nr, nh = len(refs[c].labels()), len(full.labels())
                ok += nr == nh; diff += nh - nr
            print(f"{th:8.2f} {fa:5.2f} {fb:5.2f}   {100*abs(m):8.2f}        {ok:2d}/{len(dev)}           {diff/len(dev):+.2f}"
                  f"   ({time.time()-t0:.0f}s)", flush=True)
    else:
        pipe.instantiate({"segmentation": {"min_duration_off": 0.0},
                          "clustering": {"threshold": args.threshold, "Fa": args.Fa, "Fb": args.Fb}})
        dst = ROOT / "results/diar/pyannote-community-1+tuned"
        dst.mkdir(parents=True, exist_ok=True)
        for c in sorted(lengths):
            if (dst / f"{c}.rttm").exists():
                continue
            full, excl = run(pipe, c)
            full.uri = c
            with open(dst / f"{c}.rttm", "w") as f:
                full.write_rttm(f)
            if excl is not None:
                excl.uri = c
                with open(dst / f"{c}.exclusive.rttm", "w") as f:
                    excl.write_rttm(f)
            print(c, len(full.labels()), "speakers", flush=True)
        (dst / "params.txt").write_text(f"threshold={args.threshold} Fa={args.Fa} Fb={args.Fb}\n")


if __name__ == "__main__":
    main()
