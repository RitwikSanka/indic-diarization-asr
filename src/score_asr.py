"""Score speaker-attributed transcripts: cpWER, WDER, and plain WER.

Text cleanup (src/textnorm.py) is applied to reference and hypothesis alike: native-script
words only (bracketed English glosses dropped), tags removed, punctuation removed
(keep_punct=False, the headline) or kept (keep_punct=True, reported alongside).

Metrics per clip:
  cpWER  concatenated minimum-permutation WER (meeteval). All words of each speaker are joined
         into one string per speaker; reference and system speakers are matched one-to-one in
         the best way; errors are counted over all speakers. Unmatched speakers' words are all
         errors. Captures both wrong words and wrong speaker attribution.
  WER    speaker-agnostic: all reference words in time order vs all system words in time
         order. cpWER - WER is roughly the cost of speaker attribution.
  CER    speaker-agnostic character error rate (spaces ignored), like WER but on characters.
         Fairer for agglutinative languages (Malayalam, Tamil, Telugu, Kannada) where one long
         word carries a lot, and for word-splitting differences ("स्पेशलचा" vs "स्पेशल चा").
  WDER   word diarization error rate (Shafey et al., 2019): align reference and system words
         speaker-agnostically (Levenshtein); for the aligned pairs (correct words and
         substitutions), map system speakers to reference speakers one-to-one to maximise
         agreement (Hungarian method); WDER = aligned pairs with the wrong speaker / all
         aligned pairs. Overlap: reference words are ordered by segment start time, so
         overlapped words of two speakers are interleaved by when each segment starts.

Totals: "overall" = summed errors / summed reference words (each word counts equally).

Usage:
  uv run python src/score_asr.py whisper-large-v3__pyannote-community-1 mms-1b-all__pyannote-community-1 ...
Outputs: results/tables/asr_per_clip.csv, asr_summary.csv, asr_by_language.csv
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from meeteval.io import SegLST
from meeteval.wer import cpwer
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from hypotheses import load_system
from textnorm import normalize

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/tables"


def clean(segs: list[dict], keep_punct: bool) -> list[dict]:
    out = []
    for s in segs:
        w = normalize(s["words"], keep_punct=keep_punct)
        if w:
            out.append({**s, "words": w})
    return out


def word_stream(segs: list[dict]) -> tuple[list[str], list[str]]:
    words, spks = [], []
    for s in sorted(segs, key=lambda s: (s["start_time"], s["end_time"])):
        for w in s["words"].split():
            words.append(w)
            spks.append(s["speaker"])
    return words, spks


def wer_and_wder(ref: list[dict], hyp: list[dict]) -> dict:
    rw, rs = word_stream(ref)
    hw, hs = word_stream(hyp)
    vocab: dict[str, int] = {}
    ri = [vocab.setdefault(w, len(vocab)) for w in rw]
    hi = [vocab.setdefault(w, len(vocab)) for w in hw]
    ops = Levenshtein.opcodes(ri, hi)
    sub = ins = dele = 0
    pairs = []
    for op in ops:
        if op.tag == "equal" or op.tag == "replace":
            n = min(op.src_end - op.src_start, op.dest_end - op.dest_start)
            pairs += [(rs[op.src_start + k], hs[op.dest_start + k]) for k in range(n)]
            if op.tag == "replace":
                sub += n
                ins += (op.dest_end - op.dest_start) - n
                dele += (op.src_end - op.src_start) - n
        elif op.tag == "insert":
            ins += op.dest_end - op.dest_start
        elif op.tag == "delete":
            dele += op.src_end - op.src_start
    wder_errors = 0
    if pairs:
        rspk = sorted({a for a, _ in pairs}); hspk = sorted({b for _, b in pairs})
        cnt = Counter(pairs)
        m = np.array([[cnt[(a, b)] for b in hspk] for a in rspk])
        r_idx, c_idx = linear_sum_assignment(-m)
        wder_errors = len(pairs) - int(m[r_idx, c_idx].sum())
    rc, hc = "".join(rw), "".join(hw)
    return {"ref_words": len(rw), "wer_errors": sub + ins + dele,
            "wder_errors": wder_errors, "aligned": len(pairs),
            "ref_chars": len(rc), "cer_errors": Levenshtein.distance(rc, hc)}


def main(systems: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    langs = {r["clip"]: r["language"] for r in csv.DictReader(open(ROOT / "data/labels/clip_language.csv", encoding="utf-8"))}
    subset = {r["clip"] for r in csv.DictReader(open(ROOT / "data/labels/saaras_subset.csv"))}
    split = {r["clip"]: r["split"] for r in csv.DictReader(open(ROOT / "data/labels/split.csv"))}
    rows = []
    for version in ["corrected", "asgiven"]:
        refs_all = json.load(open(ROOT / "data/labels" / version / "ref_seglst.json", encoding="utf-8"))
        by_clip: dict[str, list] = {}
        for s in refs_all:
            by_clip.setdefault(s["session_id"], []).append(s)
        for system in systems:
            for clip, ref_raw in sorted(by_clip.items()):
                hyp_raw = load_system(system, clip)
                if hyp_raw is None:
                    continue
                for keep_punct in (False, True):
                    ref, hyp = clean(ref_raw, keep_punct), clean(hyp_raw, keep_punct)
                    cp = cpwer(SegLST(ref), SegLST(hyp) if hyp else SegLST([]))[clip] if hyp else None
                    ww = wer_and_wder(ref, hyp)
                    cp_err = cp.errors if cp else ww["ref_words"]
                    rows.append({
                        "labels": version, "system": system, "punct": "kept" if keep_punct else "removed",
                        "clip": clip, "language": langs.get(clip, ""), "in_saaras_subset": clip in subset, "split": split.get(clip, ""),
                        "ref_words": ww["ref_words"], "cpwer_errors": cp_err,
                        "cpwer": cp_err / max(ww["ref_words"], 1),
                        "wer_errors": ww["wer_errors"], "wer": ww["wer_errors"] / max(ww["ref_words"], 1),
                        "wder_errors": ww["wder_errors"], "aligned": ww["aligned"],
                        "ref_chars": ww["ref_chars"], "cer_errors": ww["cer_errors"],
                        "cer": ww["cer_errors"] / max(ww["ref_chars"], 1),
                        "wder": ww["wder_errors"] / max(ww["aligned"], 1),
                        "missed_speakers": cp.missed_speaker if cp else None,
                        "falarm_speakers": cp.falarm_speaker if cp else None,
                    })
    df = pd.DataFrame(rows)
    # Merge with earlier results: replace only the systems scored now, keep all others,
    # so scoring a subset of systems never deletes the rest of the table.
    prev_path = OUT / "asr_per_clip.csv"
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        df = pd.concat([prev[~prev["system"].isin(systems)], df], ignore_index=True)
    df.to_csv(prev_path, index=False, float_format="%.4f")

    def summ(g):
        return pd.Series({"clips": len(g), "ref_words": g.ref_words.sum(),
                          "cpWER_%": 100 * g.cpwer_errors.sum() / g.ref_words.sum(),
                          "WER_%": 100 * g.wer_errors.sum() / g.ref_words.sum(),
                          "CER_%": 100 * g.cer_errors.sum() / max(g.ref_chars.sum(), 1),
                          "WDER_%": 100 * g.wder_errors.sum() / max(g.aligned.sum(), 1),
                          "cpWER_mean_%": 100 * g.cpwer.mean()})
    parts = []
    # "all available" = every clip the system has output for (Saaras: 53, Saaras-words: 28, others: 99)
    for scope, sel in [("all available", df), ("saaras subset", df[df.in_saaras_subset]),
                       ("test, available", df[df["split"] == "test"])]:
        s = sel.groupby(["labels", "punct", "system"]).apply(summ).reset_index()
        s.insert(0, "scope", scope)
        parts.append(s)
    summary = pd.concat(parts)
    summary.to_csv(OUT / "asr_summary.csv", index=False, float_format="%.2f")
    bylang = df.groupby(["labels", "punct", "system", "language"]).apply(summ).reset_index()
    bylang.to_csv(OUT / "asr_by_language.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 220)
    print(summary[(summary.labels == "corrected") & (summary.punct == "removed")].round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
