"""Module 4 (ASR, open-source): choose, per language, which open ASR to use, on DEV clips only.

Candidates: MMS-1B (language adapters), Omnilingual CTC-1B + Indic script repair, and AI4Bharat
IndicConformer-600M (CTC) (the CTC
model is language-agnostic and often writes the wrong script; `+script` maps letters into the
detected language's script, see src/hypotheses.py). For each language, the candidate with the
lower cpWER on that language's dev clips is chosen. At run time the language comes from audio LID.

Output: results/tables/routing_choice.csv (language -> system); prints the test-set result,
plus the oracle routing chosen on TEST (an upper bound only, not a valid pipeline).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
CANDIDATES = ["mms-1b-all__pyannote-community-1", "omni-omniASR_CTC_1B_v2+script__pyannote-community-1",
              "indicconformer-ctc__pyannote-community-1"]


def totals(sel):
    return (100 * sel.cpwer_errors.sum() / sel.ref_words.sum(), 100 * sel.cer_errors.sum() / sel.ref_chars.sum(),
            100 * sel.wder_errors.sum() / sel.aligned.sum())


def route_by(x):
    g = x.groupby(["language", "system"]).agg(e=("cpwer_errors", "sum"), n=("ref_words", "sum"))
    return (g.e / g.n).unstack().idxmin(axis=1)


def main():
    d = pd.read_csv(T / "asr_per_clip.csv")
    d = d[(d["labels"] == "corrected") & (d["punct"] == "removed") & d["system"].isin(CANDIDATES)]
    route = route_by(d[d["split"] == "dev"])
    route.rename("system").to_csv(T / "routing_choice.csv")
    print("routing chosen on dev:", {l: ("indicconformer" if "indic" in s else "omni+script" if "omni" in s else "mms") for l, s in route.items()})
    t = d[d["split"] == "test"]
    routed = pd.concat([t[(t["language"] == l) & (t["system"] == s)] for l, s in route.items()])
    oracle = route_by(t)
    orc = pd.concat([t[(t["language"] == l) & (t["system"] == s)] for l, s in oracle.items()])
    for name, sel in [("MMS only", t[t["system"] == CANDIDATES[0]]), ("Omni+script only", t[t["system"] == CANDIDATES[1]]),
                      ("routed (dev choice)", routed), ("oracle (test choice, upper bound)", orc)]:
        cp, cer, wd = totals(sel)
        print(f"test {len(sel):2d} clips  {name:34s} cpWER {cp:.1f}  CER {cer:.1f}  WDER {wd:.1f}")


if __name__ == "__main__":
    main()
