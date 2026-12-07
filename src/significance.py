"""Consistency of improvement: paired per-clip comparison with bootstrap confidence intervals.

For each metric, over the clips where both pipelines have a value:
  mean difference (improved - baseline; negative = better), 95% bootstrap CI (10,000 resamples
  of clips), and how many clips got better / worse / stayed equal.
Input: results/tables/final_per_video.csv. Output: results/tables/significance.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)


def paired(a, b, name, scope):
    d = (b - a).to_numpy()
    boots = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"metric": name, "scope": scope, "clips": len(d), "baseline_mean_%": 100 * a.mean(),
            "improved_mean_%": 100 * b.mean(), "diff_pp": 100 * d.mean(), "ci95_lo_pp": 100 * lo,
            "ci95_hi_pp": 100 * hi, "better": int((d < -1e-9).sum()), "worse": int((d > 1e-9).sum()),
            "same": int((abs(d) <= 1e-9).sum())}


def main():
    f = pd.read_csv(ROOT / "results/tables/final_per_video.csv")
    rows = []
    for scope, sel in [("test", f[f["split"] == "test"]), ("all", f)]:
        for lab in ["asgiven", "corrected"]:
            rows.append(paired(sel[f"DER_base_{lab}"], sel[f"DER_impr_{lab}"], f"DER ({lab})", scope))
        rows.append(paired(sel["JER_base"], sel["JER_impr"], "JER (corrected)", scope))
        o = sel[sel["asr_impr"].str.startswith("routed-")]
        for m in ["cpWER", "WER", "CER", "WDER"]:
            rows.append(paired(o[f"{m}_base"], o[f"{m}_impr"], f"{m} (open-source, routed vs MMS)", scope))
        c = sel[sel["asr_impr"] == "saaras-v4-words"]
        for m in ["cpWER", "WER", "CER", "WDER"]:
            rows.append(paired(c[f"{m}_base"], c[f"{m}_impr"], f"{m} (Saaras-words clips)", scope))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/tables/significance.csv", index=False, float_format="%.2f")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
