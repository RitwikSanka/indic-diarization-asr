"""Deliverable table: one row per video, one column per (model, metric). Easy to read in a sheet.

Columns (all on the time-corrected labels, punctuation removed; values in %):
  clip info: clip, video_id, language, split, clip length, reference speakers, label offset
  diarization, per system: DER, JER, predicted speaker count
  ASR + diarization, per system: cpWER, WDER (blank where a system wasn't run on that clip)
  final pipeline: baseline vs improved DER (as given + corrected), cpWER, WDER
Also writes the same table restricted to DER on the labels AS GIVEN, for completeness.

Output: results/tables/results_per_video.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"

DIAR = {"pyannote-community-1": "c1", "pyannote-community-1+bridge0.75": "c1+bridge",
        "pyannote-3.1": "p31", "sortformer-4spk-v2": "sortformer", "diarizen-large-s80-v2": "diarizen",
        "dover3": "fusion3", "dover4": "fusion"}
ASR = {"saaras-v4__pyannote-community-1": "saaras", "saaras-v4-words__dover4": "saaras-windows",
       "indicconformer-ctc__pyannote-community-1": "indicconformer", "mms-1b-all__pyannote-community-1": "mms", "omni-omniASR_CTC_1B_v2+script__pyannote-community-1": "omni+script",
       "whisper-large-v3__pyannote-community-1": "whisper-v3", "whisper-large-v3-turbo__pyannote-community-1": "whisper-turbo"}


def main():
    d = pd.read_csv(T / "diar_per_clip.csv")
    a = pd.read_csv(T / "asr_per_clip.csv")
    off = pd.read_csv(ROOT / "results/offsets.csv")[["clip", "offset"]]
    fpv = pd.read_csv(T / "final_per_video.csv")
    dc = d[d["labels"] == "corrected"]
    base = dc[dc["system"] == "pyannote-community-1"][["clip", "language", "split", "clip_len", "n_ref_speakers"]]
    out = base.copy()
    out.insert(1, "video_id", out["clip"].str.rsplit("_", n=2).str[0])
    out = out.merge(off, on="clip").rename(columns={"clip_len": "clip_len_s", "offset": "label_offset_s"})
    for sys_name, short in DIAR.items():
        x = dc[dc["system"] == sys_name].set_index("clip")
        out[f"DER_{short}"] = out["clip"].map(100 * x["der"])
        out[f"JER_{short}"] = out["clip"].map(100 * x["jer"])
        out[f"spk_{short}"] = out["clip"].map(x["n_hyp_speakers"])
    ac = a[(a["labels"] == "corrected") & (a["punct"] == "removed")]
    for sys_name, short in ASR.items():
        x = ac[ac["system"] == sys_name].set_index("clip")
        out[f"cpWER_{short}"] = out["clip"].map(100 * x["cpwer"])
        out[f"WDER_{short}"] = out["clip"].map(100 * x["wder"])
    f = fpv.set_index("clip")
    for col in ["DER_base_asgiven", "DER_impr_asgiven", "DER_base_corrected", "DER_impr_corrected",
                "cpWER_base", "cpWER_impr", "WDER_base", "WDER_impr"]:
        out[f"final_{col}"] = out["clip"].map(100 * f[col])
    out["final_asr_base"] = out["clip"].map(f["asr_base"])
    out["final_asr_impr"] = out["clip"].map(f["asr_impr"])
    out = out.sort_values(["language", "clip"])
    out.to_csv(T / "results_per_video.csv", index=False, float_format="%.1f")
    print(f"wrote {T / 'results_per_video.csv'}: {out.shape[0]} videos x {out.shape[1]} columns")


if __name__ == "__main__":
    main()
