"""Recompute every label file, score, table and figure from the raw model outputs, in order.

Use after any change to the labels, text cleanup or scoring code. No model is re-run.
Order: labels (as given + corrected) -> diarization post-processing and fusion ->
diarization scores -> ASR scores -> routing -> final table -> significance -> failure analysis
-> per-video table -> figures.

Usage: uv run python src/rescore_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DIAR = ["pyannote-community-1", "pyannote-3.1", "pyannote-community-1+bridge0.75", "pyannote-3.1+bridge0.75",
        "sortformer-4spk-v2", "sortformer-4spk-v2+bridge0.5", "dover3",
        "diarizen-large-s80-v2", "diarizen-large-s80-v2+bridge0.75", "dover4"]
ASR = ["whisper-large-v3__pyannote-community-1", "whisper-large-v3__pyannote-3.1",
       "whisper-large-v3-turbo__pyannote-community-1", "mms-1b-all__pyannote-community-1",
       "mms-1b-all+smooth__pyannote-community-1", "mms-1b-all-words__pyannote-community-1",
       "saaras-v4__pyannote-community-1", "saaras-v4+ovl__pyannote-community-1",
       "saaras-v4+ovlf__pyannote-community-1", "saaras-v4+smooth__pyannote-community-1",
       "saaras-v4-words__pyannote-community-1", "omni-omniASR_CTC_1B_v2__pyannote-community-1",
       "omni-omniASR_CTC_1B_v2+script__pyannote-community-1", "mms-1b-all+script__pyannote-community-1",
       "saaras-v4-words__dover3", "whisper-large-v3__dover3", "mms-1b-all-words__dover3",
       "indicconformer-ctc__pyannote-community-1", "saaras-v4-words__dover4",
       "indicconformer-ctc__dover4", "indicconformer-ctc+relabel__dover4"]

STEPS = [
    ["labels.py"],
    ["labels.py", "--offsets", "results/offsets.csv", "--name", "corrected"],
    ["postprocess_diar.py", "apply", "--system", "pyannote-community-1", "--gap", "0.75"],
    ["postprocess_diar.py", "apply", "--system", "pyannote-3.1", "--gap", "0.75"],
    ["postprocess_diar.py", "apply", "--system", "sortformer-4spk-v2", "--gap", "0.5"],
    ["fuse_diarization.py", "--name", "dover3"],
    ["postprocess_diar.py", "apply", "--system", "diarizen-large-s80-v2", "--gap", "0.75"],
    # 4-way fusion (DiariZen ran on the 53-clip subset on Colab; elsewhere this equals the 3-way fusion)
    ["fuse_diarization.py", "--name", "dover4", "pyannote-community-1+bridge0.75", "diarizen-large-s80-v2+bridge0.75",
     "pyannote-3.1+bridge0.75", "sortformer-4spk-v2+bridge0.5"],
    ["score_diarization.py", *DIAR],
    ["score_asr.py", *ASR],
    ["choose_routing.py"],
    ["make_final_table.py"],
    ["significance.py"],
    ["failure_analysis.py"],  # (its printed summary is saved below)
    ["make_wide_table.py"],
    ["make_figures.py"],
]


def main():
    for step in STEPS:
        print("$", " ".join(step), flush=True)
        p = subprocess.run([sys.executable, str(ROOT / "src" / step[0]), *step[1:]], cwd=ROOT,
                           capture_output=True, text=True)
        tail = [l for l in (p.stdout + p.stderr).splitlines() if "Warning" not in l and "warn" not in l][-3:]
        print("\n".join("   " + l for l in tail), flush=True)
        if p.returncode:
            raise SystemExit(f"step failed: {step}")
        if step[0] == "failure_analysis.py":  # the writeup numbers read this summary
            (ROOT / "results/tables/failure_analysis.txt").write_text(p.stdout)
    print("all steps done")


if __name__ == "__main__":
    main()
