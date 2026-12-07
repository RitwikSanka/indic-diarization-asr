"""Module 4 (diarization): fuse several diarization outputs with DOVER-Lap.

DOVER-Lap (Raj et al., IEEE SLT 2021, arXiv 2011.01997) maps speaker labels across systems and
lets them vote per region, overlap included. The inputs are listed in rank order (best system
first); with rank weighting the first input counts most. No ground truth is used.

Inputs (each a folder of per-clip RTTMs under results/diar/): by default
  pyannote-community-1+bridge0.75, pyannote-3.1+bridge0.75, sortformer-4spk-v2+bridge0.5
Output: results/diar/<name>/<clip>.rttm

Usage:
  uv run python src/fuse_diarization.py --name dover3 sys1 sys2 sys3
"""
import argparse
import shutil
import subprocess
import sysconfig
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dover3")
    ap.add_argument("--gaussian", default="0.5")
    ap.add_argument("systems", nargs="*", default=["pyannote-community-1+bridge0.75", "pyannote-3.1+bridge0.75",
                                                   "sortformer-4spk-v2+bridge0.5"])
    args = ap.parse_args()
    out_dir = ROOT / "results/diar" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        inputs = []
        for s in args.systems:  # one combined RTTM per system, all clips
            p = Path(tmp) / f"{s}.rttm"
            with open(p, "w") as f:
                for r in sorted((ROOT / "results/diar" / s).glob("*.rttm")):
                    if not r.name.endswith(".exclusive.rttm"):
                        f.write(r.read_text())
            inputs.append(str(p))
        fused = Path(tmp) / "fused.rttm"
        # the dover-lap program sits next to the Python in a venv, but in /usr/local/bin on Colab
        dover = next((str(c) for c in [Path(sys.executable).parent / "dover-lap",
                                       Path(sysconfig.get_path("scripts")) / "dover-lap"] if c.exists()),
                     None) or shutil.which("dover-lap")
        if dover is None:
            raise SystemExit("dover-lap not found: pip install dover-lap==1.3.1")
        subprocess.run([dover, str(fused), *inputs, "--label-mapping", "hungarian", "--second-maximal",
                        "--gaussian-filter-std", args.gaussian], check=True, capture_output=True, text=True)
        per = defaultdict(list)
        for line in open(fused):
            p = line.split()
            if p and p[0] == "SPEAKER":
                per[p[1]].append(line)
        for clip, lines in per.items():
            (out_dir / f"{clip}.rttm").write_text("".join(lines))
    (out_dir / "inputs.txt").write_text("\n".join(args.systems) + f"\ngaussian={args.gaussian}\n")
    print(f"fused {len(args.systems)} systems -> {out_dir} ({len(per)} clips)")


if __name__ == "__main__":
    main()
