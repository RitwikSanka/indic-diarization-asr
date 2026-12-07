"""Assemble the submission folder deliverables/ (mirrors My Drive/Sarvam_Assignment/).

  00_README.pdf                          folder guide              (writeup/readme_drive.tex)
  01_Colab_notebook.ipynb                deliverable 1             (notebooks/sarvam_diarization_asr.ipynb)
  02_Results_per_model_per_video.xlsx    deliverable 2             (src/make_results_xlsx.py)
  03_Writeup.pdf                         deliverable 3, 2 pages    (writeup/writeup_2page.tex)
  03b_Detailed_report.pdf                extended writeup          (writeup/main_tables.tex)
  04_Papers_and_Indic_observations.pdf   deliverable 4             (writeup/papers_observations.tex)
Also writes writeup_overleaf.zip with every .tex, numbers.tex and the figures.

Steps: regenerate numbers.tex from the tables, copy figures, compile every LaTeX file twice,
build the Excel workbook, copy the notebook. Usage: uv run python src/make_deliverables.py
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "writeup"
D = ROOT / "deliverables"
# The report itself is finalised in Overleaf (writeup_2page.tex is compiled here only to check it
# fits 2 pages); the Drive folder holds the notebook, the results tables and the papers document.
TEX = {"papers_observations": "03_Papers_and_Indic_observations.pdf"}
CHECK_ONLY = ["writeup_2page"]


def run(cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(map(str, cmd))}")


def main():
    D.mkdir(exist_ok=True)
    run([sys.executable, "src/make_writeup_numbers.py"])
    (W / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "results/figures").glob("fig*.png"):
        shutil.copy(f, W / "figures" / f.name)
    for name, out in TEX.items():
        for _ in range(2):
            run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=W)
        shutil.copy(W / f"{name}.pdf", D / out)
    for name in CHECK_ONLY:
        for _ in range(2):
            run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=W)
        pages = subprocess.run(["pdfinfo", str(W / f"{name}.pdf")], capture_output=True, text=True).stdout
        print(name, [l for l in pages.splitlines() if l.startswith("Pages")])
    run([sys.executable, "src/make_results_xlsx.py"])   # spreadsheet copy, kept inside project/results
    run([sys.executable, "src/make_results_tables.py"])  # deliverable 2 as pictures
    shutil.copy(ROOT / "notebooks/sarvam_diarization_asr.ipynb", D / "01_Colab_notebook.ipynb")
    for old in ["00_README.pdf", "03_Writeup.pdf", "03b_Detailed_report.pdf", "04_Papers_and_Indic_observations.pdf",
                "02_Results_per_model_per_video.xlsx"]:
        (D / old).unlink(missing_ok=True)
    with zipfile.ZipFile(ROOT / "writeup_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(W / "writeup_2page.tex", "main.tex")
        z.write(W / "numbers.tex", "numbers.tex")
        for f in sorted((W / "figures").glob("*.png")):
            z.write(f, f"figures/{f.name}")
    for f in sorted(D.iterdir()):
        print(f.name)


if __name__ == "__main__":
    main()
