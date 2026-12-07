"""Build notebooks/colab_extras.ipynb: runs DiariZen and Omnilingual's LLM ASR on Colab's T4.

Neither fits the laptop (DiariZen: blocked install + old torch; Omnilingual LLM: needs > 4 GB GPU).
The notebook reads audio and code from the project folder on Drive and writes raw outputs back
into it (results/diar/diarizen-large-s80-v2/, results/asr/omni-omniASR_LLM_*__pyannote-community-1/).
Each part builds its own small environment with uv, so Colab's own packages are not disturbed.
Both runners skip clips that are already done, so a disconnected session can simply be re-run.

Usage: uv run python src/build_colab_extras.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("# Extras on Colab: DiariZen (diarization) and Omnilingual LLM (ASR)\n\n"
       "**Runtime → Change runtime type → T4 GPU**, then run the cells in order. Outputs are written into the project "
       "folder on Drive; nothing else is changed. Each part can be run on its own and resumes if the session drops.\n\n"
       "`CLIPS = 'subset'` runs the 53-clip language-balanced subset (~2 h of audio, the same clips Saaras covers); "
       "`'all'` runs all 99 clips (~12 h of audio)."),
    code("DRIVE_PROJECT = '/content/drive/MyDrive/Sarvam_Assignment/project'\n"
         "CLIPS = 'subset'   # 'subset' (53 clips, recommended first) or 'all' (99 clips)\n"
         "OMNI_CARD = 'omniASR_LLM_3B_v2'   # fits a 16 GB T4 in float16; use 'omniASR_LLM_1B_v2' if it runs out of memory\n\n"
         "from google.colab import drive\n"
         "drive.mount('/content/drive')\n"
         "import os, csv, glob, subprocess\n"
         "os.chdir(DRIVE_PROJECT)\n"
         "subset = [r['clip'] for r in csv.DictReader(open('data/labels/saaras_subset.csv'))]\n"
         "allc = sorted(os.path.basename(p)[:-4] for p in glob.glob('data/audio/*.wav'))\n"
         "clips = subset if CLIPS == 'subset' else allc\n"
         "print(len(allc), 'audio files on Drive;', len(clips), 'clips selected')\n"
         "assert len(allc) == 99, 'audio upload to Drive is not complete yet'\n"
         "!pip -q install uv"),
    md("## Part 1: DiariZen (BUT-FIT/diarizen-wavlm-large-s80-md-v2)\nBuilds a Python 3.10 + torch 2.1.1 environment "
       "with DiariZen and its pyannote fork (about 5-8 minutes), then diarizes the selected clips."),
    code("%%bash\nset -e\ncd /content\n"
         "[ -d DiariZen ] || git clone -q --depth 1 https://github.com/BUTSpeechFIT/DiariZen.git\n"
         "[ -d dz ] || uv venv -q dz --python 3.10\n"
         "uv pip install -q --python dz/bin/python torch==2.1.1 torchaudio==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121\n"
         "cd DiariZen\n"
         "uv pip install -q --python ../dz/bin/python -r requirements.txt -c constraints.txt\n"
         "uv pip install -q --python ../dz/bin/python -e .\n"
         "cd pyannote-audio && uv pip install -q --python ../../dz/bin/python -e . -c ../constraints.txt\n"
         "echo DiariZen environment ready"),
    code("p = subprocess.run(['/content/dz/bin/python', 'src/run_diarizen.py', '--clips', *clips], capture_output=True, text=True)\n"
         "print('\\n'.join([l for l in (p.stdout + p.stderr).splitlines() if l.startswith('[') or 'Error' in l][-25:]))\n"
         "print(len(glob.glob('results/diar/diarizen-large-s80-v2/*.rttm')), 'DiariZen RTTM files on Drive')"),
    md("## Part 2: Omnilingual ASR, LLM variant (language-conditioned)\nBuilds a Python 3.11 + fairseq2 environment "
       "(about 3-5 minutes), then transcribes the diarized speaker chunks (the same chunks MMS and Saaras got)."),
    code("%%bash\nset -e\ncd /content\n"
         "[ -d omni ] || uv venv -q omni --python 3.11\n"
         "uv pip install -q --python omni/bin/python omnilingual-asr soundfile 'torchaudio==2.8.0'\n"
         "# fairseq2 pins numpy<2 but the newest pyarrow needs numpy>=2: same two-step fix as on the laptop\n"
         "uv pip install -q --python omni/bin/python 'numpy>=2,<2.3'\n"
         "omni/bin/python -c \"import omnilingual_asr, torch; print('omni ok, torch', torch.__version__, torch.cuda.is_available())\"\n"
         "echo Omnilingual environment ready"),
    code("p = subprocess.run(['/content/omni/bin/python', 'src/run_omni.py', '--card', OMNI_CARD, '--dtype', 'float16',\n"
         "                    '--batch-size', '2', '--clips', *clips], capture_output=True, text=True)\n"
         "print('\\n'.join([l for l in (p.stdout + p.stderr).splitlines() if l.startswith('[') or 'Error' in l][-25:]))\n"
         "print(len(glob.glob(f'results/asr/omni-{OMNI_CARD}__pyannote-community-1/*.json')), 'Omnilingual JSON files on Drive')"),
    md("## Done\nTell Claude; it will copy these outputs back from Drive, score them, and add them to the fusion, "
       "the language routing, the tables and the main notebook.\n\n**Do not click Save** on the main notebook in Colab."),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    out = ROOT / "notebooks/colab_extras.ipynb"
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
