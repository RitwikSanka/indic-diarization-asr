"""Build the submission notebook from the code in src/ (single source of truth).

The notebook is self-contained: every src/*.py file is embedded as a `%%writefile` cell, so a
reviewer opening it from Drive sees all code. Then one cell per pipeline step runs that code.

RUN_FULL (top of the notebook):
  False (default): heavy steps (download, diarization, ASR, API calls) are skipped when their
                   outputs already exist in the project folder (shipped on Drive), and all
                   labels, metrics and tables are recomputed live.
  True:            every step runs from the audio (several hours; Saaras costs API credit).
Every heavy script also skips clips whose output already exists, so re-running resumes.

Usage:
  uv run python src/build_notebook.py            # writes notebooks/sarvam_diarization_asr.ipynb
  uv run python src/build_notebook.py --execute  # also runs it here and saves the outputs
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks/sarvam_diarization_asr.ipynb"

SRC_ORDER = ["textnorm", "labels", "language", "download_audio", "estimate_offsets", "segments",
             "run_diarization", "run_sortformer", "postprocess_diar", "fuse_diarization", "run_whisper", "run_mms", "run_saaras",
             "detect_language", "detect_language_saaras", "run_overlap_asr", "run_saaras_words",
             "run_mms_words", "tune_pyannote", "run_omni", "run_indicconformer", "relabel_chunks", "run_diarizen", "choose_routing", "hypotheses", "score_diarization",
             "score_asr", "make_final_table", "significance", "failure_analysis", "make_figures", "make_wide_table", "rescore_all", "make_writeup_numbers", "make_results_tables"]

PINNED = ("pyannote.audio==4.1.1 pyannote.metrics==4.2.0 pyannote.core==6.1.0 meeteval==0.4.3 "
          "faster-whisper==1.2.1 ctranslate2==4.9.1 transformers==5.25.0 silero-vad==6.3 "
          "soundfile==0.14.0 python-dotenv==1.2.4 rapidfuzz==3.14.6 jiwer==4.0.0 dover-lap==1.3.1 yt-dlp==2026.10.21")

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        md("# Sarvam ASR assignment: diarization + ASR benchmarking on 99 Indic YouTube clips\n\n"
           "Pipeline: **Step 1** audio extraction → **labels** (parsing, time-offset check, language) → "
           "**Step 2** diarization baselines (DER, JER, speaker count; overlap scored) → "
           "**Step 3** ASR baselines (cpWER, WDER, plus WER/CER) → **Step 4** improved pipeline.\n\n"
           "**How to run.** In Colab, add the secrets `HF_TOKEN` and `SARVAM_API_KEY` (key icon, left bar), "
           "put the project folder on Drive and set `DRIVE_PROJECT` below. With `RUN_FULL = False` the heavy "
           "steps reuse the raw model outputs shipped in `results/` (produced by this exact code) and all "
           "metrics/tables are recomputed. With `RUN_FULL = True` everything is recomputed from audio.\n\n"
           "**Where the full runs were done:** a laptop RTX 3050 (4 GB); timings are in `results/*/timing.csv`."),
        code("RUN_FULL = False   # True = recompute everything from audio (hours; Saaras uses API credit)\n"
             "DRIVE_PROJECT = '/content/drive/MyDrive/Sarvam_Assignment/project'\n\n"
             "import os, sys, subprocess\n"
             "IN_COLAB = 'google.colab' in sys.modules\n"
             "if IN_COLAB:\n"
             "    from google.colab import drive, userdata\n"
             "    drive.mount('/content/drive')\n"
             "    os.chdir(DRIVE_PROJECT)\n"
             f"    subprocess.run(f'{{sys.executable}} -m pip install -q {PINNED}', shell=True, check=True)\n"
             "    # faster-whisper (CTranslate2) is built for CUDA 12; newer Colab images ship CUDA 13 only\n"
             "    subprocess.run(f'{sys.executable} -m pip install -q nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\"', shell=True, check=True)\n"
             "    for k in ['HF_TOKEN', 'SARVAM_API_KEY']:\n"
             "        try:\n"
             "            os.environ[k] = userdata.get(k)\n"
             "        except Exception:\n"
             "            print('secret not set:', k)\n"
             "else:\n"
             "    # laptop: project root = parent of notebooks/; faster-whisper needs the CUDA-12 libs from the venv\n"
             "    if os.path.basename(os.getcwd()) == 'notebooks':\n"
             "        os.chdir('..')\n"
             "    nv = os.path.join(sys.prefix, 'lib/python3.11/site-packages/nvidia')\n"
             "    os.environ['LD_LIBRARY_PATH'] = f'{nv}/cublas/lib:{nv}/cudnn/lib:' + os.environ.get('LD_LIBRARY_PATH', '')\n"
             "os.makedirs('src', exist_ok=True)\n"
             "print('project folder:', os.getcwd(), '| Colab:', IN_COLAB, '| RUN_FULL:', RUN_FULL)"),
        code("import pandas as pd\n"
             "pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)\n\n"
             "def run(script, *args, heavy=False, done_if=None):\n"
             "    \"\"\"Run src/<script> with this Python. Heavy steps are skipped unless RUN_FULL or their output is missing.\"\"\"\n"
             "    if heavy and not RUN_FULL and done_if and os.path.exists(done_if):\n"
             "        print(f'skip {script} (RUN_FULL=False, outputs exist: {done_if})'); return\n"
             "    cmd = [sys.executable, f'src/{script}', *args]\n"
             "    print('$', ' '.join(cmd))\n"
             "    p = subprocess.run(cmd, capture_output=True, text=True)\n"
             "    out = [l for l in (p.stdout + p.stderr).splitlines() if 'Warning' not in l and 'warn' not in l]\n"
             "    print('\\n'.join(out[-15:]))\n"
             "    if p.returncode: raise RuntimeError(f'{script} failed')"),
        md("## Code\nEvery module of the pipeline. Each file's docstring explains what it does and why."),
    ]
    for name in SRC_ORDER:
        text = (ROOT / "src" / f"{name}.py").read_text()
        cells.append(code(f"%%writefile src/{name}.py\n{text}"))

    cells += [
        md("## Step 1: audio extraction\n`yt-dlp` downloads each video's audio, `ffmpeg` cuts exactly "
           "[start_sec, end_sec] to 16 kHz mono WAV. 99/100 clips: `GUVrL5ltiP4` is no longer on YouTube."),
        code("run('download_audio.py', heavy=True, done_if='results/download_log.csv')\n"
             "log = pd.read_csv('results/download_log.csv'); print(log.status.value_counts())"),
        md("## Colab self-check (reproducibility)\n"
           "In Colab, this re-runs pyannote community-1 and Whisper large-v3 on 2 short clips **from scratch** into "
           "separate folders and compares them with the shipped laptop outputs. Skipped on the laptop.\n\n"
           "**Observed on a Colab T4:** diarization is identical (DER 0.000 on both clips). Whisper transcripts agree "
           "word for word at the start and then diverge (WER between the two transcripts 0.32 and 0.86): Whisper decodes "
           "autoregressively and falls back to temperature sampling on uncertain stretches, so tiny numeric differences "
           "between GPUs change the rest of a segment. Against the reference the two runs score similarly where Whisper "
           "fails (Telugu: 93.7% vs 91.3% WER) and differ where one run skipped speech (Hindi: 44.3% laptop vs 27.2% Colab). "
           "On the same GPU, Whisper output is repeatable. Whisper's ranking (far behind IndicConformer and Saaras) is "
           "unaffected."),
        code("SMOKE = ['NLgHpYyf5bY_313_383', 'TU3M6wSQV_g_99_171']\n"
             "if IN_COLAB:\n"
             "    run('run_diarization.py', '--model', 'pyannote/speaker-diarization-community-1', '--name', 'colab-smoke-community-1', '--clips', *SMOKE)\n"
             "    run('run_whisper.py', '--model', 'large-v3', '--name', 'colab-smoke-whisper-large-v3', '--clips', *SMOKE)\n"
             "    import json, sys\n"
             "    sys.path.insert(0, 'src')\n"
             "    from score_diarization import load_rttm\n"
             "    from pyannote.metrics.diarization import DiarizationErrorRate\n"
             "    from jiwer import wer\n"
             "    for c in SMOKE:\n"
             "        lap = load_rttm(f'results/diar/pyannote-community-1/{c}.rttm')[c]\n"
             "        col = load_rttm(f'results/diar/colab-smoke-community-1/{c}.rttm')[c]\n"
             "        t = lambda d: ' '.join(s['text'] for s in json.load(open(f'results/asr/{d}/{c}.json'))['segments'])\n"
             "        print(c, '| DER laptop vs Colab: %.3f' % DiarizationErrorRate()(lap, col),\n"
             "              '| WER laptop vs Colab: %.3f' % wer(t('whisper-large-v3'), t('colab-smoke-whisper-large-v3')))\n"
             "else:\n"
             "    print('laptop run: self-check skipped (it compares Colab against these laptop outputs)')"),
        md("## Labels: parsing, time-offset check, language\n"
           "The labels are converted to RTTM / SegLST. A listening check showed that in many clips the labels "
           "are several seconds late relative to [start_sec, end_sec]; `estimate_offsets.py` measures the shift per "
           "clip with Silero VAD (independent of the evaluated systems). Every metric is reported against the labels "
           "**as given** and against **time-corrected** labels."),
        code("run('labels.py')\nrun('language.py')\n"
             "run('estimate_offsets.py', heavy=True, done_if='results/offsets.csv')\n"
             "run('labels.py', '--offsets', 'results/offsets.csv', '--name', 'corrected')\n"
             "off = pd.read_csv('results/offsets.csv')\n"
             "print('clips starting at 0 s: max |shift| =', off[off.start_sec == 0].best_shift.abs().max())\n"
             "print('clips starting later: shifted', (off[off.start_sec > 0].offset > 0).sum(), 'of', (off.start_sec > 0).sum(),\n"
             "      '| median', off[off.offset > 0].offset.median(), 's | max', off.offset.max(), 's')\n"
             "pd.read_csv('data/labels/clip_language.csv').language.value_counts()"),
        md("## Step 2: diarization baselines\npyannote community-1 and 3.1. The number of speakers is **not** given. "
           "DER at collar 0 (headline) and 0.25 s, overlap always scored."),
        code("run('run_diarization.py', '--model', 'pyannote/speaker-diarization-community-1', '--name', 'pyannote-community-1',\n"
             "    heavy=True, done_if='results/diar/pyannote-community-1/timing.csv')\n"
             "run('run_diarization.py', '--model', 'pyannote/speaker-diarization-3.1', '--name', 'pyannote-3.1',\n"
             "    heavy=True, done_if='results/diar/pyannote-3.1/timing.csv')\n"
             "for s in ['pyannote-community-1', 'pyannote-3.1']:\n"
             "    run('postprocess_diar.py', 'apply', '--system', s, '--gap', '0.75')\n"
             "# Sortformer (NVIDIA, end-to-end, max 4 speakers) runs in its own environment (.venvs/nemo); outputs are shipped\n"
             "run('postprocess_diar.py', 'apply', '--system', 'sortformer-4spk-v2', '--gap', '0.5')\n"
             "# DOVER-Lap fusion of the three bridged diarizers (fusion set chosen on dev)\n"
             "run('fuse_diarization.py', '--name', 'dover3')\n"
             "# DiariZen ran on Colab (notebooks/colab_extras.ipynb, 53-clip subset); 4-way fusion = proposed diarization\n"
             "run('postprocess_diar.py', 'apply', '--system', 'diarizen-large-s80-v2', '--gap', '0.75')\n"
             "run('fuse_diarization.py', '--name', 'dover4', 'pyannote-community-1+bridge0.75', 'diarizen-large-s80-v2+bridge0.75',\n"
             "    'pyannote-3.1+bridge0.75', 'sortformer-4spk-v2+bridge0.5')\n"
             "run('score_diarization.py', 'pyannote-community-1', 'pyannote-3.1', 'pyannote-community-1+bridge0.75', 'pyannote-3.1+bridge0.75',\n"
             "    'sortformer-4spk-v2', 'sortformer-4spk-v2+bridge0.5', 'dover3', 'diarizen-large-s80-v2',\n"
             "    'diarizen-large-s80-v2+bridge0.75', 'dover4')\n"
             "pd.read_csv('results/tables/diar_summary.csv').round(2)"),
        md("## Step 3: ASR baselines\n"
           "* Whisper large-v3 and large-v3-turbo on whole clips with word timestamps; words assigned to the "
           "speaker active at each word (strategy B).\n"
           "* MMS-1B (all clips) and Sarvam Saaras v4 (53-clip language-balanced subset, API credit limit) on each "
           "diarized speaker chunk (strategy A).\n"
           "Text cleanup is identical for all systems (`textnorm.py`). Baseline language = from the reference text "
           "(disclosed); the improved pipeline detects it from audio."),
        code("run('run_whisper.py', '--model', 'large-v3', heavy=True, done_if='results/asr/whisper-large-v3/timing.csv')\n"
             "run('run_whisper.py', '--model', 'large-v3-turbo', heavy=True, done_if='results/asr/whisper-large-v3-turbo/timing.csv')\n"
             "run('run_mms.py', heavy=True, done_if='results/asr/mms-1b-all__pyannote-community-1')\n"
             "run('run_saaras.py', heavy=True, done_if='results/asr/saaras-v4__pyannote-community-1')\n"
             "run('run_indicconformer.py', '--decoding', 'ctc', heavy=True, done_if='results/asr/indicconformer-ctc__pyannote-community-1')\n"
             "# tested, not adopted: IndicConformer on chunks of the fused diarization, and community-1 chunks relabelled with fused speakers\n"
             "run('run_indicconformer.py', '--decoding', 'ctc', '--diar', 'dover4', heavy=True, done_if='results/asr/indicconformer-ctc__dover4')\n"
             "run('relabel_chunks.py', '--asr', 'indicconformer-ctc__pyannote-community-1', '--to', 'dover4')\n"
             "SYSTEMS = ['whisper-large-v3__pyannote-community-1', 'whisper-large-v3__pyannote-3.1',\n"
             "           'whisper-large-v3-turbo__pyannote-community-1', 'mms-1b-all__pyannote-community-1',\n"
             "           'mms-1b-all+smooth__pyannote-community-1', 'saaras-v4__pyannote-community-1',\n"
             "           'saaras-v4+ovl__pyannote-community-1', 'saaras-v4+ovlf__pyannote-community-1',\n"
             "           'saaras-v4+smooth__pyannote-community-1', 'saaras-v4-words__pyannote-community-1',\n"
             "           'mms-1b-all-words__pyannote-community-1', 'omni-omniASR_CTC_1B_v2__pyannote-community-1',\n"
             "           'omni-omniASR_CTC_1B_v2+script__pyannote-community-1', 'mms-1b-all+script__pyannote-community-1',\n"
             "           'saaras-v4-words__dover3', 'whisper-large-v3__dover3', 'mms-1b-all-words__dover3',\n"
             "           'indicconformer-ctc__pyannote-community-1', 'saaras-v4-words__dover4',\n"
             "           'indicconformer-ctc__dover4', 'indicconformer-ctc+relabel__dover4']\n"
             "run('score_asr.py', *SYSTEMS)\n"
             "a = pd.read_csv('results/tables/asr_summary.csv')\n"
             "a[(a.labels == 'corrected') & (a.punct == 'removed')].round(1)"),
        md("## Step 4: improvements\n"
           "1. Diarization: same-speaker gap bridging (0.75 s, tuned on the 20 dev clips; `postprocess_diar.py tune`), then "
           "DOVER-Lap fusion of community-1, 3.1 and Sortformer (`fuse_diarization.py`; fusion set chosen on dev).\n"
           "2. Language from audio: Saaras LID with MMS-LID fallback (Whisper has no Odia).\n"
           "3. Overlap: transcribing the hidden speaker in overlap regions (`run_overlap_asr.py`), with and without a "
           "backchannel filter.\n"
           "4. Speaker smoothing of short A-B-A flips.\n"
           "5. Saaras on longer windows with word timestamps, words assigned by time (`run_saaras_words.py`).\n"
           "6. Open-source ASR routed by language: MMS-1B vs Omnilingual CTC-1B with Indic script repair vs "
           "AI4Bharat IndicConformer, routing chosen on dev (`choose_routing.py`); IndicConformer won every language.\n\n"
           "The final table has three rows: **baseline** (first benchmark: Saaras / MMS), **best off-the-shelf** "
           "(Saaras / IndicConformer, no changes of ours) and **improved** (our pipeline), so the gain from choosing "
           "a better model is separated from the gain of our own changes."),
        code("run('postprocess_diar.py', 'tune', '--system', 'pyannote-community-1')\n"
             "run('detect_language.py', heavy=True, done_if='results/lid/mms-lid-256.csv')\n"
             "run('detect_language_saaras.py', heavy=True, done_if='results/lid/saaras-v4.csv')\n"
             "run('run_overlap_asr.py', '--asr', 'saaras-v4', heavy=True, done_if='results/asr/saaras-v4+ovl__pyannote-community-1')\n"
             "clips = open('results/expC_clips.txt').read().split() + open('results/expC_test_clips.txt').read().split()\n"
             "run('run_saaras_words.py', '--clips', *clips, heavy=True, done_if='results/asr/saaras-v4-words')\n"
             "run('run_mms_words.py', heavy=True, done_if='results/asr/mms-1b-all-words')\n"
             "run('tune_pyannote.py', 'tune', heavy=True, done_if='results/tables/tune_pyannote_dev.txt')\n"
             "run('choose_routing.py')   # per-language open ASR (MMS vs Omnilingual+script), chosen on dev\n"
             "run('make_final_table.py')\n"
             "pd.read_csv('results/tables/final_summary.csv').round(2)"),
        md("### Consistency of the improvement (paired bootstrap over clips)\n"
           "Negative diff = improved is better. A CI that excludes 0 means the change is consistent across clips."),
        code("run('significance.py')\npd.read_csv('results/tables/significance.csv').round(2)"),
        md("### Failure analysis\nError by speaker count, overlap share and clip length; DER inside vs outside overlap; worst clips."),
        code("run('failure_analysis.py')\n"
             "for f in ['spk_bin', 'ov_bin', 'len_bin']:\n"
             "    display(pd.read_csv(f'results/tables/failure_by_{f}.csv'))\n"
             "pd.read_csv('results/tables/worst_clips.csv')"),
        md("### Figures used in the writeup"),
        code("run('make_figures.py')\n"
             "from IPython.display import Image, display\n"
             "for f in sorted(os.listdir('results/figures')):\n"
             "    if f.endswith('.png'):\n"
             "        display(Image(f'results/figures/{f}', width=700))"),
        md("### Omnilingual ASR (Meta, open)\nRuns in a separate environment (`.venvs/omni`, torch 2.8 + fairseq2), so it is not "
           "run from this notebook; its outputs in `results/asr/omni-*` are scored here like every other system."),
        md("### Results per video (baseline vs improved)"),
        code("run('make_wide_table.py')\npd.read_csv('results/tables/results_per_video.csv')"),
        md("### Per language"),
        code("d = pd.read_csv('results/tables/diar_by_language.csv')\n"
             "print(d[(d.labels == 'corrected')].pivot(index='language', columns='system', values='DER_overall_%').round(1))\n"
             "a = pd.read_csv('results/tables/asr_by_language.csv')\n"
             "a[(a.labels == 'corrected') & (a.punct == 'removed')].pivot(index='language', columns='system', values='cpWER_%').round(1)"),
    ]
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    nb = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=None, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT.parent)}}).execute()
    nbf.write(nb, OUT)
    print("wrote", OUT, "(executed)" if args.execute else "")


if __name__ == "__main__":
    main()
