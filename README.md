# Sarvam ASR assignment: diarization + ASR on 99 Indic YouTube clips

**Start here:** `notebooks/sarvam_diarization_asr.ipynb` runs the whole pipeline end to end. Every module is embedded in it, and its outputs are saved. With `RUN_FULL = False` (the default) it reuses the raw model outputs in `results/` and recomputes every metric and table. With `RUN_FULL = True` it recomputes everything from audio.

**Report:** [`report/Report.pdf`](report/Report.pdf) (2 pages: method, results, failure cases).

**Data not included:** the audio and the reference labels (`data/`) come from the assignment dataset and are not redistributed here. Everything in `results/` (raw model outputs, scores, figures) is included.

## Folder map
| Path | What it is |
|---|---|
| `notebooks/` | The submission notebook (generated from `src/` by `src/build_notebook.py`) |
| `src/` | All code. Each file's docstring says what it does and why |
| `data/raw/` | The provided CSV and notebook |
| `data/audio/` | 99 clips, 16 kHz mono WAV, cut exactly to [start_sec, end_sec] (`GUVrL5ltiP4` is no longer on YouTube) |
| `data/labels/asgiven/`, `data/labels/corrected/` | Reference labels as RTTM + SegLST + CSV, as given and time-corrected (see below), with `dropped.csv` |
| `data/labels/clip_language.csv`, `split.csv`, `saaras_subset.csv` | Language per clip, dev/test split (20/79), the 53-clip Saaras subset |
| `results/diar/<system>/` | Raw diarization outputs (RTTM) per system |
| `results/asr/<system>/` | Raw ASR outputs (JSON) per system |
| `results/offsets.csv` | Measured label time shift per clip |
| `results/lid/` | Language detected from audio (MMS-LID, Saaras LID) |
| `results/tables/` | All scores. **`results_per_video.csv`** = one row per video, every model and metric; **`final_summary.csv`** = baseline vs improved; `significance.csv` = paired bootstrap; `*_by_language.csv`; `failure_by_*.csv` |
| `results/figures/` | The figures used in the writeup |
| `results/papers.md` | Papers and ideas the design draws from |
| `results/AUDIT.md` | Checks performed, bugs fixed, and caveats |

## Systems
- **Diarization:** pyannote community-1, pyannote 3.1, NVIDIA Streaming Sortformer 4spk-v2, DiariZen (WavLM-Large; run on Colab on the 53-clip subset, `notebooks/colab_extras.ipynb`), and the proposed DOVER-Lap fusion of all four (of the three where DiariZen was not run). The number of speakers is never given.
- **ASR:** Whisper large-v3 / large-v3-turbo, Meta MMS-1B, Meta Omnilingual CTC-1B, AI4Bharat IndicConformer-600M, Sarvam Saaras v4 (API; 53-clip subset because of the credit limit).
- **Metrics:** DER (collar 0 and 0.25 s, overlap always scored), JER, speaker-count accuracy, cpWER (MeetEval), WDER, plus WER and CER.

## Important: label timing
In 68 of the 73 clips with `start_sec > 0`, the reference timestamps are 1-6 s later than the audio cut at [start_sec, end_sec]. All 26 clips with `start_sec = 0` are unaffected. This was confirmed by listening and measured per clip (`results/offsets.csv`). Every DER is reported against both the labels **as given** and **time-corrected** labels; the words and speakers are never changed.

## Environments
- Main: Python 3.11 with `uv` (`pyproject.toml` / `uv.lock`).
- DiariZen ran on Colab in its own environment (`notebooks/colab_extras.ipynb`); its outputs are shipped in `results/diar/`.
- Omnilingual ASR and Sortformer need different torch versions, so they ran in separate environments (install lines in the docstrings of `src/run_omni.py` and `src/run_sortformer.py`). Their outputs are shipped in `results/`.
- The full runs were done on a laptop RTX 3050 (4 GB). Per-clip timings are in `results/*/*/timing.csv`.
