# Audit of the experiments (2026-12-02)

Is everything correct, consistent and complete? This file records what was **checked**, what was **wrong and fixed**, and the **caveats** that aren't bugs but must be stated in the writeup.

## 1. Checks that passed

| What | How it was checked | Result |
|---|---|---|
| Audio cut accuracy | Window-only download vs full download + ffmpeg cut, 9 clips | Same audio within 0.001 s (corr ≥ 0.996). All 99 WAV lengths exact |
| Label parsing | Speaker column vs transcript column, every segment | 9,942 segments, 0 time mismatches. 2 broken segments dropped |
| DER / JER code | Reference vs itself; vs empty; renamed speakers; everything as one speaker; overlap on vs off | 0 / 100% miss / 0 / >0 / overlap changes the score (it really is counted) |
| cpWER / WER / WDER code | Reference vs itself; speakers swapped; all words to one speaker; segment order reversed | 0 / 0 / WER 0 with WDER = minority speaker's share / 0 |
| Offset estimation | Clips starting at 0 s; listening test; physical limit | 26/26 clips at ~0 s; 4/4 listened clips agree; no shift > start_sec |
| Text cleanup | Edge cases: nasal marks, `(x)-suffix`, `(x)word` without a space, danda | All as intended (after fix 4 below) |
| Clustering-tuning cache | Only clustering parameters vary, so cached segmentation/embeddings stay valid; default setting reproduces the bridged dev DER (11.33%) | Consistent |
| Improved pipeline consistency | Saaras-words speaker attribution with bridged vs unbridged diarization | Identical (bridging changes only the "who spoke when" output, see caveat 7) |
| Bridging is a no-op at gap 0 | bridge(reference, 0) vs reference | DER 0 |

## 2. Bugs found and fixed (numbers in all tables are after the fixes)
1. **Wrong test window (day 1):** the first test clip was downloaded at 0-60 s instead of 223-283 s. Fixed; all clips come from `src/download_audio.py`.
2. **Reference text outside the clip:** after the time shift, a line that is mostly outside the clip kept ALL its text, charging every model for words not in the audio. Now lines with < 50% inside the clip are dropped (`src/labels.py`; listed in `data/labels/*/dropped.csv`). Found by reading the side-by-side transcripts.
3. **Score tables overwritten:** scoring a few systems replaced the whole table. Now each run replaces only the systems it scores (`score_asr.py`, `score_diarization.py`). Everything was re-scored afterwards.
4. **Glued words in text cleanup:** 293 places in the labels have no space after a bracket (`ಫಸ್ಟ್ (first)ಸಾಂಗ್(song)`), and the cleanup joined the two words. Fixed (`textnorm.py`); effect < 0.1 WER point, no conclusion changed.
5. **Output path bug** in `postprocess_diar.py apply`: caught immediately (empty outputs scored 100%), fixed, re-run.
6. **Missing word times** in some Saaras responses: filled from the previous word (`run_saaras_words.py`).

## 3. Caveats to state in the writeup (design limits, not bugs)
1. **Language:** baseline ASR uses the language derived from the reference text. The improved pipeline detects it from audio (99/99 correct), but the fallback rule (Saaras LID → MMS-LID when Saaras says English/nothing) was designed **after** seeing the errors on all 99 clips.
2. **Offset policy:** the weak-fit threshold and fallback were set after looking at all clips (this is evaluation-side only, never a pipeline input). Two clips are uncertain: `6-726qTlYeg` (fallback 5.25 s, unverified) and `Iare1Emeueg` (0.69 s estimated; the listener judged it "correct").
3. **Saaras subset is easier:** 53 short clips, averaging **2.8 speakers vs 4.2** for the others. Compare Saaras only with other systems **on the same subset**, never with all-clip numbers.
4. **Experiment C (Saaras windows)** ran on 28 clips only (credit). WER/CER gains are significant; the cpWER gain is not (CI crosses 0); WDER gets significantly worse.
5. **Overlap and smoothing experiments** were evaluated on the whole Saaras subset (dev + test). That's acceptable because nothing was tuned and both results are negative.
6. **Diarizers:** pyannote 3.1 and community-1 share one segmentation model, so they are not independent. NVIDIA Sortformer (end-to-end, max 4 speakers) was added as a genuinely different system. DiariZen was blocked (install permission).
7. **Improved pipeline:** gap bridging changes the "who spoke when" output (DER/JER). Word-to-speaker assignment uses community-1's one-speaker-at-a-time output, which bridging doesn't change, so bridging doesn't affect cpWER/WDER.
8. **Whisper + pyannote 3.1** uses a simple "first segment wins" rule to remove overlap, while community-1 provides its own one-speaker-at-a-time output. This slightly favours community-1 in that comparison.
9. **Aggregation:** DER is time-weighted over clips ("overall"); JER is the mean over clips; cpWER/WER/WDER are word-weighted. Per-clip means are also in the tables.
10. **WER/WDER with overlap:** reference words of overlapping speakers are ordered by segment start time, an approximation (cpWER doesn't depend on order).
11. **Failure analysis:** "single-speaker DER" excludes non-speech regions. cpWER by clip length is confounded with which ASR covered the clip (Saaras on short clips, MMS on long ones).
12. **Speaker count:** the reference count includes 1 speaker with only tag segments (`0p6cktLGIfY` D) and 7 speakers with < 2 s of speech in total, so exact-count accuracy is slightly harsh.
13. **Reproducibility:** Whisper uses temperature fallback (not bit-reproducible); model weights are not pinned to revision hashes; the Omnilingual runs need a separate environment.
14. **"Hand-label a subset":** we verified label TIMING by ear on 4 clips (2 Hindi, 2 Telugu). No clip was fully re-labelled.

15. **Omnilingual:** only the CTC-1B model fits the 4 GB GPU; its LLM variants (language-conditioned, likely better) need a bigger GPU such as Colab's T4. The script repair is a crude code-point mapping; it can't fix Arabic-script or Latin output.
16. **Routing** uses 2 dev clips per language to choose, which is noisy. It happened to match the test-oracle routing here.

17. **Fusion:** the DOVER-Lap fusion set (all three diarizers) was chosen on the dev clips; its Gaussian-filter setting was left at the default (not tuned). It improves DER and WDER but lowers exact speaker-count accuracy (84.8 → 78.5% on test). Strategy-A ASR chunks (Saaras chunks, MMS, Omnilingual) still come from community-1's one-speaker-at-a-time output; only the word-timestamp systems use the fused diarization for attribution.

18. **IndicConformer** was benchmarked last (access granted on 2026-12-03). Its RNNT decoding failed with the installed onnxruntime, so CTC decoding was used; RNNT may be somewhat better. Because it's an off-the-shelf model, the final table shows a separate "best off-the-shelf" row. Most of the ASR improvement over the first baseline comes from choosing it, not from our own changes.

## 4. Completeness against the assignment
| Requirement | Status |
|---|---|
| Step 1: 16 kHz mono WAV, [start_sec, end_sec] only | ✅ 99/100 (1 video gone) |
| Step 2: open-source diarization, DER/JER/speaker count, overlap scored | ✅ pyannote 3.1, community-1, NVIDIA Sortformer 4spk-v2 |
| Step 3: ≥ 2 STT systems, cpWER + WDER, overlap strategy | ✅ Whisper large-v3/turbo, MMS-1B, Omnilingual CTC-1B, IndicConformer-600M, Saaras v4; 2 combination strategies; overlap experiment |
| Step 4: improved pipeline, same metrics | ✅ pause merging + DOVER-Lap fusion + audio LID + language-routed open ASR + Saaras windows; consistency tested |
| Ground truth never an input | ✅ except the disclosed baseline language choice; label corrections are evaluation-side only |
| Results table per model per video | ✅ `diar_per_clip.csv`, `asr_per_clip.csv`, `final_per_video.csv` |
| Reproducible Colab notebook | ⚠️ built and run on the laptop; Colab test run still to do |
| Writeup + papers | ⏳ writeup (user); papers in `results/papers.md` |
