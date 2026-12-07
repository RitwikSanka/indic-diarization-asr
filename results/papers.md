# Papers and ideas (for deliverable 4)

Collected 2026-12-02. One line each on why it matters to us. Verify a figure in the paper before you cite it.

## Diarization
- **pyannote.audio** (Bredin et al., ICASSP 2020; later versions 3.1 and community-1 in 2025). This is our main diarization baseline. Its segmentation model handles overlap, then speaker embeddings are clustered.
- **Benchmarking Diarization Models** (Lanzendörfer et al., ETH Zurich, arXiv 2509.26177, 2025): https://arxiv.org/abs/2509.26177
  - Compares pyannote 3.1, pyannoteAI Precision-2, DiariZen and Sortformer v1/v2, using pyannote.metrics with a 0.25 s collar and overlap scored.
  - Best: PyannoteAI 11.2% DER. Best open-source: DiariZen 13.3%.
  - Main errors are **missed speech**, then speaker confusion when there are many speakers. Sortformer suffers above 4 speakers.
- **Anuvani-Diarization / IndicDiarBench** (Fernandes & Choudhary, CIIL, arXiv 2610.20327, Oct 2026): https://arxiv.org/abs/2610.20327
  - IndicDiarBench covers 107.7 h in 22 languages, including **28 h of in-the-wild YouTube conversations in 10 languages**, with human-corrected labels.
  - Scored with zero collar and overlap included. DER: Anuvani 16.8, pyannoteAI 17.2, DiariZen 18.0, **community-1 21.2**, Sortformer v2.1 22.1. Sarvam's joint service reportedly scores 16.0.
  - **Key for us:** references are segmented at the **utterance** level ("short pauses which are within an utterance are not considered segment boundaries"). Only 7.7% of same-speaker gaps in the references are under 0.5 s, versus 25-32% in diarizer outputs. **Bridging short gaps moves DER by 1.9-4.1 pp.** Our labels look the same: about 95% of each clip is marked as speech. → Module 4 idea: merge same-speaker segments across short gaps.
  - Overlap ranges from 6% to 25% depending on the language. The segmentation model handles at most 4 simultaneous speakers per 16 s window.
- **Bengali long-form transcription and diarization** (Jahan et al., BUET, arXiv 2603.03158, 2026): https://arxiv.org/abs/2603.03158
  - Used community-1. Fine-tuning ONLY its segmentation model on in-domain Bengali roughly halved DER (0.40 → 0.20).
  - Post-processing helped: removing A-B-A flips, dropping tiny segments, and merging same-speaker segments across short silences.
  - Demucs denoising helped diarization. An LLM post-edit made ASR worse.
  - Their two-pass "fix the speaker count" trick uses the model's OWN first-pass estimate, not the ground truth.
- **DISPLACE challenges** (2023: arXiv 2303.00830 / 2311.12564; 2024: arXiv 2406.09494): https://arxiv.org/abs/2406.09494
  - Speaker and language diarization of code-mixed Indian conversations. The challenge authors say current systems are "ill-equipped" for this setting.
- To consider: **DiariZen** (WavLM-based, built on pyannote) and **NVIDIA Sortformer** (end-to-end, at most 4 speakers) as genuinely different second diarizers.

## ASR (Indian languages)
- **Whisper** (Radford et al., 2022). Its multilingual model has **no Odia**: on our 9 Odia clips it detected Bengali, Nepali, English or Marathi instead. It writes English words in Latin script and numbers as digits.
- **Vistaar / IndicWhisper** (Bhogale et al., Interspeech 2023, arXiv 2305.15386): https://arxiv.org/abs/2305.15386
  - 59 Indian-language ASR benchmarks. Fine-tuned IndicWhisper is best on 39 of 59.
  - Model rankings vary a lot from benchmark to benchmark. That's a caution for drawing conclusions from 99 clips.
- **IndicVoices** (Javed et al., arXiv 2403.01926, 2024): the large natural-speech dataset behind AI4Bharat's **IndicConformer** (22 languages, including Odia). Access to its HF repo has been requested.
- **MMS** (Pratap et al., Meta, 2023, "Scaling Speech Technology to 1,000+ Languages"). An open CTC model with per-language adapters. It covers Odia, and it's our ungated open-source second ASR.
- **Sarvam Saaras v4** (commercial API, 22 Indian languages, docs.sarvam.ai). We used `verbatim` mode because it keeps spoken numbers as words, which matches the reference style.

## Metrics
- **cpWER**: from the CHiME-6 challenge (Watanabe et al., 2020). We compute it with **MeetEval** (von Neumann et al., 2023).
- **WDER**: Shafey et al., "Joint Speech Recognition and Speaker Diarization via Sequence Transduction", Interspeech 2019.
- **DER/JER**: pyannote.metrics (Bredin, Interspeech 2017). JER comes from DIHARD II (Ryant et al., 2019).

## Combining ASR + diarization, and improvement ideas
- **DiarizationLM** (Wang et al., Google, Interspeech 2024, arXiv 2401.03506): https://arxiv.org/abs/2401.03506
  - An LLM post-processes the ASR+diarization transcript to fix speaker attribution. WDER fell 25.9% on Fisher and 31% on Callhome.
  - A follow-up (arXiv 2406.04927) found these correctors generalise poorly to a different ASR.
- **Unified Speech LLM for diarization + ASR in multilingual conversations** (arXiv 2507.02927, 2025). Reports cpWER on the MLC-SLM task.

## Added 2026-12-02 afternoon

### More ASR for Indian languages
- **Omnilingual ASR** (Meta, Nov 2025, arXiv 2511.09690, Apache-2.0): https://arxiv.org/abs/2511.09690
  - Open models from 300M to 7B parameters covering 1,600+ languages. CER < 10 for 78% of languages; per-language CER is in the GitHub repo.
  - Tried as an open alternative to MMS (same family, newer and larger).
- **IndicVoices / IndicASR** (Javed et al., ACL Findings 2024, arXiv 2403.01926): https://arxiv.org/abs/2403.01926
  - 7,348 h of natural speech from 16,237 speakers in 22 languages. The basis of AI4Bharat's IndicConformer, which is gated for us.
- **Sarvam ASR blog posts** (vendor-reported): https://www.sarvam.ai/blogs/asr and https://www.sarvam.ai/blogs/introducing-saaras-v4
  - Saaras v3 reaches ~19% WER on the IndicVoices benchmark. Saaras v4 claims SOTA across all 22 languages.
  - Our own numbers (cpWER 28%, WER 23% on our subset) are consistent with this for conversational YouTube audio.
- **SraVaani 1.0** (arXiv 2608.08235) and **Vimarsha** (arXiv 2609.24199): independent comparisons of Saaras, IndicConformer and others. Vimarsha targets "faithful ASR evaluation" with spelling variation and in-the-wild audio.

### Evaluation of code-mixed / multi-script Indian ASR (why our WER is pessimistic)
- **T-WER** (Code-switched ASR for Indic, arXiv 2203.16578): https://arxiv.org/abs/2203.16578
  - English words can appear in Latin or native script, so an English reference word counts as correct in either form.
  - Our references write English in native script with a Latin gloss: `कॉफी(coffee)`.
- **toWER** (Emond et al., Google, 2018): transliteration-optimised WER that maps both sides to one script.
- **SN-WER: Script-Normalized WER** (MeLLM 2026): normalises hypotheses into a canonical script before scoring.
- **Orthographically-informed evaluation** (arXiv 2603.00941, 2026): https://arxiv.org/abs/2603.00941
  - Many code-mixed Indian words have 5+ accepted spellings, so plain WER over-penalises valid variants.
  - This is why we also report **CER**, and why our WER numbers are an upper bound on real errors.
- **Hamed et al.** (arXiv 2211.16319): for code-switched ASR, transliteration plus normalisation gave the scores that best matched human judgement.

### Overlap and multi-talker ASR (why our overlap experiment failed)
- **DiCoW: Diarization-Conditioned Whisper** (Polok et al., BUT/JHU, arXiv 2501.00114): https://arxiv.org/abs/2501.00114
  - Whisper's encoder is conditioned on frame-level silence/target/non-target/overlap labels from a diarizer, so it transcribes ONE target speaker even in overlap.
  - This is the principled fix for what our "hidden speaker" experiment tried naively. It's Whisper-based though, and Whisper is weak on these languages.
  - Follow-up: arXiv 2510.03723 (DiCoW encoder + serialized-output decoder).
- **BUT system for MLC-SLM** (arXiv 2506.13414): DiCoW + DiariZen on a multilingual conversational challenge.
- Serialized Output Training (SOT) and speech separation (e.g. SepFormer) are the other two families. Our negative result fits the literature: single-stream ASR on mixed audio transcribes the dominant speaker.

### Added 2026-12-02 night
- **Sortformer** (Park et al., NVIDIA, arXiv 2409.06656, 2024) and **Streaming Sortformer** (NVIDIA, 2025; model card nvidia/diar_streaming_sortformer_4spk-v2). An end-to-end diarizer that outputs speakers sorted by arrival time, with at most 4 speakers.
  - Used as our non-pyannote diarizer. It ties pyannote up to 4 speakers and collapses beyond, matching what "Benchmarking Diarization Models" (2509.26177) and IndicDiarBench report about its speaker-count limit.
  - Verify the arXiv id of the streaming paper before citing.
- **DOVER-Lap** (Raj, Garcia-Perera, Huang, Watanabe, Povey, Stolcke, Khudanpur, IEEE SLT 2021, arXiv 2011.01997): https://arxiv.org/abs/2011.01997
  - Overlap-aware fusion of diarization outputs: speaker labels are mapped across systems, then they vote per region.
  - Used to fuse pyannote community-1, 3.1 and Sortformer: test DER 16.6 → 15.5, and it also lowers WDER when used to assign words.
