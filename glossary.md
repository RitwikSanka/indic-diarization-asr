# Glossary for the Sarvam assignment (mail + notebook)

## Setup and files
- **Colab notebook**: a free online Jupyter notebook from Google. It has code cells and text cells and runs on Google's machines, sometimes with a free GPU.
- **Reproducible**: anyone who clicks "Run all" gets the same results without needing your help.
- **Dataset / CSV**: the spreadsheet file `youtube_segments.csv`. Each row is one clip.
- **video_id**: the code after `watch?v=` in a YouTube link.
- **Segment / window / clip**: the part of the video they want, from `start_sec` to `end_sec`.
- **start_sec, end_sec**: where the clip starts and ends in the full video, in seconds.
- **Relative timestamps**: label times counted from the start of the clip (0 = `start_sec`), not from the start of the video.
- **"Accessible to anyone with the link"**: the Drive share setting "Anyone with the link → Viewer".
- **EOD**: end of day.

## Audio
- **Audio extraction**: taking just the sound out of a video.
- **yt-dlp**: a command-line tool that downloads YouTube video or audio.
- **ffmpeg**: a command-line tool that cuts and converts audio and video.
- **Trim**: cut the audio down to the window.
- **WAV**: a simple, uncompressed audio file format.
- **16 kHz**: 16,000 audio samples per second, the standard rate for speech models.
- **Mono**: a single audio channel, as opposed to stereo (left and right).
- **Audio track / video track**: the sound part and the picture part of a video.
- **Visual cues**: information from the picture, for example whose lips are moving, used to help decide who is talking.

## Labels (the "answers")
- **Ground truth**: the correct answers, supposedly made by humans. Use them only for scoring.
- **Speaker turn**: one continuous stretch of one person talking. `Speaker A [1.29-2.81]` means A spoke from 1.29 s to 2.81 s.
- **Speaker A / B / C**: anonymous names. Only consistency within a single clip matters.
- **Reference transcript**: the correct text of what was said.
- **Segment boundaries**: the start and end times of each turn.
- **Join by index or time**: the nth speaker turn matches the nth transcript line.
- **Hand-label**: make the labels yourself by listening.
- **Limitation**: a weakness you openly admit in the writeup.
- **"Ground truth is never an input"**: your system may not peek at the answers. For example, you can't give it the true number of speakers.

## The tasks
- **Benchmarking**: running several systems on the same data and comparing their scores.
- **Baseline**: the off-the-shelf result, unchanged, that you then try to beat.
- **Open-source model**: a model with public code and weights that you can run yourself for free.
- **Diarization**: working out "who spoke when". It splits audio into turns and gives each one an anonymous speaker label. It knows nothing about names or words.
- **ASR / STT**: automatic speech recognition, also called speech-to-text. Both mean turning audio into words.
- **Speaker-attributed transcript**: a transcript where every line says which speaker said it.
- **Pipeline**: a chain of steps, for example audio → diarization → ASR → transcript with speakers.
- **Overlapping speech**: two or more people talking at the same time.
- **"Overlap must be scored"**: many papers skip overlap regions when computing DER because they're hard. You are not allowed to.
- **Sarvam Saaras**: Sarvam's paid speech-to-text service for Indian languages, used through their API.
- **Whisper**: OpenAI's free, open-source, multilingual speech-to-text model.
- **API**: you send audio to a company's server over the internet and get text back. It needs a key and is usually paid.

## Metrics (lower is better, except accuracy)
- **DER (Diarization Error Rate)**: the fraction of speech time labelled wrongly, made up of three parts:
  - *missed speech*: speech marked as silence
  - *false alarm*: silence marked as speech
  - *speaker confusion*: the right time, but the wrong speaker

  DER = (miss + false alarm + confusion) / total speech time. It can go above 100%.
- **JER (Jaccard Error Rate)**: for each real speaker, how badly the system's time for that speaker matches the real time. It averages over speakers, so a speaker who talked for 10 seconds counts as much as one who talked for 10 minutes.
- **Speaker-count accuracy**: the % of clips where the predicted number of speakers equals the true number.
- **WER (Word Error Rate)**: (wrong words + missing words + extra words) / number of reference words.
- **cpWER (concatenated minimum-permutation WER)**: join each speaker's words into one string per speaker. Then try every way of matching predicted speakers to real speakers, keep the best match, and compute WER. It punishes both wrong words and wrong speakers.
- **WDER (Word Diarization Error Rate)**: of the words matched to the reference, the fraction given to the wrong speaker. It measures only who got each word, not whether the word was right.
- **Collar**: a small tolerance window, often 0.25 s, around each boundary that isn't scored, because nobody can mark boundaries exactly.

## Deliverables and grading
- **Results table, per model per video**: one row for each (model, clip) pair with its scores, plus averages.
- **Writeup**: a 1–2 page report.
- **Design choices**: the decisions you made and why.
- **Failure cases**: specific clips where things went wrong, and why.
- **Multilingual**: covering many languages.
- **Indic**: Indian languages. This data has 10: Marathi 15 clips, Gujarati 12, Telugu 12, Tamil 10, Hindi 10, Kannada 9, Odia 9, Bengali 8, Punjabi 7, Malayalam 7.
- **Code-mixing**: switching languages mid-sentence, for example Marathi with English words. It's very common in this data.
- **Magnitude and consistency of improvement**: how much better, and whether it improves most clips or only a few.
- **Engineering judgement**: sensible choices under real limits like time and GPU.
- **Breadth of techniques (bonus)**: trying several different ideas.
