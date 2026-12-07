"""Check whether ground-truth label times are shifted relative to the audio, for one clip.

Runs Whisper (word timestamps) and pyannote on the clip, then scores DER while
shifting the ground-truth labels earlier by various amounts.
"""
import os, re, csv, sys, torch
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

load_dotenv(".env")
vid, wav, lang = sys.argv[1], sys.argv[2], sys.argv[3]
row = next(r for r in csv.DictReader(open("data/raw/youtube_segments.csv")) if r["video_id"] == vid)
dur = float(row["end_sec"]) - float(row["start_sec"])

m = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
segs, _ = m.transcribe(wav, language=lang, word_timestamps=True)
words = [w for s in segs for w in s.words]
print("whisper first words:", [(round(w.start, 2), w.word) for w in words[:4]])
print("whisper last words :", [(round(w.start, 2), w.word) for w in words[-4:]])
del m; torch.cuda.empty_cache()

pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ["HF_TOKEN"]).to(torch.device("cuda"))
hyp = pipe(wav).speaker_diarization

turns = [(s, float(a), float(b)) for s, a, b in re.findall(r"Speaker (\w+) \[([\d.]+)-([\d.]+)\]", row["diarization_segments"])]
print("shift(s)  DER(collar 0)")
for shift in [0, -1, -2, -3, -3.5, -4, -4.5, -5, -6]:
    ref = Annotation()
    for i, (s, a, b) in enumerate(turns):
        a, b = max(0, a + shift), min(dur, b + shift)
        if b > a:
            ref[Segment(a, b), i] = s
    d = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=Segment(0, dur))
    print(f"{shift:6.1f}    {d*100:5.1f}%")
