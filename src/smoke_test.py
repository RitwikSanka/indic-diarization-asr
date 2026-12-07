"""Smoke test: run pyannote community-1 diarization on one clip and print speaker turns."""
import os, sys, time
import torch
from dotenv import load_dotenv
from pyannote.audio import Pipeline

load_dotenv()
wav = sys.argv[1]
t0 = time.time()
pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=os.environ["HF_TOKEN"])
pipe.to(torch.device("cuda"))
print(f"loaded in {time.time()-t0:.1f}s")
t0 = time.time()
out = pipe(wav)
print(f"diarized in {time.time()-t0:.1f}s, peak GPU mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
ann = out.speaker_diarization
print("speakers:", ann.labels())
for seg, _, spk in ann.itertracks(yield_label=True):
    print(f"{spk} [{seg.start:.2f}-{seg.end:.2f}]")
