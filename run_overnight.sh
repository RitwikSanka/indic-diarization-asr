#!/usr/bin/env bash
# Overnight batch (2026-12-02): diarization baselines + whole-clip Whisper, one after another
# on the laptop GPU. Every step skips clips already done, so re-running this resumes.
# Logs: results/overnight/*.log
set -u
cd "$(dirname "$0")"
mkdir -p results/overnight
NV="$PWD/.venv/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib:${LD_LIBRARY_PATH:-}"
WHISPER_MODEL="${1:-large-v3}"

echo "$(date) start" >> results/overnight/status.log
uv run python src/run_diarization.py --model pyannote/speaker-diarization-community-1 --name pyannote-community-1 \
  > results/overnight/diar_community1.log 2>&1
echo "$(date) community-1 done (exit $?)" >> results/overnight/status.log
uv run python src/run_diarization.py --model pyannote/speaker-diarization-3.1 --name pyannote-3.1 \
  > results/overnight/diar_31.log 2>&1
echo "$(date) pyannote-3.1 done (exit $?)" >> results/overnight/status.log
uv run python src/run_whisper.py --model "$WHISPER_MODEL" \
  > results/overnight/whisper_${WHISPER_MODEL}.log 2>&1
echo "$(date) whisper ${WHISPER_MODEL} done (exit $?)" >> results/overnight/status.log
# extra, if time allows: the faster turbo model, to compare speed vs quality
uv run python src/run_whisper.py --model large-v3-turbo > results/overnight/whisper_large-v3-turbo.log 2>&1
echo "$(date) whisper large-v3-turbo done (exit $?)" >> results/overnight/status.log
