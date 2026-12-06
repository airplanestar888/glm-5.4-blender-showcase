#!/usr/bin/env bash
# Rebuild the GLM-5.4 launch film from source.
#
#   bash build.sh              -> output/GLM-5.4_film_1080p.mp4  (1920x1080, 30 fps, H.264 + AAC)
#   WIDTH=3840 bash build.sh   -> output/GLM-5.4_film_4K.mp4     (same code, rendered at 4K; ~4x slower)
#
# Needs: python 3 with numpy, opencv-python-headless and edge-tts; ffmpeg on PATH.
# Step 1 needs network access only for voice clips that are not already cached in build/voice/.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
WIDTH="${WIDTH:-1920}"
WORKERS="${WORKERS:-2}"
if [ "$WIDTH" = "1920" ]; then OUT="output/GLM-5.4_film_1080p.mp4"; else OUT="output/GLM-5.4_film_4K.mp4"; fi

echo "1/4  voice + timeline  (build/timeline.json, build/voice/)"
"$PY" build/audio/tts.py

echo "2/4  score, sound design and mix  (build/audio/mix.wav)"
"$PY" -W error::RuntimeWarning build/audio/score.py

echo "3/4  master: +1.5 dB, ceiling -1.5 dBFS  (build/audio/mix_norm.wav)"
ffmpeg -y -loglevel error -i build/audio/mix.wav \
  -af "volume=1.5dB,alimiter=limit=0.8414:level=false:attack=5:release=80" \
  -c:a pcm_s16le build/audio/mix_norm.wav

echo "4/4  render  ($OUT, $WORKERS workers)"
"$PY" -u tools/render.py --w "$WIDTH" --workers "$WORKERS" --out "$OUT"

echo "QA"
"$PY" tools/qa.py "$OUT"
"$PY" tools/avsync.py "$OUT"
