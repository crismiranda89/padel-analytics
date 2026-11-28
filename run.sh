#!/bin/bash
# Run any module script with all module folders importable, from the repo root.
#   ./run.sh ball/zoom_track.py 0 30
# Data goes to ./work, the 4K source must be ./game.mp4. YOLO weights: set PA_MODELS (folder), default ".".
cd "$(dirname "$0")"
P=padel_analytics; export PYTHONPATH="$P/camera:$P/ball:$P/players:$P/video:$P/serve:$P/viz:$PYTHONPATH"
S="$1"; shift; exec "${PY:-python3}" "$P/$S" "$@"
