#!/bin/bash
# Full pipeline on one game video.   usage: ./pipeline.sh <game.mp4 4K> [start_s] [end_s]
set -e; cd "$(dirname "$0")"; IN="$1"; SS="${2:-0}"; TO="${3:-}"; mkdir -p work review
[ "$IN" != "game.mp4" ] && ffmpeg -v error -y -ss "$SS" ${TO:+-to $TO} -i "$IN" -c copy game.mp4
# 1080p working copy + mono audio
ffmpeg -v error -y -i game.mp4 -map 0:v:0 -map 0:a:0 -vf scale=1920:1080 -c:v libx264 -crf 18 -c:a aac work/trim_1080.mp4 \
       -map 0:a:0 -ac 1 -ar 16000 work/trim_audio.wav
R=./run.sh
$R camera/cam_motion.py work/trim_1080.mp4 work/cam.jsonl         # camera moves: per-frame motion
$R video/features.py work/trim_1080.mp4 work                       # people (YOLO + ByteTrack, 10 fps)
$R ball/ball_cands.py work/trim_1080.mp4 work && cp work/ball_v2.jsonl work/ball_cands.jsonl
$R video/pauses.py work                                            # rallies: cut the dead time
$R ball/ball_events.py work && $R players/hit_pose.py work         # hits / bounces / walls
$R players/players.py work && $R players/rackets.py work           # 4 player slots, rackets
$R video/render.py work review/annotated_full_1080.mp4
# court calibration + 3D ball (edit the court marks in camera/calib.py for a new venue first)
$R camera/floor_edge.py
$R camera/calib.py
$R players/court_pos.py
