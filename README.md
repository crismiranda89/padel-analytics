# Padel Analytics

Computer-vision analytics for padel games recorded with **one phone camera** (4K60, handheld or fence-mounted,
low in a corner behind the glass, and the camera moves).
R&D code: plain Python scripts, organised by module. It works on one example game; it is not a finished product.

## Modules (`padel_analytics/`)

| module | what it does | main scripts |
|---|---|---|
| `camera/` | camera motion per frame; registration of any frame to one reference view; court calibration (focal, pose, lens) from court lines and the side-wall floor edges; the court as a **3D box** (floor lines, net, glass walls, mesh) | `cam_motion.py`, `register.py`, `floor_edge.py`, `calib.py`, `court_box.py` |
| `video/` | **dead-time cutting**: finds rallies and removes the pauses between points; people detection; review renders | `pauses.py`, `features.py`, `render.py`, `make_clips.py` |
| `ball/` | ball detection and tracking, hits/bounces/walls, **3D gravity trajectory**, predict-then-zoom tracker, ball landing map | `ball_cands.py`, `ball_events.py`, `ballistic.py`, `zoom_track.py`, `scenery_zones.py`, `placement.py` |
| `players/` | 4 player slots, wrists/pose, rackets, player positions in court metres | `players.py`, `wrists.py`, `hit_pose.py`, `rackets.py`, `court_pos.py` |
| `serve/` | serve detector from the padel serve formation (**experimental**) | `serve.py` |
| `viz/` | review videos: ball follow, zoom-tracker view with prediction band and AI fps, animated ball map, short-form clips | `render_zoom.py`, `render_ball.py`, `anim_map.py`, `clips.py`, `make_short.py` |

Design notes and the tracking rules: [`docs/ball-tracking.md`](docs/ball-tracking.md).

## Run

```bash
pip install -r requirements.txt      # plus ffmpeg on the PATH
export PA_MODELS=/path/to/yolo/weights   # folder with yolo11m.pt and yolo11m-pose.pt
./pipeline.sh my_game.mp4            # optional: start_s end_s
./run.sh ball/zoom_track.py 0 30     # predict-then-zoom tracker on 0–30 s
./run.sh viz/render_zoom.py 0 30     # review clip of it
```

Everything is written to `work/` (data) and `review/` (videos). `./run.sh <module>/<script>.py` runs any
script with all modules importable.

## How it works (short)

1. **Camera motion.** Optical flow + RANSAC per frame, and SIFT registration of keyframes to a reference view,
   so every frame maps to one image of the court even though the phone moves.
2. **Court calibration + 3D box.** Net, T, near service and centre lines, plus the side-wall floor edges found
   automatically by floor colour (they run front to back, so they fix the far-side depth), give focal length,
   lens distortion and camera pose. The court is then a 3D box (floor, net, 3 m glass, 4 m mesh) drawn on the
   video as a check and used as the walls the ball bounces off. Axes in metres: x 0..10 across, net y = 0,
   back walls y = ±10, z up. Check on the example game: far players come out 1.74 m tall (median).
   Only footage where the camera stays in one place is used for 3D (a moved camera needs its own calibration).
3. **Ball.** Yellow-vs-surroundings colour test + motion against the camera-compensated previous frame. Tracks
   are linked into flights; breaks in the flight give hits (near a wrist), bounces and wall contacts.
4. **3D trajectory.** A flight is fitted in metres with gravity, `X(t) = X0 + V t + ½ g t²`, by least squares on
   the reprojection error, then predicted forward with floor and glass bounces. The uncertainty of the fit
   becomes the grey confidence band (wide at the serve, narrow mid-flight, wider again after a bounce).
5. **Predict, then zoom.** Where the ball should be next, the tracker zooms into the 4K frame and confirms it
   with a relative test. Rules: the ball can't teleport (max px per frame), after a contact it can't speed
   up, scenery no-go zones, one continuous path, "if unseen, it's probably in a hand".
6. **Dead time.** Rallies = chains of ball flights; pauses between points are cut.
7. **Players.** YOLO people + pose at 10 fps, assigned to 4 slots; feet mapped to court metres.

## Results on the example game (honest, in-sample)

- Dead time: 95 % of play kept, 64 % of dead time removed (tuned on the same video).
- Ball, first 30 s: ball found in about 40–45 % of frames (27 % with colour+motion only), with 8–10
  frame-to-frame jumps left (126 before the continuity rules). Far-side ball against the white wall is the
  hard part.
- Hits: 9/10 correct on hand-checked events, but low recall. Bounces about 10/12.
- Tracker speed on an Apple-silicon laptop: about 60 fps tracking, about 20 fps including 4K decoding.

## Known limits

- Serve detector (experimental): finds ~30 candidate serves from the serve formation, and the padel-logic
  checks (side alternates every point starting on the right, server keeps the whole game) flag many of them —
  near players are often out of frame with this camera angle. Next: confirm serves with the ball (bounce at the
  server's feet + underhand hit) and a few hand-labelled point starts.
- The camera must stay in one place for the 3D part; footage from a moving/handheld phone is skipped.
- False balls left: shirt logos, white lines, chairs behind the fence → a small learned ball classifier
  trained on several videos.
- One camera = height of the ball is inferred, not measured. Plan: 2 synced cameras → triangulated 3D ball.

The court marks in `camera/calib.py` and the reference frame are for the example game; re-read them for a new
venue. No videos or personal data are included in this repository.
