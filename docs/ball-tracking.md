# Padel ball tracking: what works, rules, and the plan

Example game: `game.mp4`
(phone 4K60, handheld behind the near glass, **the camera moves**). 2 vs 2.

## Pipeline (current best = v4, first 30 s: ball in 43% of frames, 10 jumps; was 52% with 126 jumps)
1. `ball/ball_cands.py + ball/ball_events.py` → original tracker (Lab b ≥ 158 + motion), `work/ball_state.json` ("K").
2. `camera/calib.py` → camera from court marks, `work/court_cam.json` (ref frame 7800; right-handed court axes:
   x 0..10 across, net y = 0, near back wall y = −10, z up). Check: net-top overlay lines up with the real net tape.
3. `ball/ballistic.py` → every frame mapped to the reference image (SIFT keyframes every 15 frames + per-frame camera
   chain), 3D gravity fit X0 + V t + ½ g t² in metres, predicts floor/glass bounces, spread from fit covariance.
4. `ball/zoom_track.py 0 30` → predict-then-zoom in 4K, forward and backward passes, then a continuity merge.
   Out: `work/zoomtrack_0_30.json` ({frame: [x1080, y1080, kind]}), `_fits.json`, `_passes.json`, `_timing.json`.
5. `viz/render_zoom.py 0 30` → review clip with orange 3D prediction, grey confidence band, bounce mark, 4K inset,
   AI fps.

## Tracking rules (keep them)
- **The ball can't teleport.** Between two frames it moves at most ~45 px (1080p) per frame of gap. A find that
  jumps further is not the ball unless it is a K find or several following frames confirm it.
- **Follow ONE path.** Merge forward and backward passes by continuity, never by picking per frame (that caused
  flip-flops between two spots).
- **Scenery no-go zones** (`work/scenery_zones.json`, reference-image cells): places where false finds keep coming
  back (the yellow-green sign on the left fence, roof lights). A find there counts only if the ball was right
  next to it a moment ago (≤ 3 frames) or it sits on a confident gravity prediction. **Never put zones on the court
  floor or the net**: real balls sit and fly there (a first attempt masked the net and lost ~11/24 real finds).
- **Gravity, in 3D.** 2D curves on screen point the wrong way under perspective and a moving camera.
- **Predict always, then correct (like self-driving trackers).** Keep two hypotheses every frame:
  (a) no contact: the ball stays on the gravity path, search there; (b) contact at the last point seen:
  after a hit the ball can't speed up, so it must be within (previous speed x time) of that point.
  One stray find off the path must never throw away a confident gravity fit.
- **Lost? Search along the last good path** for up to 1 s before falling back to the players' hands.
- The confidence band widens after a predicted bounce (bounciness and spin vary).
- If the ball is not seen, it is most likely in a player's hand (search near the wrists first).
- The prediction resets at every hit or bounce; the band is wide at the serve and narrows as the ball travels.
- Show AI processing fps on review clips.

## Known false finds still left
a logo patch on a shirt (moves with the player), white court lines, chairs behind the right fence, the odd roof light.
Rules can't solve these well → learned classifier (below).

## Plan: learned ball model 
- Train a small ball-vs-not classifier (then a TrackNet-style detector) on crops from **several videos**, using
  the current tracks as labels plus the confirmed false finds as negatives. One video is not enough (tried).
- Hardware plan: **2 cameras** → true 3D ball by triangulation (no depth guessing), far side
  seen up close, and labels from one camera check the other.
- Keep the camera calibration step per video (court marks), so zones and 3D fits stay in court metres.
