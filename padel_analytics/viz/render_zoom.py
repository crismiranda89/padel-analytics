"""Review clip v3 (3D gravity prediction) for the predict-then-zoom tracker.
- ball: yellow = original tracker, magenta = found in 4K zoom, cyan = seen in a hand, grey ring = presumed in hand
- prediction: orange dashed path + light-grey confidence band. Wide when a flight has just started (serve / just hit),
  narrowing as the ball travels; restarts at every hit / bounce / wall (direction change).
- 4K zoom inset, and AI processing speed (zoom tracker; with and without 4K decoding)."""
import json, subprocess, sys, cv2, numpy as np
import ballistic as BL, court_box as CB
T0, T1 = int(sys.argv[1]), int(sys.argv[2]); FPS = 60
z = {int(k): v for k, v in json.load(open(f"work/zoomtrack_{T0}_{T1}.json")).items()}
tm = {int(k): v for k, v in json.load(open(f"work/zoomtrack_{T0}_{T1}_timing.json")).items()}
cam = [json.loads(l) for l in open("work/cam.jsonl")]
EV = {e["i"] for e in json.load(open("work/events.json")) if e["type"] in ("hit", "bounce", "wall")}
COL = {"K": (0, 255, 255), "D": (255, 0, 255), "H": (255, 255, 0), "C": (180, 180, 180), "P": (160, 160, 160)}
NAME = {"K": "original tracker", "D": "found in 4K zoom", "H": "seen in hand", "C": "predicted (hidden)", "P": "presumed in hand"}
PRED = (0, 140, 255)
FITS = {int(k): (np.array(v[0]), np.array(v[1]), v[2], v[3]) for k, v in json.load(open(f'work/zoomtrack_{T0}_{T1}_fits.json')).items()}
FR = BL.Frames(T0 * FPS, T1 * FPS); last_seen = -999
import os
SV = json.load(open(f"work/serves_naive_{T0}_{T1}.json")) if os.path.exists(f"work/serves_naive_{T0}_{T1}.json") else []
NM = {"far_L": "far-left player", "far_R": "far-right player", "near_green": "near player (green)", "near_black": "near player (black)"}
seen_n = 0

def fit(fl, k):
    t = np.array([p[0] for p in fl], float); x = np.array([p[1] for p in fl]); y = np.array([p[2] for p in fl]); n = len(fl)
    deg = 2 if (n >= 5 and t[-1] - t[0] >= 6) else 1
    cx, cy = np.polyfit(t, x, deg), np.polyfit(t, y, deg)
    rms = float(np.sqrt(np.mean((np.polyval(cx, t) - x) ** 2 + (np.polyval(cy, t) - y) ** 2))) if n > deg + 1 else 3.0
    return cx, cy, rms

def sig(rms, n, a):
    g = np.sqrt(6.0 / n); return max(1.5, rms) + 1.0 * a * g + 0.03 * a * a * g

src = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(T0), "-i", "game.mp4", "-t", str(T1 - T0), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
wp = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", "60", "-i", "-",
                       "-ss", str(T0), "-t", str(T1 - T0), "-i", "work/trim_audio.wav", "-map", "0:v", "-map", "1:a", "-c:v", "h264_videotoolbox", "-b:v", "10M",
                       "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", f"deliver/zoom_tracker_{T0}_{T1}.mp4"], stdin=subprocess.PIPE)
n4 = 3840 * 2160 * 3; i = T0 * FPS; trail = []; fl = []; cnt = {k: 0 for k in COL}; last = None; win = []
while True:
    b = src.stdout.read(n4)
    if len(b) < n4: break
    f4 = np.frombuffer(b, np.uint8).reshape(2160, 3840, 3)
    f = cv2.resize(f4, (1920, 1080), interpolation=cv2.INTER_AREA)
    Hh = FR.H(i)
    if Hh is not None: CB.draw(f, BL.project, np.linalg.inv(Hh), thick=1, depth=BL.cam_depth)
    c = cam[i]
    trail = [(x + c["dx"], y + c["dy"], j, k) for x, y, j, k in trail if i - j < 30]
    fl = [(j, x + c["dx"], y + c["dy"]) for j, x, y in fl]
    v = z.get(i)
    if v: cnt[v[2]] += 1; last = v
    if v and v[2] in "KD": trail.append((v[0], v[1], i, v[2])); last_seen = i
    # ---- 3D gravity prediction (fit from sightings so far) + confidence band + predicted bounce
    ov = f.copy(); fr_ = FITS.get(i); spd = None
    if fr_ is not None:
        ts = (i + np.arange(1, 46)) / FPS
        mp, sp, mean, bnc = BL.predict(fr_, ts, n_samples=12)
        P = []; up = []; dn = []
        for (u, w), s_ in zip(mp, sp):
            q = FR.from_ref(i, u, w)
            if q is None: break
            P.append(q); 
            if s_ > 160: break
        sp = sp[:len(P)]
        for a_ in range(len(P)):
            d = P[min(a_ + 1, len(P) - 1)] - P[max(a_ - 1, 0)]; nn = np.hypot(*d) + 1e-6; nx, ny = -d[1] / nn, d[0] / nn
            up.append((P[a_][0] + nx * sp[a_], P[a_][1] + ny * sp[a_])); dn.append((P[a_][0] - nx * sp[a_], P[a_][1] - ny * sp[a_]))
        if len(P) >= 2:
            cv2.fillPoly(ov, [np.array(up + dn[::-1], np.int32)], (215, 215, 215)); f = cv2.addWeighted(ov, 0.35, f, 0.65, 0)
            for a_ in range(0, len(P) - 1, 2): cv2.line(f, tuple(map(int, P[a_])), tuple(map(int, P[a_ + 1])), PRED, 3, cv2.LINE_AA)
        for kind, tb, Xb in bnc[:1]:
            if kind == "floor" and tb <= ts[-1]:
                q = BL.project(Xb[None])[0]; q = FR.from_ref(i, *q)
                if q is not None:
                    cv2.ellipse(f, (int(q[0]), int(q[1])), (16, 7), 0, 0, 360, PRED, 2, cv2.LINE_AA)
                    cv2.putText(f, "bounce", (int(q[0]) + 18, int(q[1]) + 5), cv2.FONT_HERSHEY_DUPLEX, 0.5, PRED, 1, cv2.LINE_AA)
        spd = np.linalg.norm(fr_[0][3:]) * 3.6
    elif 0 < i - last_seen <= 12 or (v and v[2] in "KD"):
        # just hit / too few sightings: direction unknown -> wide grey zone
        lv = z.get(last_seen)
        if lv:
            r = int(min(160, 30 + 8 * (i - last_seen + 1)))
            cv2.circle(ov, (int(lv[0]), int(lv[1])), r, (215, 215, 215), -1); f = cv2.addWeighted(ov, 0.25, f, 0.75, 0)
    for (x1, y1, j1, k1), (x2, y2, j2, k2) in zip(trail, trail[1:]):
        if j2 - j1 <= 4: cv2.line(f, (int(x1), int(y1)), (int(x2), int(y2)), COL[k2], 2, cv2.LINE_AA)
    if v:
        x, y, k = int(v[0]), int(v[1]), v[2]
        if k == "C": cv2.circle(f, (x, y), 10, COL[k], 1, cv2.LINE_AA)
        else: cv2.circle(f, (x, y), 14 if k in "KD" else 22, COL[k], 2 if k in "KDH" else 1, cv2.LINE_AA)
    # ---- 4K zoom inset
    if last:
        x, y = int(last[0] * 2), int(last[1] * 2); r = 120
        cc = np.zeros((2 * r, 2 * r, 3), np.uint8); y0, x0 = max(0, y - r), max(0, x - r); q = f4[y0:y + r, x0:x + r]
        cc[:q.shape[0], :q.shape[1]] = q; cc = cv2.resize(cc, (420, 420), interpolation=cv2.INTER_LINEAR)
        cv2.circle(cc, (210, 210), 40, COL[last[2]] if v else (90, 90, 90), 2, cv2.LINE_AA)
        f[110:530, 1480:1900] = cc; cv2.rectangle(f, (1480, 110), (1900, 530), (255, 255, 255), 2)
        cv2.putText(f, "4K zoom", (1490, 140), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    # ---- HUD + AI processing speed (rolling 1 s)
    d_ms, t_ms = tm.get(i, [0, 0]); win = (win + [(d_ms, t_ms)])[-60:]
    dm = np.mean([w[0] for w in win]); tmm = np.mean([w[1] for w in win])
    cv2.rectangle(f, (0, 0), (780, 200), (20, 20, 20), -1)
    t = i / FPS
    cv2.putText(f, f"{t:5.2f}s   {NAME[v[2]] if v else 'no ball'}", (14, 38), cv2.FONT_HERSHEY_DUPLEX, 1.0, COL[v[2]] if v else (150, 150, 150), 2, cv2.LINE_AA)
    yy = 70
    for k in "KDHC":
        cv2.circle(f, (24, yy - 6), 8, COL[k], -1); cv2.putText(f, f"{NAME[k]}: {cnt[k]}", (40, yy), cv2.FONT_HERSHEY_DUPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA); yy += 24
    cv2.line(f, (16, yy - 6), (34, yy - 6), PRED, 3); cv2.putText(f, ("3D gravity prediction + band" + (f"   ball {spd:.0f} km/h" if spd else "")), (40, yy), cv2.FONT_HERSHEY_DUPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.rectangle(f, (1480, 0), (1920, 100), (20, 20, 20), -1)
    cv2.putText(f, "AI processing speed (zoom tracker)", (1492, 28), cv2.FONT_HERSHEY_DUPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(f, f"tracking: {1000 / max(tmm, 0.05):5.0f} fps", (1492, 58), cv2.FONT_HERSHEY_DUPLEX, 0.75, (120, 255, 120), 1, cv2.LINE_AA)
    cv2.putText(f, f"with 4K decode: {1000 / max(dm + tmm, 0.05):4.0f} fps   (video 60)", (1492, 88), cv2.FONT_HERSHEY_DUPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    if v and v[2] in "KDH": seen_n += 1
    n_ = i - T0 * FPS + 1
    cv2.putText(f, f"ball seen: {100 * seen_n / n_:4.0f}% of frames so far", (14, 190), cv2.FONT_HERSHEY_DUPLEX, 0.6, (120, 255, 120), 1, cv2.LINE_AA)
    for sv in SV:
        if 0 <= i - sv["i"] < 150:
            txt = f"SERVE  {sv['team']} team  -  {NM.get(sv['slot'], sv['slot'])}, {'right' if sv['side'] == 'R' else 'left'} side"
            cv2.rectangle(f, (560, 960), (1360, 1020), (20, 20, 20), -1); cv2.rectangle(f, (560, 960), (1360, 1020), (0, 220, 255), 2)
            cv2.putText(f, txt, (580, 1000), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA)
    wp.stdin.write(f.tobytes()); i += 1
wp.stdin.close(); wp.wait(); print("done", i - T0 * FPS)
