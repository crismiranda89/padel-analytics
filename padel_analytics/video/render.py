"""Annotated review video: ball trail + predicted path, events, player slots, rally/dead banner."""
import json, sys, cv2, subprocess, numpy as np
work, outp = sys.argv[1], sys.argv[2]
st = json.load(open(f"{work}/ball_state.json"))
ev = json.load(open(f"{work}/events.json"))
P = {r["i"]: r["s"] for r in (json.loads(l) for l in open(f"{work}/players.jsonl"))}
R = json.load(open(f"{work}/rallies.json"))["rallies"]
RK = {r["i"]: r["r"] for r in (json.loads(l) for l in open(f"{work}/rackets.jsonl"))}; last_r = []
cam = [json.loads(l) for l in open(f"{work}/cam.jsonl")]
EVC = {"hit": (0, 0, 255), "bounce": (255, 200, 0), "wall": (255, 0, 255)}
COL = {"near_green": (60, 200, 60), "near_black": (30, 30, 30), "far_L": (255, 128, 0), "far_R": (0, 128, 255)}
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4"); fps = cap.get(cv2.CAP_PROP_FPS)
tmp = outp + ".noaudio.mp4"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"avc1"), fps, (1920, 1080))
trail = []; i = 0; last_p = {}; last_r = []
evi = {e["i"]: e for e in ev if e["type"] in EVC}
active = []
while True:
    ok, f = cap.read()
    if not ok: break
    c = cam[i]; trail = [(x + c["dx"], y + c["dy"], j) for x, y, j in trail if i - j < 24]
    s = st.get(str(i))
    if s:
        trail.append((s["x"], s["y"], i))
        # prediction: extend this piece's parabola 12 frames ahead
        d0 = i - s["i0"]; pts = []
        for k in range(1, 13):
            pts.append((int(np.polyval(s["cx"], d0 + k)), int(np.polyval(s["cy"], d0 + k))))
        for a, b in zip(pts[::2], pts[1::2]): cv2.line(f, a, b, (255, 255, 255), 2)
    for (x1, y1, j1), (x2, y2, j2) in zip(trail, trail[1:]):
        if j2 - j1 <= 4: cv2.line(f, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3)
    if s: cv2.circle(f, (int(s["x"]), int(s["y"])), 9, (0, 255, 255), 2)
    if i in evi: active.append([evi[i], 30])
    for a in active:
        e = a[0]; cv2.circle(f, (int(e["x"]), int(e["y"])), 26, EVC[e["type"]], 3)
        cv2.putText(f, e["type"].upper(), (int(e["x"]) + 28, int(e["y"]) - 10), 0, 1.0, EVC[e["type"]], 3); a[1] -= 1
    active = [a for a in active if a[1] > 0]
    key = (i // 6) * 6
    if key in P: last_p = P[key]
    if key in RK: last_r = RK[key]
    for rk in last_r:
        x1, y1, x2, y2 = map(int, rk["b"]); cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(f, "racket", (x1, y2 + 18), 0, 0.5, (0, 0, 255), 2)
    for k, b in last_p.items():
        x1, y1, x2, y2 = map(int, b); cv2.rectangle(f, (x1, y1), (x2, y2), COL[k], 2)
        cv2.putText(f, k, (x1, max(20, y1 - 6)), 0, 0.6, COL[k], 2)
    t = i / fps; inr = any(r["a"] <= t < r["b"] for r in R)
    cv2.rectangle(f, (0, 0), (330, 50), (0, 140, 0) if inr else (0, 0, 160), -1)
    cv2.putText(f, f"{'RALLY' if inr else 'DEAD'}  {t:6.2f}s", (10, 35), 0, 1.0, (255, 255, 255), 2)
    vw.write(f); i += 1
vw.release()
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", tmp, "-i", f"{work}/trim_1080.mp4",
                "-map", "0:v", "-map", "1:a", "-c:v", "h264_videotoolbox", "-b:v", "10M", "-c:a", "copy", outp], check=True)
import os; os.remove(tmp); print("done", i)
