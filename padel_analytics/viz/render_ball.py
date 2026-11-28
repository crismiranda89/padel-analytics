"""Full-game ball tracking review (1080p): trail, predicted path, HIT/BOUNCE/WALL, tracked/lost HUD,
running counts, and a bottom timeline showing where the ball was found (green) inside rallies (grey)."""
import json, sys, subprocess, cv2, numpy as np
work, outp = sys.argv[1], sys.argv[2]
st = json.load(open(f"{work}/ball_state.json"))
ev = json.load(open(f"{work}/events.json"))
R = json.load(open(f"{work}/rallies.json"))["rallies"]
cam = [json.loads(l) for l in open(f"{work}/cam.jsonl")]
EVC = {"hit": (60, 60, 255), "bounce": (255, 200, 0), "wall": (255, 0, 255)}
evi = {e["i"]: e for e in ev if e["type"] in EVC}
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4"); fps = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# timeline: rally = grey, ball found = green
BW, BY, BH = 1880, 1040, 22
bar = np.zeros((BH, BW, 3), np.uint8); bar[:] = (45, 45, 45)
for r in R: bar[:, int(r["a"] * fps / N * BW):int(r["b"] * fps / N * BW)] = (110, 110, 110)
found = np.zeros(BW)
for k in st: found[min(BW - 1, int(int(k) / N * BW))] += 1
per = N / BW
for x in range(BW):
    if found[x] / per > 0.15: bar[:, x] = (60, 200, 60)
tot = len(st); cov = 100 * tot / N
wp = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080",
                       "-r", str(fps), "-i", "-", "-i", f"{work}/trim_1080.mp4", "-map", "0:v", "-map", "1:a", "-c:v", "h264_videotoolbox",
                       "-b:v", "10M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", outp], stdin=subprocess.PIPE)
trail = []; active = []; cnt = {"hit": 0, "bounce": 0, "wall": 0}; seen = 0; i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    c = cam[i]; trail = [(x + c["dx"], y + c["dy"], j) for x, y, j in trail if i - j < 30]
    s = st.get(str(i))
    if s:
        seen += 1; trail.append((s["x"], s["y"], i))
        d0 = i - s["i0"]
        pts = [(int(np.polyval(s["cx"], d0 + k)), int(np.polyval(s["cy"], d0 + k))) for k in range(1, 15)]
        for a, b in zip(pts[::2], pts[1::2]): cv2.line(f, a, b, (255, 255, 255), 2, cv2.LINE_AA)
    for (x1, y1, j1), (x2, y2, j2) in zip(trail, trail[1:]):
        if j2 - j1 <= 4: cv2.line(f, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 3, cv2.LINE_AA)
    if s: cv2.circle(f, (int(s["x"]), int(s["y"])), 11, (0, 255, 255), 2, cv2.LINE_AA)
    if i in evi: active.append([evi[i], 36]); cnt[evi[i]["type"]] += 1
    for a in active:
        e = a[0]; cv2.circle(f, (int(e["x"]), int(e["y"])), 28, EVC[e["type"]], 3, cv2.LINE_AA)
        cv2.putText(f, e["type"].upper(), (int(e["x"]) + 32, int(e["y"]) - 10), cv2.FONT_HERSHEY_DUPLEX, 1.0, EVC[e["type"]], 2, cv2.LINE_AA); a[1] -= 1
    active = [a for a in active if a[1] > 0]
    t = i / fps; inr = any(r["a"] <= t < r["b"] for r in R)
    # HUD
    cv2.rectangle(f, (0, 0), (600, 92), (20, 20, 20), -1)
    cv2.putText(f, f"{int(t // 60)}:{t % 60:05.2f}   {'RALLY' if inr else 'DEAD'}", (14, 38), cv2.FONT_HERSHEY_DUPLEX, 1.0, (120, 230, 120) if inr else (140, 140, 255), 2, cv2.LINE_AA)
    cv2.putText(f, "BALL TRACKED" if s else "ball lost", (360, 38), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255) if s else (150, 150, 150), 2, cv2.LINE_AA)
    cv2.putText(f, f"hits {cnt['hit']}   bounces {cnt['bounce']}   walls {cnt['wall']}   found {100 * seen / (i + 1):.0f}%",
                (14, 76), cv2.FONT_HERSHEY_DUPLEX, 0.7, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.rectangle(f, (1500, 0), (1920, 92), (20, 20, 20), -1)
    cv2.line(f, (1515, 30), (1560, 30), (0, 255, 255), 3); cv2.putText(f, "ball path", (1570, 37), cv2.FONT_HERSHEY_DUPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.line(f, (1720, 30), (1735, 30), (255, 255, 255), 2); cv2.line(f, (1745, 30), (1760, 30), (255, 255, 255), 2)
    cv2.putText(f, "prediction", (1770, 37), cv2.FONT_HERSHEY_DUPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(f, "timeline: grey = rally, green = ball found", (1515, 74), cv2.FONT_HERSHEY_DUPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    f[BY:BY + BH, 20:20 + BW] = bar
    px = 20 + int(i / N * BW); cv2.line(f, (px, BY - 8), (px, BY + BH + 8), (255, 255, 255), 3)
    wp.stdin.write(f.tobytes()); i += 1
wp.stdin.close(); wp.wait(); print("done", i, "frames; ball found", tot, f"({cov:.0f}%)", cnt)
