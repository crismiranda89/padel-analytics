"""Animated placement map on the player-free court: every ball flight is traced, fades,
and each floor bounce stays as a dot. Only rally time, sped up SPEED x.
Uses definite events only (floor bounces from the tracker)."""
import json, sys, subprocess, cv2, numpy as np
from register import Reg
from ball_track import world_mats
SPEED = 3; OUT = (1280, 720); FPS = 60
st = {int(k): v for k, v in json.load(open("work/ball_state.json")).items()}
ev = json.load(open("work/events.json"))
R = json.load(open("work/rallies.json"))["rallies"]
cam = [json.loads(l) for l in open("work/cam.jsonl")]; Ws = world_mats(cam)
cap = cv2.VideoCapture("work/trim_1080.mp4")
def grab(i): cap.set(cv2.CAP_PROP_POS_FRAMES, i); return cap.read()[1]
reg = Reg(grab(130 * 60))
# ---- homography per frame: SIFT at keyframes every 30 frames, camera chain in between
frames = [i for r in R for i in range(int(r["a"] * FPS), int(r["b"] * FPS))]
Hk = {}
for k in sorted({(i // 30) * 30 for i in frames}):
    H, n = reg.H(grab(k)); Hk[k] = H if (H is not None and n >= 60) else None
def Hof(i):
    k = (i // 30) * 30; H = Hk.get(k)
    if H is None: return None
    return H @ Ws[k] @ np.linalg.inv(Ws[i])
def to_ref(i, x, y):
    H = Hof(i)
    if H is None: return None
    q = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]; return (float(q[0]), float(q[1]))
print("keyframes ok:", sum(v is not None for v in Hk.values()), "/", len(Hk))
# ---- court + zones (same geometry as the static map)
bg = cv2.imread("work/court_bg.jpg")
NET = (np.array([555, 592.]), np.array([1395, 752.])); CEN = (np.array([900, 1005.]), np.array([965, 620.]))
sd = lambda p, L: (L[1][0] - L[0][0]) * (p[1] - L[0][1]) - (L[1][1] - L[0][1]) * (p[0] - L[0][0])
def zone(p): return ("near" if sd(p, NET) > 0 else "far") + ("_left" if sd(p, CEN) < 0 else "_right")
ZC = {"near_left": (80, 220, 80), "near_right": (60, 60, 230), "far_left": (240, 160, 40), "far_right": (40, 200, 240)}
hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV); floor = cv2.inRange(hsv, (95, 90, 80), (125, 255, 255)) > 0
yy, xx = np.mgrid[0:1080, 0:1920]
nearm = sd((xx, yy), NET) > 0; leftm = sd((xx, yy), CEN) < 0
ov = bg.copy()
for z, m in {"near_left": nearm & leftm, "near_right": nearm & ~leftm, "far_left": ~nearm & leftm, "far_right": ~nearm & ~leftm}.items():
    ov[floor & m] = ZC[z]
base = cv2.addWeighted(ov, 0.3, bg, 0.7, 0)
d = CEN[1] - CEN[0]
cv2.line(base, tuple((CEN[0] - 0.1 * d).astype(int)), tuple((CEN[0] + 1.15 * d).astype(int)), (255, 255, 255), 2, cv2.LINE_AA)
cv2.line(base, tuple(NET[0].astype(int)), tuple(NET[1].astype(int)), (255, 255, 255), 4, cv2.LINE_AA)
bounces = sorted((e["i"], e["x"], e["y"]) for e in ev if e["type"] == "bounce" and any(r["a"] <= e["t"] <= r["b"] for r in R))
bref = [(i, to_ref(i, x, y)) for i, x, y in bounces]; bref = [(i, p) for i, p in bref if p]
# ---- render
S = 1280 / 1920
wp = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT[0]}x{OUT[1]}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", "deliver/4_ball_map_animated.mp4"], stdin=subprocess.PIPE)
names = {"near_left": "near-left", "near_right": "near-right", "far_left": "far-left", "far_right": "far-right"}
anchor = {"near_left": (40, 640), "near_right": (900, 640), "far_left": (300, 300), "far_right": (760, 360)}
trail = {}   # frame -> ref point
for oi, i in enumerate(frames[::SPEED]):
    for j in range(i - SPEED + 1, i + 1):
        s = st.get(j)
        if s:
            p = to_ref(j, s["x"] * 1.0, s["y"] * 1.0)
            if p: trail[j] = p
    img = base.copy()
    landed = [(j, p) for j, p in bref if j <= i]
    cnt = {}
    for j, p in landed:
        z = zone(p); cnt[z] = cnt.get(z, 0) + 1
        fresh = i - j < 20
        cv2.circle(img, (int(p[0]), int(p[1])), 22 if fresh else 13, (40, 240, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(p[0]), int(p[1])), 22 if fresh else 13, (0, 0, 0), 2, cv2.LINE_AA)
    # trace of the last 1.2 s: line + ghost balls, fading
    pts = [(j, trail[j]) for j in range(i - 72, i + 1) if j in trail]
    for (j1, p1), (j2, p2) in zip(pts, pts[1:]):
        if j2 - j1 > 5: continue
        a = 1 - (i - j2) / 72; col = tuple(int(c * a + 40 * (1 - a)) for c in (60, 255, 255))
        cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), col, 4, cv2.LINE_AA)
    for j, p in pts[::4]:
        a = 1 - (i - j) / 72; cv2.circle(img, (int(p[0]), int(p[1])), int(5 + 7 * a), (40, 235, 255), -1, cv2.LINE_AA)
    if pts and i - pts[-1][0] < 4:
        p = pts[-1][1]; cv2.circle(img, (int(p[0]), int(p[1])), 16, (255, 255, 255), 3, cv2.LINE_AA)
    img = cv2.resize(img, OUT, interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (OUT[0], 48), (20, 20, 20), -1)
    cv2.putText(img, f"Where the ball went  -  floor bounces   x{SPEED} speed   game {i/FPS:5.1f}s", (16, 33), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    for z, (x, y) in anchor.items():
        cv2.rectangle(img, (x, y - 34), (x + 230, y + 10), (20, 20, 20), -1); cv2.rectangle(img, (x, y - 34), (x + 230, y + 10), ZC[z], 3)
        cv2.putText(img, f"{names[z]}: {cnt.get(z, 0)}", (x + 10, y), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    wp.stdin.write(img.tobytes())
# hold the final map 3 s
for _ in range(180): wp.stdin.write(img.tobytes())
wp.stdin.close(); wp.wait()
cv2.imwrite("deliver/4_ball_map_final.jpg", img)
print("bounces", len(bref), "zones", {z: sum(1 for _, p in bref if zone(p) == z) for z in ZC})
