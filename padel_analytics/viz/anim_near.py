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
frames = [j for e in ev if e["type"] == "bounce" for j in range(e["i"] - 66, e["i"] + 1)]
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
# ---- render: only balls landing near-left / near-right, last 1 s of flight each, back to back
STEP = 3; LAST = 60
near = [(i, p) for i, p in bref if zone(p).startswith("near")]
wp = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{OUT[0]}x{OUT[1]}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", "deliver/4_ball_map_animated.mp4"], stdin=subprocess.PIPE)
anchor = {"near_left": (40, 640), "near_right": (900, 640)}; names = {"near_left": "near-left", "near_right": "near-right"}
done = []; cnt = {}
def frame(trace, cur, pop=None):
    img = base.copy()
    for p in done: cv2.circle(img, (int(p[0]), int(p[1])), 13, (40, 240, 255), -1, cv2.LINE_AA); cv2.circle(img, (int(p[0]), int(p[1])), 13, (0, 0, 0), 2, cv2.LINE_AA)
    for (j1, p1), (j2, p2) in zip(trace, trace[1:]):
        if j2 - j1 <= 5: cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (60, 255, 255), 4, cv2.LINE_AA)
    for j, p in trace[::4]: cv2.circle(img, (int(p[0]), int(p[1])), 8, (40, 235, 255), -1, cv2.LINE_AA)
    if cur: cv2.circle(img, (int(cur[0]), int(cur[1])), 16, (255, 255, 255), 3, cv2.LINE_AA)
    if pop: cv2.circle(img, (int(pop[0][0]), int(pop[0][1])), pop[1], (255, 255, 255), 3, cv2.LINE_AA)
    img = cv2.resize(img, OUT, interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (OUT[0], 48), (20, 20, 20), -1)
    cv2.putText(img, "Balls landing on the near side  -  last second of each flight", (16, 33), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    for z, (x, y) in anchor.items():
        cv2.rectangle(img, (x, y - 34), (x + 230, y + 10), (20, 20, 20), -1); cv2.rectangle(img, (x, y - 34), (x + 230, y + 10), ZC[z], 3)
        cv2.putText(img, f"{names[z]}: {cnt.get(z, 0)}", (x + 10, y), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    return img
for bi, bp in near:
    trace = []
    for j in range(bi - LAST, bi + 1):
        s = st.get(j)
        if s:
            p = to_ref(j, s["x"], s["y"])
            if p: trace.append((j, p))
    trace.append((bi, bp))
    for k in range(STEP, LAST + 1, STEP):
        upto = [t for t in trace if t[0] <= bi - LAST + k]
        wp.stdin.write(frame(upto, upto[-1][1] if upto else None).tobytes())
    done.append(bp); z = zone(bp); cnt[z] = cnt.get(z, 0) + 1
    for r in (30, 24, 18):                                   # quick "landing" pop
        wp.stdin.write(frame([], None, (bp, r)).tobytes())
img = frame([], None)
for _ in range(120): wp.stdin.write(img.tobytes())
wp.stdin.close(); wp.wait(); cv2.imwrite("deliver/4_ball_map_final.jpg", img)
print("near bounces", len(near), cnt)
