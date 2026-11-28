"""Ball placement map: where balls arrived in each of the 4 player zones, on a player-free court."""
import json, sys, cv2, numpy as np
from register import Reg
ev = json.load(open("work/events.json")); tl = json.load(open("work/tracklets.json"))
P = {r["i"]: r["s"] for r in (json.loads(l) for l in open("work/players.jsonl"))}
R = json.load(open("work/rallies.json"))["rallies"]
inr = lambda t: any(r["a"] <= t <= r["b"] for r in R)
cap = cv2.VideoCapture("work/trim_1080.mp4")
def grab(i): cap.set(cv2.CAP_PROP_POS_FRAMES, i); return cap.read()[1]
bg = cv2.imread("work/court_bg.jpg"); reg = Reg(grab(int(130 * 60)))
NET = (np.array([555, 592.]), np.array([1395, 752.])); CEN = (np.array([900, 1005.]), np.array([965, 620.]))
side = lambda p, L: np.sign((L[1][0] - L[0][0]) * (p[1] - L[0][1]) - (L[1][1] - L[0][1]) * (p[0] - L[0][0]))
def zone(p):
    near = side(p, NET) > 0
    left = side(p, CEN) < 0
    return ("near" if near else "far") + ("_left" if left else "_right")
pts = []   # (t, kind, x, y) in frame coords
for e in ev:
    if not inr(e["t"]): continue
    if e["type"] == "bounce": pts.append((e["i"], "bounce", e["x"], e["y"]))
    elif e["type"] == "hit" and e.get("slot"):
        b = P.get((e["i"] // 6) * 6, {}).get(e["slot"])
        if b: pts.append((e["i"], "hit", (b[0] + b[2]) / 2, b[3]))
for t in tl:                                   # far-side hits: long flights that start at a far player
    i, x, y = t["pts"][0]
    if t["span"] < 150 or not inr(i / 60): continue
    for k in ("far_L", "far_R"):
        b = P.get((i // 6) * 6, {}).get(k)
        if b and b[0] - 0.6 * (b[3] - b[1]) <= x <= b[2] + 0.6 * (b[3] - b[1]) and b[1] - 0.6 * (b[3] - b[1]) <= y <= b[3]:
            pts.append((i, "hit", (b[0] + b[2]) / 2, b[3])); break
pts.sort(); Hc = {}; out = []
for i, kind, x, y in pts:
    if i not in Hc: Hc[i] = reg.H(grab(i))
    H, n = Hc[i]
    if H is None or n < 60: continue
    q = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0, 0]
    if not (0 <= q[0] < 1920 and 0 <= q[1] < 1080): continue
    out.append({"t": round(i / 60, 2), "kind": kind, "x": float(q[0]), "y": float(q[1]), "zone": zone(q)})
# arrivals: one per ball arriving in a zone (a bounce followed by a hit in the same zone within 1.2 s = 1)
arr = []
for o in out:
    if arr and arr[-1]["zone"] == o["zone"] and o["t"] - arr[-1]["t"] < 1.2: continue
    arr.append(o)
from collections import Counter
cnt = Counter(a["zone"] for a in arr); bcnt = Counter(o["zone"] for o in out if o["kind"] == "bounce")
json.dump({"points": out, "arrivals": cnt, "bounces": bcnt}, open("deliver/4_ball_placement.json", "w"), indent=1)
print("arrivals", dict(cnt), "bounces", dict(bcnt), "points", len(out))
# ---- draw
img = bg.copy(); hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
floor = cv2.inRange(hsv, (95, 90, 80), (125, 255, 255)) > 0
ZC = {"near_left": (80, 220, 80), "near_right": (60, 60, 230), "far_left": (240, 160, 40), "far_right": (40, 200, 240)}
yy, xx = np.mgrid[0:1080, 0:1920]
nearm = ((NET[1][0] - NET[0][0]) * (yy - NET[0][1]) - (NET[1][1] - NET[0][1]) * (xx - NET[0][0])) > 0
leftm = ((CEN[1][0] - CEN[0][0]) * (yy - CEN[0][1]) - (CEN[1][1] - CEN[0][1]) * (xx - CEN[0][0])) < 0
ov = img.copy()
for z, m in {"near_left": nearm & leftm, "near_right": nearm & ~leftm, "far_left": ~nearm & leftm, "far_right": ~nearm & ~leftm}.items():
    ov[floor & m] = ZC[z]
img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
d = CEN[1] - CEN[0]; a = CEN[0] - 0.1 * d; b = CEN[0] + 1.15 * d
cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (255, 255, 255), 2, cv2.LINE_AA)
cv2.line(img, tuple(NET[0].astype(int)), tuple(NET[1].astype(int)), (255, 255, 255), 4, cv2.LINE_AA)
for o in out:
    p = (int(o["x"]), int(o["y"]))
    if o["kind"] == "bounce":
        cv2.circle(img, p, 13, (40, 240, 255), -1, cv2.LINE_AA); cv2.circle(img, p, 13, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        cv2.drawMarker(img, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 4, cv2.LINE_AA)
anchor = {"near_left": (260, 900), "near_right": (1350, 1000), "far_left": (600, 470), "far_right": (1130, 560)}
names = {"near_left": "near-left", "near_right": "near-right", "far_left": "far-left", "far_right": "far-right"}
for z, (x, y) in anchor.items():
    cv2.rectangle(img, (x - 10, y - 58), (x + 330, y + 40), (20, 20, 20), -1); cv2.rectangle(img, (x - 10, y - 58), (x + 330, y + 40), ZC[z], 4)
    cv2.putText(img, f"{names[z]}: {cnt.get(z, 0)} balls", (x, y - 15), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"{bcnt.get(z, 0)} floor bounces seen", (x, y + 22), cv2.FONT_HERSHEY_DUPLEX, 0.7, ZC[z], 1, cv2.LINE_AA)
cv2.rectangle(img, (0, 0), (1920, 70), (20, 20, 20), -1)
cv2.putText(img, "Where the ball went  -  rallies 0:40-6:30   (yellow = floor bounce, white x = player took the ball)", (20, 46), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite("deliver/4_ball_placement_map.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
