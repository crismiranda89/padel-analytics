"""Predict-then-zoom ball tracker (gap filler), v3: 3D gravity flight model (calibrated, camera-motion compensated) drives the zoom search.

Idea (owner, 2026-11-28): we know where the ball was; predict where it should be next
(previous trajectory + camera motion), zoom into the 4K frame around that spot and confirm it
there with a *relative* test (yellower than its own surroundings + moving), which is far looser
than the global colour threshold but safe because we only look where the ball should be.

Runs forward from the end of every known track and backward from the start of every known
track (known = work/ball_state.json), then merges. Output: work/zoom_<t0>_<t1>.json
  {frame: [x1080, y1080, kind]}  kind: K known, D detected in zoom, C coasted (predicted only)
"""
import json, subprocess, sys, time, cv2, numpy as np
import ballistic as BL
TIM = {'dec': {}, 'trk': {}}
T0, T1 = float(sys.argv[1]), float(sys.argv[2])
SRC = "game.mp4"; W4, H4 = 3840, 2160; FPS = 60
st = {int(k): v for k, v in json.load(open("work/ball_state.json")).items()}
cam = [json.loads(l) for l in open("work/cam.jsonl")]
A, B = int(T0 * FPS), int(T1 * FPS)
known = {i: (st[i]["x"] * 2, st[i]["y"] * 2) for i in range(A, B) if i in st}
WR = {int(k): v for k, v in json.load(open(f"work/wrists_{int(T0)}_{int(T1)}.json")).items()}
R = json.load(open("work/rallies.json"))["rallies"]
MAXMISS = 8; REL = 9; K3 = np.ones((3, 3), np.uint8)

def decode(a, n):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a / FPS:.4f}", "-i", SRC, "-frames:v", str(n),
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, H4, W4, 3)

def crop(f, x, y, r):
    x0, y0 = int(max(0, x - r)), int(max(0, y - r)); x1, y1 = int(min(W4, x + r)), int(min(H4, y + r))
    return f[y0:y1, x0:x1], x0, y0

def detect(f, pf, px, py, r, off, still_min=999):
    """look for the ball in a (2r)^2 window of 4K frame f around (px,py); pf = previous frame in pass order,
    off = camera shift (4K px) from pf to f. Returns (x, y, strength) or None."""
    c, x0, y0 = crop(f, px, py, r)
    if c.size == 0 or min(c.shape[:2]) < 8: return None
    pc, _, _ = crop(pf, px - off[0], py - off[1], r)
    if pc.shape != c.shape: return None
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.int16)
    b, a, L = lab[..., 2], lab[..., 1], lab[..., 0]
    bg = cv2.medianBlur(lab[..., 2].astype(np.uint8), 31).astype(np.int16)
    rel = b - bg
    g, pg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.cvtColor(pc, cv2.COLOR_BGR2GRAY)
    # local alignment (handles parallax: far scenery like the fence sign moves differently from the court)
    (sx, sy), _ = cv2.phaseCorrelate(pg.astype(np.float32), g.astype(np.float32))
    if abs(sx) < 30 and abs(sy) < 30:
        pg = cv2.warpAffine(pg, np.float32([[1, 0, sx], [0, 1, sy]]), (pg.shape[1], pg.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    mot = cv2.dilate((cv2.absdiff(g, pg) > 12).astype(np.uint8), K3, iterations=2)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    m = ((rel >= REL) & (b >= 138) & (a <= 128) & (L >= 80)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K3)
    n, lab_, sts, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for j in range(1, n):
        x, y, w, h, ar = sts[j]
        if not (5 <= ar <= 900) or max(w, h) > 4 * min(w, h) + 6: continue
        blob = lab_ == j
        moving = mot[blob].mean() > 0.3
        strength = int(rel[blob].max())
        hb = np.median(hsv[..., 0][blob]); sb = np.median(hsv[..., 1][blob])
        if not (20 <= hb <= 60) or sb < 35: continue      # ball hue (yellow-green) with real colour; lines/white fail here
        if L[blob].mean() < 135: continue                  # olive shirt / shadowed patches are darker than the ball
        rr = max(w, h) + 4
        X0, Y0, X1, Y1 = max(0, x - rr), max(0, y - rr), min(c.shape[1], x + w + rr), min(c.shape[0], y + h + rr)
        ring = b[Y0:Y1, X0:X1]; inner = np.zeros(ring.shape, bool); inner[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = True
        if (ring[~inner] >= 136).mean() > 0.25: continue   # yellowish surroundings -> shirt / sign, not a ball
        if not moving and strength < still_min: continue          # still + faint -> not trusted
        cx, cy = cen[j][0] + x0, cen[j][1] + y0
        d = np.hypot(cx - px, cy - py) / r
        score = d - 0.01 * strength
        if best is None or score < best[3]: best = (cx, cy, strength, score)
    return best

VMAX = 90          # 4K px per frame: fastest plausible ball move between two frames
def predict(fl, k):
    """fl: current flight [(frame, x, y)] in current camera coords (4K). Returns (px, py, sigma):
    quadratic fit once the flight is long enough, sigma = fit error + growth with look-ahead,
    shrinking as the flight gets longer (more evidence)."""
    fl = fl[-20:]
    t = np.array([h[0] for h in fl], float); x = np.array([h[1] for h in fl]); y = np.array([h[2] for h in fl])
    n = len(fl); ahead = abs(k - t[-1])
    if n == 1: return x[-1], y[-1], VMAX * ahead
    deg = 2 if (n >= 5 and abs(t[-1] - t[0]) >= 6) else 1
    cx_, cy_ = np.polyfit(t, x, deg), np.polyfit(t, y, deg)
    rms = float(np.sqrt(np.mean((np.polyval(cx_, t) - x) ** 2 + (np.polyval(cy_, t) - y) ** 2))) if n > deg + 1 else 6.0
    g = np.sqrt(6.0 / n)
    sig = max(3.0, rms) + 2.0 * ahead * g + 0.06 * ahead ** 2 * g
    return float(np.polyval(cx_, k)), float(np.polyval(cy_, k)), sig

FR = BL.Frames(A, B); FITS = {}
def fit3(obs3, i):
    """3D prediction at frame i from ref-coord observations; returns (x4K, y4K, sigma4K) or None"""
    if len(obs3) < 6 or abs(obs3[-1][0] - obs3[0][0]) < 5: return None
    key = (obs3[0][0], obs3[-1][0], len(obs3))
    if fit3.key != key:
        fit3.res = BL.fit([(j / FPS, u, v) for j, u, v in obs3[-25:]]); fit3.key = key
    fr_ = fit3.res
    if fr_ is None or fr_[2] > 6: return None
    t = i / FPS; p, cov, rms, t0 = fr_
    if t >= t0:
        mp, sp, _, _ = BL.predict(fr_, [t], n_samples=15)
    else:                                                   # backward pass: closed form, no bounces
        dt = t - t0; X = p[:3] + p[3:] * dt + 0.5 * BL.G * dt * dt; mp = BL.project(X[None]); sp = np.array([rms + 3 + 40 * abs(dt) ** 1.5])
    q = FR.from_ref(i, *mp[0])
    if q is None: return None
    return 2 * q[0], 2 * q[1], 2 * float(sp[0]), fr_
fit3.key = None; fit3.res = None

ZN = json.load(open("work/scenery_zones.json")); ZC = ZN["cell"]
ZONES = {(a + da, b + db) for a, b in ZN["cells"] for da in (-1, 0, 1) for db in (-1, 0, 1)}   # 1-cell margin
GATE = {"zone": 0}
def in_zone(i, x, y):
    q = FR.to_ref(i, x / 2, y / 2)
    return q is not None and (int(q[0] // ZC), int(q[1] // ZC)) in ZONES
def zone_ok(i, d, last, pred=None):
    """a find inside a scenery zone counts only if the ball was right next to it a moment ago,
    or it sits right on a confident gravity prediction (ball flying through the zone)"""
    if d is None or not in_zone(i, d[0], d[1]): return d
    if pred is not None and pred[2] < 60 and np.hypot(d[0] - pred[0], d[1] - pred[1]) <= max(30, 2 * pred[2]): return d
    if last is not None:
        lj, lx, ly = last; gap = abs(i - lj)
        if gap <= 3 and np.hypot(d[0] - lx, d[1] - ly) <= 70 * gap + 30: return d
    GATE["zone"] += 1; return None

def run(order, keep_fits=False):
    """one pass in the given frame order. Flight observations are kept in reference-image coords so the
    3D gravity fit is immune to camera motion; the zoom window is centred on the 3D prediction and sized
    by its uncertainty. A sighting far off the prediction = hit / direction change -> new flight."""
    out = {}; fl = []; obs3 = []; miss = 0; prev = None; prev_i = None; lost = None
    step = 1 if order[1] > order[0] else -1
    CH = 60
    def add(i, x, y):
        q = FR.to_ref(i, x / 2, y / 2)
        if q is not None: obs3.append((i, q[0], q[1]))
    for c0 in range(0, len(order), CH):
        idx = order[c0:c0 + CH]; lo = min(idx)
        t_ = time.perf_counter(); fr = decode(lo, len(idx)); dt_ = (time.perf_counter() - t_) / len(idx)
        for i in idx: TIM['dec'][i] = TIM['dec'].get(i, 0) + dt_
        for i in idx:
            f = fr[i - lo]; t_ = time.perf_counter()
            if prev_i is not None:
                cm = cam[i] if step == 1 else cam[prev_i]
                off = (2 * cm["dx"] * step, 2 * cm["dy"] * step)
                fl = [(j, x + off[0], y + off[1]) for j, x, y in fl]
            else: off = (0, 0)
            P3 = fit3(obs3, i) if fl else None
            if P3: px, py, sg = P3[0], P3[1], P3[2]
            elif fl: px, py, sg = predict(fl, i)
            if keep_fits and P3: FITS[i] = P3[3]
            if i in known:
                x, y = known[i]
                if fl and len(fl) >= 4 and np.hypot(x - px, y - py) > max(40, 4 * sg):
                    fl = fl[-1:]; obs3 = obs3[-1:]                                  # direction change -> new flight
                fl.append((i, x, y)); add(i, x, y); miss = 0; out[i] = (x, y, "K")
            elif fl and prev is not None:
                gap = abs(i - fl[-1][0])
                r = float(np.clip(2.5 * sg + 12, 16, min(300, VMAX * gap + 20)))
                d = zone_ok(i, detect(f, prev, px, py, r, off), fl[-1], (px, py, sg) if P3 else None)
                if d:
                    fl.append((i, d[0], d[1])); add(i, d[0], d[1]); miss = 0; out[i] = (d[0], d[1], "D")
                elif miss >= 1 and len(fl) >= 2 and not (P3 is not None and sg < 40 and miss < 10):
                    lj, lx, ly = fl[-1]; gap = abs(i - lj)
                    # impact hypothesis: the ball changed direction at the last point seen; after a contact it
                    # can't speed up -> it must be within (previous speed x time) of that contact point
                    vprev = np.hypot(fl[-1][1] - fl[-2][1], fl[-1][2] - fl[-2][2]) / max(1, abs(fl[-1][0] - fl[-2][0]))
                    reach = min(VMAX, 1.15 * vprev + 8) * gap + 20
                    d2 = zone_ok(i, detect(f, prev, lx, ly, min(260, reach), off, still_min=999), fl[-1])
                    if d2 and np.hypot(d2[0] - lx, d2[1] - ly) > reach: d2 = None
                    if d2: GATE["impact"] = GATE.get("impact", 0) + 1
                    if d2 and np.hypot(d2[0] - lx, d2[1] - ly) > 15 and (P3 is None or np.hypot(d2[0] - px, d2[1] - py) > 3 * sg):
                        for j in list(out):
                            if out[j][2] == "C" and min(lj, i) < j < max(lj, i): del out[j]
                        fl = [fl[-1], (i, d2[0], d2[1])]; obs3 = obs3[-1:]; add(i, d2[0], d2[1]); miss = 0; out[i] = (d2[0], d2[1], "D"); d = d2
                if not d:
                    miss += 1
                    confident = (P3 is not None and sg < 80) or (len(fl) >= 6 and sg < 70)
                    if confident and miss <= 30: out[i] = (px, py, "C")
                    if (not confident and miss > 6) or miss > 30 or not (0 <= px < W4 and 0 <= py < H4):
                        if len(obs3) >= 6: lost = (list(obs3), list(fl), i)
                        fl = []; obs3 = []; miss = 0
            if not fl and prev is not None and i not in out and lost and abs(i - lost[2]) <= 60:
                LP = fit3(lost[0], i)
                if LP and LP[2] < 120:
                    d = zone_ok(i, detect(f, prev, LP[0], LP[1], float(np.clip(2.5 * LP[2] + 12, 16, 200)), off), None, (LP[0], LP[1], LP[2]))
                    if d:
                        obs3 = list(lost[0]); fl = [(i, d[0], d[1])]; add(i, d[0], d[1]); miss = 0; out[i] = (d[0], d[1], "D"); lost = None
                        GATE["path"] = GATE.get("path", 0) + 1
            if not fl and prev is not None and i not in out:
                best = None
                for p_ in WR.get((i // 6) * 6, []):
                    for wx, wy in p_[4]:
                        d = detect(f, prev, 2 * wx, 2 * wy, 110, off, still_min=14)
                        d = zone_ok(i, d, None)
                        if d and (best is None or d[3] < best[3]): best = d
                if best:
                    fl = [(i, best[0], best[1])]; obs3 = []; add(i, best[0], best[1]); miss = 0; out[i] = (best[0], best[1], "H")
            TIM['trk'][i] = TIM['trk'].get(i, 0) + time.perf_counter() - t_
            prev, prev_i = f, i
    return out

fwd = run(list(range(A, B)), keep_fits=True); print("forward done", sum(v[2] == "D" for v in fwd.values()))
bwd = run(list(range(B - 1, A - 1, -1))); print("backward done", sum(v[2] == "D" for v in bwd.values()))
json.dump({"fwd": {str(k): list(v) for k, v in fwd.items()}, "bwd": {str(k): list(v) for k, v in bwd.items()}}, open(f"work/zoomtrack_{int(T0)}_{int(T1)}_passes.json", "w"), default=float)
# ---- continuity merge: candidates from both passes, follow ONE continuous path (no flip-flopping)
def lim(gap): return 45 * gap + 30          # 4K px the ball can plausibly travel in `gap` frames (+ noise)
cand = {}
for i in range(A, B):
    cs = [v for v in (fwd.get(i), bwd.get(i)) if v and v[2] in "KDH"]
    if any(v[2] == "K" for v in cs): cs = [v for v in cs if v[2] == "K"][:1]
    if len(cs) == 2 and np.hypot(cs[0][0] - cs[1][0], cs[0][1] - cs[1][1]) < 40:
        cs = [((cs[0][0] + cs[1][0]) / 2, (cs[0][1] + cs[1][1]) / 2, cs[0][2])]
    if cs: cand[i] = cs
def support(i, v, ahead=4):
    for j in range(i + 1, min(B, i + ahead + 1)):
        for w in cand.get(j, []):
            if np.hypot(w[0] - v[0], w[1] - v[1]) <= lim(j - i): return 1
    return 0
res = {}; last = None; jumps = 0
for i in range(A, B):
    cs = cand.get(i)
    if not cs: continue
    if last and i - last[0] <= 6:
        ok = [v for v in cs if np.hypot(v[0] - last[1], v[1] - last[2]) <= lim(i - last[0])]
        if ok: v = min(ok, key=lambda v: np.hypot(v[0] - last[1], v[1] - last[2]))
        else:
            ks = [v for v in cs if v[2] == "K"] or [v for v in cs if support(i, v)]
            if not ks: continue                                    # isolated jump -> not the ball
            v = ks[0]; jumps += 1
    else: v = ([v for v in cs if v[2] == "K"] or sorted(cs, key=lambda v: -support(i, v)))[0]
    res[i] = v; last = (i, v[0], v[1])
# chains: consecutive points within reach; zoom-only chains shorter than 5 frames are dropped
chains = []; cur = []
for i in sorted(res):
    if cur and (i - cur[-1] > 6 or np.hypot(res[i][0] - res[cur[-1]][0], res[i][1] - res[cur[-1]][1]) > lim(i - cur[-1])):
        chains.append(cur); cur = []
    cur.append(i)
if cur: chains.append(cur)
short = 0
for ch in chains:
    if (len(ch) < 3 or (len(ch) < 5 and ch[-1] - ch[0] < 8)) and not any(res[i][2] == "K" for i in ch):
        for i in ch: del res[i]; short += 1
print("impacts accepted", GATE.get("impact", 0), "| re-found on last path", GATE.get("path", 0), "| zone-gated finds", GATE["zone"], "| path jumps", jumps, "| short islands dropped", short)
# coasted (predicted) frames between kept points
for i in range(A, B):
    if i in res: continue
    a, b = fwd.get(i), bwd.get(i)
    if a and b and a[2] == "C" and b[2] == "C": res[i] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, "C")
    elif a and a[2] == "C": res[i] = a
    elif b and b[2] == "C": res[i] = b
# static chains (fence signs, balls lying on the floor) are not the ball in play: world-position check
cx = np.cumsum([0] + [2 * cam[i]["dx"] for i in range(A + 1, B)]); cy = np.cumsum([0] + [2 * cam[i]["dy"] for i in range(A + 1, B)])
def world(i, v): return (v[0] - cx[i - A], v[1] - cy[i - A])
runs = []; cur = []
for i in range(A, B):
    if i in res and res[i][2] == "D": cur.append(i)
    elif cur: runs.append(cur); cur = []
if cur: runs.append(cur)
dropped = 0
for rn in runs:
    if len(rn) < 12: continue
    w = np.array([world(i, res[i]) for i in rn])
    if np.hypot(*w.std(0)) < 12:
        for i in rn:
            if res[i][2] == "D": del res[i]; dropped += 1
print("static frames dropped", dropped)
# venue scenery: spots that light up in 3+ separate runs (yellow fence sign, glare) are masked, like a one-off court calibration
from collections import defaultdict
runs = []; cur = []
for i in range(A, B):
    if i in res and res[i][2] == "D": cur.append(i)
    elif cur: runs.append(cur); cur = []
if cur: runs.append(cur)
cell = defaultdict(set)
for k, rn in enumerate(runs):
    for i in rn:
        wx, wy = world(i, res[i]); cell[(int(wx // 60), int(wy // 60))].add(k)
# scenery in reference-image coords (drift-free): small cells hit in 4+ separate runs = fixed object (fence sign)
cell = defaultdict(set)
for k, rn in enumerate(runs):
    for i in rn:
        q = FR.to_ref(i, res[i][0] / 2, res[i][1] / 2)
        if q is not None: cell[(int(q[0] // 25), int(q[1] // 25))].add(k)
hot = set()   # tried: masking repeat spots also removed real balls (net, banner) -> off for now
def world(i, v):
    q = FR.to_ref(i, v[0] / 2, v[1] / 2); return (q[0] * 2.4, q[1] * 2.4) if q is not None else (1e9, 1e9)
# hot = {c for c, ks in cell.items() if len(ks) >= 3}
hd = 0
for i in list(res):
    if res[i][2] not in "DC": continue
    wx, wy = world(i, res[i])
    if (int(wx / 2.4 // 25), int(wy / 2.4 // 25)) in hot: del res[i]; hd += 1
print("scenery frames dropped", hd, "cells", len(hot))
# still nothing: presume it's in the hand of the player nearest to where it was last seen
def wr_at(i):
    return WR.get((i // 6) * 6, [])
last = None
for i in range(A, B):
    if i in res and res[i][2] in "KDH": last = (res[i][0], res[i][1]); continue
    if i in res or last is None: continue
    best = None
    for p_ in wr_at(i):
        for wx, wy in p_[4]:
            d = np.hypot(2 * wx - last[0], 2 * wy - last[1])
            if best is None or d < best[0]: best = (d, 2 * wx, 2 * wy, p_[3] - p_[1])
    t = i / FPS; dead = not any(r["a"] <= t < r["b"] for r in R)
    if best and (dead or best[0] < 2 * 0.35 * best[3]):
        res[i] = (best[1], best[2], "P"); last = (best[1], best[2])
out = {i: [round(v[0] / 2, 1), round(v[1] / 2, 1), v[2]] for i, v in res.items()}
json.dump({str(k): [v[0].tolist(), v[1].tolist(), v[2], v[3]] for k, v in FITS.items()}, open(f"work/zoomtrack_{int(T0)}_{int(T1)}_fits.json", "w"))
json.dump(out, open(f"work/zoomtrack_{int(T0)}_{int(T1)}.json", "w"))
n = B - A; kk = sum(v[2] == "K" for v in out.values()); dd = sum(v[2] == "D" for v in out.values())
hh = sum(v[2] == "H" for v in out.values()); pp = sum(v[2] == "P" for v in out.values())
print(f"in hand seen {hh}, presumed in hand {pp}")
cc = sum(v[2] == "C" for v in out.values()); print(f"predicted through (coast) {cc}")
dec = sum(TIM['dec'].values()); trk = sum(TIM['trk'].values())
print(f"timing for {n} frames (both passes): 4K decode {dec:.1f}s, tracking {trk:.1f}s -> tracking-only {n/trk:.0f} fps, with decode {n/(dec+trk):.0f} fps")
json.dump({str(i): [round(TIM['dec'].get(i, 0) * 1000, 2), round(TIM['trk'].get(i, 0) * 1000, 2)] for i in range(A, B)}, open(f"work/zoomtrack_{int(T0)}_{int(T1)}_timing.json", "w"))
print(f"frames {n}: known {kk} ({100*kk/n:.0f}%), +zoom-detected {dd}, total {kk+dd} ({100*(kk+dd)/n:.0f}%)")
