"""Link per-frame yellow moving blobs into ball tracklets.
Camera motion is removed first (cam.jsonl), then a constant-velocity predictor
associates candidates frame to frame (allowing short gaps). A tracklet is a
'flight' if it lasts >= MINLEN frames and moves a real distance."""
import json, numpy as np

def load(work):
    cands = [json.loads(l)["c"] for l in open(f"{work}/ball_cands.jsonl")]
    cam = [json.loads(l) for l in open(f"{work}/cam.jsonl")]
    return cands, cam

def people_boxes(work, n):
    """person boxes per frame (held from the last 10 fps sample)"""
    boxes = [[] for _ in range(n)]; last = []
    rows = {r["i"]: r["p"] for r in (json.loads(l) for l in open(f"{work}/people.jsonl"))}
    for i in range(n):
        if i in rows: last = rows[i]
        boxes[i] = last
    return boxes

def link(cands, cam, maxgap=4, gate=60, minlen=6):
    active, done = [], []
    for i, cs in enumerate(cands):
        dx, dy = cam[i]["dx"], cam[i]["dy"]
        pts = [(c[0], c[1], c[2]) for c in cs]
        used = set()
        # predict every active track into this frame (camera shift added)
        preds = []
        for t in active:
            (i1, x1, y1, _) = t["p"][-1]
            vx, vy = t["v"]; g = i - i1
            preds.append((x1 + vx * g + dx, y1 + vy * g + dy))
            # carry earlier points along with the camera so velocities stay in "world" pixels
            t["p"] = [(a, x + dx, y + dy, s) for (a, x, y, s) in t["p"]]
        # greedy association by distance
        pairs = sorted(((np.hypot(px - x, py - y), ti, ci) for ti, (px, py) in enumerate(preds)
                        for ci, (x, y, _) in enumerate(pts)))
        took = set()
        for d, ti, ci in pairs:
            t = active[ti]; g = i - t["p"][-1][0]
            if ti in took or ci in used or d > gate * (0.6 + 0.4 * g): continue
            x, y, a = pts[ci]; (i1, x1, y1, _) = t["p"][-1]
            nv = ((x - x1) / g, (y - y1) / g)
            t["v"] = (0.5 * t["v"][0] + 0.5 * nv[0], 0.5 * t["v"][1] + 0.5 * nv[1]) if len(t["p"]) > 1 else nv
            t["p"].append((i, x, y, a)); took.add(ti); used.add(ci)
        keep = []
        for ti, t in enumerate(active):
            if i - t["p"][-1][0] > maxgap: done.append(t)
            else: keep.append(t)
        active = keep
        for ci, (x, y, a) in enumerate(pts):
            if ci not in used: active.append({"p": [(i, x, y, a)], "v": (0.0, 0.0)})
    done += active
    out = []
    for t in done:
        p = t["p"]
        if len(p) < minlen: continue
        xy = np.array([(x, y) for _, x, y, _ in p])
        path = np.sum(np.hypot(*np.diff(xy, axis=0).T)); span = np.hypot(*(xy[-1] - xy[0]))
        frames = p[-1][0] - p[0][0] + 1
        speed = path / frames
        if speed < 2.0 or span < 25: continue          # static / jitter
        if path > 4 * span + 60: continue               # zig-zag noise
        out.append({"a": p[0][0], "b": p[-1][0], "n": len(p), "speed": round(float(speed), 1),
                    "span": round(float(span), 1), "pts": [(i, round(x, 1), round(y, 1)) for i, x, y, _ in p]})
    return out

def pieces(pts, tol=2.5, minp=7):
    """Greedy split of a track into parabolic pieces (bounces / hits are the breaks).
    Returns list of (start_idx, end_idx) into pts."""
    p = np.asarray(pts, float); out = []; s = 0; n = len(p)
    while s < n - 2:
        e = s + 3
        while e <= n:
            i = p[s:e, 0] - p[s, 0]
            if e - s >= 4:
                r = 0
                for k in (1, 2):
                    c = np.polyfit(i, p[s:e, k], 2); r += np.mean((np.polyval(c, i) - p[s:e, k]) ** 2)
                if np.sqrt(r) > tol: break
            e += 1
        e -= 1
        out.append((s, e)); s = max(e - 1, s + 1)
    return [(a, b) for a, b in out if b - a >= minp]

def smooth_score(t):
    pc = pieces(t["pts"])
    good = sum(b - a for a, b in pc)
    return good / max(1, len(t["pts"])), pc

def world_mats(cam):
    """W[i]: 3x3 world->image for frame i (composition of per-frame camera motion)."""
    W = np.eye(3); out = []
    for c in cam:
        th = np.radians(c["r"]); s = c["s"]
        M = np.array([[s * np.cos(th), -s * np.sin(th), c["dx"]], [s * np.sin(th), s * np.cos(th), c["dy"]], [0, 0, 1]])
        W = M @ W; out.append(W.copy())
    return out

def hot_filter(cands, cam, cell=24, win=1800, k=25):
    """Drop candidates that sit in world cells that light up in many frames of a ~30 s window
    (fence/logo parallax, neighbouring court), keep the rest."""
    Ws = world_mats(cam); n = len(cands)
    keys = []
    for i, cs in enumerate(cands):
        Wi = np.linalg.inv(Ws[i]); ks = []
        for c in cs:
            x, y, _ = Wi @ np.array([c[0], c[1], 1.0])
            ks.append((int(x // cell), int(y // cell)))
        keys.append(ks)
    from collections import Counter
    out = []; cnt = Counter(); half = win // 2
    # sliding window counts (frames with a candidate in that cell)
    def add(i, d):
        for kk in set(keys[i]): cnt[kk] += d
    for i in range(min(half, n)): add(i, 1)
    for i in range(n):
        if i + half < n: add(i + half, 1)
        if i - half - 1 >= 0: add(i - half - 1, -1)
        out.append([c for c, kk in zip(cands[i], keys[i]) if cnt[kk] < k])
    return out

def handling(t, boxes, grow=0.0):
    """True when the ball stays around one person the whole time (bouncing before a serve,
    knocking balls to the partner, picking up). boxes = people_boxes() output."""
    owner = {}; inside = 0
    for i, x, y in t["pts"]:
        hit = None
        for p in boxes[i]:
            x1, y1, x2, y2 = p["b"]; w, h = x2 - x1, y2 - y1
            if h < 60: continue
            if x1 - grow * w - 0.3 * h <= x <= x2 + grow * w + 0.3 * h and y1 - 0.3 * h <= y <= y2 + 0.15 * h:
                hit = p["id"]; break
        if hit is not None:
            inside += 1; owner[hit] = owner.get(hit, 0) + 1
    n = len(t["pts"])
    return n > 0 and inside / n >= 0.85 and (max(owner.values()) / n if owner else 0) >= 0.8
