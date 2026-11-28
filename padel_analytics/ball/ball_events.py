"""Ball events from tracklets: each tracklet is split into parabolic pieces; the joint
between two pieces is an event. Classified as
  hit     - joint next to a player (upper ~75% of the box, with margin) [+ audio hit = conf]
  bounce  - ball was going down (image vy>0) and now goes up, away from players
  wall    - any other direction change (glass / fence / net)
A tracklet that starts fast right next to a player also yields a 'hit' at its start.
Writes events.json and per-frame ball state (position + parabola for prediction)."""
import json, sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ball_track import pieces, people_boxes

def fit(p):
    i = p[:, 0] - p[0, 0]
    return np.polyfit(i, p[:, 1], 2), np.polyfit(i, p[:, 2], 2), p[0, 0]

def vel(f, at):
    cx, cy, i0 = f; d = at - i0
    return np.polyval(np.polyder(cx), d), np.polyval(np.polyder(cy), d)

def near_player(x, y, boxes, up=0.75, m=0.35):
    best = None
    for p in boxes:
        x1, y1, x2, y2 = p["b"]; h = y2 - y1
        if h < 60: continue
        if x1 - m * h <= x <= x2 + m * h and y1 - 0.35 * h <= y <= y1 + up * h:
            d = abs(x - (x1 + x2) / 2)
            if best is None or d < best[0]: best = (d, p["id"])
    return best[1] if best else None

def run(work, fps=60):
    tl = json.load(open(f"{work}/tracklets.json"))
    n = sum(1 for _ in open(f"{work}/cam.jsonl"))
    boxes = people_boxes(work, n)
    hits = np.array([h["t"] for h in json.load(open(f"{work}/audio_hits.json"))])
    ev, state = [], {}
    for k, t in enumerate(tl):
        p = np.array(t["pts"], float)
        pc = [(a, b - 1) for a, b in pieces(t["pts"], tol=2.5, minp=5)]   # inclusive ends
        fits = [fit(p[a:b + 1]) for a, b in pc]
        for (a, b), f in zip(pc, fits):
            for j in range(a, b + 1):
                state[int(p[j, 0])] = {"x": p[j, 1], "y": p[j, 2], "cx": list(f[0]), "cy": list(f[1]), "i0": f[2], "t": k}
        # start of tracklet near a player and fast -> hit
        if pc:
            i0 = int(p[pc[0][0], 0]); x, y = p[pc[0][0], 1:]
            v = np.hypot(*vel(fits[0], i0))
            pid = near_player(x, y, boxes[i0], m=0.5)
            if pid is not None and v > 6:
                ev.append({"i": i0, "type": "hit", "x": x, "y": y, "player": pid, "where": "start", "v": round(float(v), 1)})
        for (a1, b1), (a2, b2), f1, f2 in zip(pc, pc[1:], fits, fits[1:]):
            j = int(p[b1, 0]); x, y = p[b1, 1], p[b1, 2]
            vx1, vy1 = vel(f1, j); vx2, vy2 = vel(f2, j)
            ang = np.degrees(np.arccos(np.clip((vx1 * vx2 + vy1 * vy2) / (np.hypot(vx1, vy1) * np.hypot(vx2, vy2) + 1e-9), -1, 1)))
            if ang < 20: continue                       # just a refit, not a real change
            pid = near_player(x, y, boxes[j])
            if pid is not None: typ = "hit"
            elif vy1 > 1 and vy2 < -1: typ = "bounce"
            else: typ = "wall"
            ev.append({"i": j, "type": typ, "x": x, "y": y, "player": pid, "angle": round(float(ang)), "where": "joint", "v": round(float(np.hypot(vx2, vy2)), 1)})
    ev.sort(key=lambda e: e["i"])
    for e in ev:
        e["t"] = round(e["i"] / fps, 3)
        e["audio"] = bool(len(hits) and np.min(np.abs(hits - e["t"])) < 0.06)
        e["x"], e["y"] = round(float(e["x"]), 1), round(float(e["y"]), 1)
    # de-duplicate events closer than 6 frames (keep hit > bounce > wall)
    rank = {"hit": 0, "bounce": 1, "wall": 2}; out = []
    for e in ev:
        if out and e["i"] - out[-1]["i"] < 6:
            if rank[e["type"]] < rank[out[-1]["type"]]: out[-1] = e
            continue
        out.append(e)
    json.dump(out, open(f"{work}/events.json", "w"), indent=0)
    json.dump({str(k): v for k, v in state.items()}, open(f"{work}/ball_state.json", "w"))
    from collections import Counter
    print(Counter(e["type"] for e in out), "audio-backed:", Counter(e["type"] for e in out if e["audio"]))
    return out

if __name__ == "__main__":
    run(sys.argv[1])
