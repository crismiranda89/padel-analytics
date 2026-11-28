import json, sys, itertools, numpy as np
from evaluate import score
from ball_track import people_boxes, handling
work = "work"; fps = 60; dur = 20999 / 60
tl = json.load(open(f"{work}/tracklets.json")); gt = json.load(open(f"{work}/gt.json"))
bx = people_boxes(work, 21000); H = [handling(t, bx) for t in tl]
def segs(minn, minspan, gap, pre, post, minreal, trim):
    ev = sorted((t["a"] / fps, t["b"] / fps, h) for t, h in zip(tl, H) if t["n"] >= minn and t["span"] >= minspan)
    S = []
    for e in ev:
        if S and e[0] - S[-1][-1][1] <= gap: S[-1].append(e)
        else: S.append([e])
    out = []
    for g in S:
        real = [e for e in g if not e[2]]
        if len(real) < minreal: continue
        a = (real[0][0] if trim else g[0][0]) - pre; b = (real[-1][1] if trim else g[-1][1]) + post
        out.append({"a": max(0, a), "b": min(dur, b)})
    return out
best = []
for p in itertools.product([6, 10], [40, 80], [4, 5, 6], [0.5, 1.0, 1.5], [1.0, 2.0], [1, 2, 3], [0, 1]):
    s = score(segs(*p), gt, dur); best.append((s["play_kept(recall)"], s["dead_removed"], s["kept_s"], p))
for r in [0.95, 0.93, 0.9]:
    c = [b for b in best if b[0] >= r]; print(r, max(c, key=lambda b: b[1]) if c else None)
