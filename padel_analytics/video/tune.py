import json, sys, itertools, numpy as np
from evaluate import score
work = "work"
tl = json.load(open(f"{work}/tracklets.json")); fps = 60; dur = 20999 / 60
from ball_track import people_boxes, handling
_bx = people_boxes(work, 21000)
_h = [handling(t, _bx) for t in tl]; print("handling tracklets", sum(_h), "of", len(tl))
tl = [t for t, h in zip(tl, _h) if not h]
hits = [h["t"] for h in json.load(open(f"{work}/audio_hits.json"))]; gt = json.load(open(f"{work}/gt.json"))
ball = np.zeros(21000)
for t in tl: ball[t["a"]:t["b"] + 1] = 1
def segs(minn, minspan, gap, pre, post, minev, use_audio):
    ev = [t["a"] / fps for t in tl if t["n"] >= minn and t["span"] >= minspan]
    if use_audio: ev += [h for h in hits if ball[max(0, int(h*fps)-24):int(h*fps)+24].any()]
    ev.sort(); S = []
    for e in ev:
        if S and e - S[-1][1] <= gap: S[-1][1] = e; S[-1][2] += 1
        else: S.append([e, e, 1])
    return [{"a": max(0, a - pre), "b": min(dur, b + post)} for a, b, k in S if k >= minev]
best = []
for p in itertools.product([6, 10, 15], [40, 80, 150], [3, 4, 5, 6], [1.0, 2.0], [1.5, 2.5], [1, 2, 3], [0, 1]):
    s = score(segs(*p), gt, dur); f = s["play_kept(recall)"]; d = s["dead_removed"]
    best.append((0.6 * f + 0.4 * d, f, d, s["kept_s"], p))
best.sort(reverse=True)
for b in best[:8]: print(b)
print("recall>=0.9:", max((b for b in best if b[1] >= 0.9), key=lambda b: b[2], default=None))

s = segs(6, 40, 5, 1.0, 2.5, 3, 0)
gp = gt["play"]; inplay = lambda x: any(a <= x < b for a, b in gp)
print("kept segments:"); [print(f"  {r['a']:.1f}-{r['b']:.1f}") for r in s]
t = np.arange(0, dur, 0.5)
fp = [x for x in t if any(r["a"] <= x < r["b"] for r in s) and not inplay(x) and not any(abs(x-a)<1 or abs(x-b)<1 for a,b in gp)]
fn = [x for x in t if inplay(x) and not any(r["a"] <= x < r["b"] for r in s) and not any(abs(x-a)<1 or abs(x-b)<1 for a,b in gp)]
print("dead kept:", fp); print("play cut:", fn)
