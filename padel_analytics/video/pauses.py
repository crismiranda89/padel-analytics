"""Rally / dead-time segmentation, v1 (2026-11-28).

Evidence: ball 'flights' = yellow moving blobs (camera-compensated), linked with a
constant-velocity predictor, kept only if the path is made of smooth parabolic pieces
and is not in a 'hot' world cell (fence/logo parallax). A rally is a chain of flights
with no gap longer than GAP seconds and at least MINEV flights, padded PRE/POST.

Tuned on the example game against work/gt.json (hand labels):
  play kept 0.95, dead time removed 0.64  (in-sample, so optimistic).
Known misses: far-side play (ball a few px against the white wall), ball handling
before serves (bounces, feeding partner) still reads as play.
"""
import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ball_track import load, link, hot_filter, smooth_score

MINN, MINSPAN, GAP, PRE, POST, MINEV = 6, 40, 5.0, 1.0, 2.5, 3


def segment(work, fps=60.0):
    cands, cam = load(work); n = len(cands); dur = n / fps
    tl = [t for t in link(hot_filter(cands, cam), cam) if smooth_score(t)[0] >= 0.6]
    ev = sorted(t["a"] / fps for t in tl if t["n"] >= MINN and t["span"] >= MINSPAN)
    groups = []
    for e in ev:
        if groups and e - groups[-1][1] <= GAP: groups[-1][1] = e; groups[-1][2] += 1
        else: groups.append([e, e, 1])
    rallies = [{"a": round(max(0, a - PRE), 2), "b": round(min(dur, b + POST), 2), "flights": k}
               for a, b, k in groups if k >= MINEV]
    return {"fps": fps, "dur": dur, "params": dict(MINN=MINN, MINSPAN=MINSPAN, GAP=GAP, PRE=PRE, POST=POST, MINEV=MINEV),
            "rallies": rallies}, tl


if __name__ == "__main__":
    work = sys.argv[1]
    res, tl = segment(work)
    json.dump(res, open(f"{work}/rallies.json", "w"), indent=1)
    json.dump(tl, open(f"{work}/tracklets.json", "w"))
    kept = sum(r["b"] - r["a"] for r in res["rallies"])
    print(f"{len(res['rallies'])} segments, kept {kept:.0f}s of {res['dur']:.0f}s ({100*kept/res['dur']:.0f}%)")
    for r in res["rallies"]: print(f"  {r['a']:7.1f} - {r['b']:7.1f}  ({r['b']-r['a']:4.1f}s) flights={r['flights']}")
