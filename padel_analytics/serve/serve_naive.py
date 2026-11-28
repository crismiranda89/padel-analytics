"""Naive serve detector on top of the ball tracker (pause + ball + the server).

A serve = the game was paused (>= 2.5 s with no ball in flight), then the ball's first flight starts at a
player's wrist, and that player stands behind the service line (>= 6.5 m from the net, court metres).
Side = the server's right/left as they face the net. usage: serve_naive.py <t0> <t1> -> work/serves_naive_<t0>_<t1>.json"""
import json, sys, numpy as np
T0, T1 = int(sys.argv[1]), int(sys.argv[2]); FPS = 60; A, B = T0 * FPS, T1 * FPS
z = {int(k): v for k, v in json.load(open(f"work/zoomtrack_{T0}_{T1}.json")).items()}
WR = {int(k): v for k, v in json.load(open(f"work/wrists_{T0}_{T1}.json")).items()}
P = {int(k): v for k, v in json.load(open("work/court_pos.json")).items()}
PL = {json.loads(l)["i"]: json.loads(l)["s"] for l in open("work/players.jsonl")}
PAUSE = int(2.0 * FPS)      # no FAST ball for >= 2 s = the game is paused (bouncing / carrying the ball is slow)
FAST = 9.0                  # px per frame (1080p): a struck ball, not a bounce at the feet
seen = sorted(i for i in range(A, B) if i in z and z[i][2] in "KD")
fast = []
for a_, b_ in zip(seen, seen[1:]):
    if b_ - a_ <= 3 and np.hypot(z[b_][0] - z[a_][0], z[b_][1] - z[a_][1]) / (b_ - a_) >= FAST: fast.append(a_)
# flights = runs of fast motion; a serve = first flight after a pause, started next to a player behind the service line
runs = []; cur = []
for i in fast:
    if cur and i - cur[-1] > 8: runs.append(cur); cur = []
    cur.append(i)
if cur: runs.append(cur)
serves = []; last = A - PAUSE - 1
for rn in runs:
    if len(rn) < 5: continue                       # short blips (bounces, false finds) don't end a pause
    if rn[0] - last >= PAUSE:
        i0 = rn[0]; k6 = (i0 // 6) * 6
        # the tracker often picks a serve up mid-flight: who served follows from the direction of travel
        # (towards the camera = served by the far team); the server = that team's deepest player
        team = "far" if z[rn[-1]][1] > z[rn[0]][1] else "near"
        slots = ("far_L", "far_R") if team == "far" else ("near_green", "near_black")
        pos = {sl: P.get(k6, {}).get(sl) for sl in slots}; pos = {k: v for k, v in pos.items() if v is not None}
        sl = max(pos, key=lambda k: abs(pos[k][1])) if pos else None
        p_ = pos.get(sl) if sl else None
        side = None
        if p_ is not None: side = ("R" if p_[0] > 5 else "L") if team == "near" else ("R" if p_[0] < 5 else "L")
        serves.append({"i": i0, "t": round(i0 / FPS, 2), "team": team, "slot": sl, "side": side,
                       "pos": [round(p_[0], 1), round(p_[1], 1)] if p_ is not None else None,
                       "server_deep": bool(p_ is not None and abs(p_[1]) >= 6.5), "pause_s": round((rn[0] - last) / FPS, 1)})
    last = rn[-1]
serves = [s_ for s_ in serves if s_["server_deep"]]
json.dump(serves, open(f"work/serves_naive_{T0}_{T1}.json", "w"), indent=1)
for s in serves: print(s)
print("serves", len(serves))
