"""Serve detector from player positions in court metres (work/court_pos.json, 10 fps).

Padel serve formation (any team T serving):
  - server deep: behind the service line (6.95 m from the net), at 7.2..11 m
  - server's partner at the net: <= 5 m from the net
  - receiver deep (>= 6 m) on the DIAGONAL: the other half of the court in x
The formation holds while they wait; the serve is the moment it breaks (server hits and moves in).
Side: the server's right/left as they face the net (near team faces +y: right = x>5; far team: right = x<5).
Padel logic checks (flag, don't fix): the side alternates every point starting on the RIGHT; a server
keeps serving the whole game (>= 4 points); serving team alternates game by game.
Out: work/serves.json"""
import json, numpy as np
FPS = 60
P = {int(k): v for k, v in json.load(open("work/court_pos.json")).items()}
NAMES = {"near_green": "near player (green)", "near_black": "near player (black)", "far_L": "far-left player", "far_R": "far-right player"}
TEAM = {"near": ("near_green", "near_black"), "far": ("far_L", "far_R")}
HB = {}
for l in open("work/players.jsonl"):
    r = json.loads(l); HB[r["i"]] = {k: v[3] - v[1] for k, v in r["s"].items()}
ks = sorted(P)
# median-smooth positions over 5 samples (0.5 s)
S = {}
for n, i in enumerate(ks):
    row = {}
    for slot in NAMES:
        w = [P[j][slot][:2] for j in ks[max(0, n - 2):n + 3] if slot in P[j]]
        if slot in P[i] and len(w) >= 3: row[slot] = np.median(np.array(w), 0)
    S[i] = row

def depth(team, p): return -p[1] if team == "near" else p[1]
def side(team, p): return ("R" if p[0] > 5 else "L") if team == "near" else ("R" if p[0] < 5 else "L")

def formation(row, hb):
    """-> (team, server_slot, receiver_slot, score) or None.
    Near team: metres (well calibrated). Far team: depth from box size only (far-side metres are not reliable
    yet): the deeper far player is the smaller one in the picture."""
    best = None
    fl, fr = "far_L", "far_R"
    far_ok = fl in hb and fr in hb and fl in row and fr in row
    if far_ok:
        deep_far = fl if hb[fl] < hb[fr] else fr; net_far = fr if deep_far == fl else fl
        ratio = hb[net_far] / hb[deep_far]
    # near team serving: server deep, partner at the net, far receiver = deeper far player on the diagonal
    for s_ in ("near_green", "near_black"):
        pt = "near_black" if s_ == "near_green" else "near_green"
        if s_ in row and pt in row and far_ok:
            ds, dp = -row[s_][1], -row[pt][1]
            if 7.2 <= ds <= 11.5 and dp <= 5.0 and (row[s_][0] - 5) * (row[deep_far][0] - 5) < 0 and ratio >= 1.1:
                sc = ds - dp
                if best is None or sc > best[3]: best = ("near", s_, deep_far, sc)
    # far team serving: one far player clearly deeper (smaller), receiver = near player deep on the diagonal
    if far_ok and ratio >= 1.3:
        for r_ in ("near_green", "near_black"):
            if r_ in row and -row[r_][1] >= 6.0 and (row[deep_far][0] - 5) * (row[r_][0] - 5) < 0:
                sc = 5 * (ratio - 1)
                if best is None or sc > best[3]: best = ("far", deep_far, r_, sc)
    return best

segs = []; cur = None; miss = 0
for i in ks:
    f = formation(S[i], HB.get(i, {}))
    if f and cur and f[0] == cur["team"] and f[1] == cur["server"]:
        cur["b"] = i; miss = 0; continue
    if f and (cur is None or miss > 2 or f[:2] != (cur["team"], cur["server"])):
        if cur: segs.append(cur)
        cur = {"a": i, "b": i, "team": f[0], "server": f[1], "recv": f[2]}; miss = 0; continue
    if cur:
        miss += 1
        if miss > 2: segs.append(cur); cur = None
if cur: segs.append(cur)
serves = []
for g in segs:
    if (g["b"] - g["a"]) / FPS < 0.8: continue                      # must hold the formation for a moment
    i = g["b"]; row = S[i]
    if serves and i - serves[-1]["i"] < 4 * FPS and serves[-1]["team"] == g["team"]: continue   # same wait, re-detected
    serves.append({"i": i, "t": round(i / FPS, 2), "team": g["team"], "server": g["server"], "name": NAMES[g["server"]],
                   "side": side(g["team"], row[g["server"]]), "pos": [round(float(v), 1) for v in row[g["server"]]],
                   "hold_s": round((g["b"] - g["a"]) / FPS, 1)})
# group into games by serving team; padel checks
games = []; flags = []
for s in serves:
    if not games or games[-1]["team"] != s["team"]: games.append({"team": s["team"], "serves": []})
    games[-1]["serves"].append(s)
for gi, g in enumerate(games):
    sides = [s["side"] for s in g["serves"]]
    if sides[0] != "R": flags.append(f"game {gi+1}: first serve from the {sides[0]} side (should be RIGHT) at {g['serves'][0]['t']}s")
    for a, b in zip(g["serves"], g["serves"][1:]):
        if a["side"] == b["side"]: flags.append(f"game {gi+1}: two serves in a row from the {a['side']} side at {a['t']}s and {b['t']}s (missed point?)")
    if gi + 1 < len(games) and len(g["serves"]) < 4:
        flags.append(f"game {gi+1}: server changed after only {len(g['serves'])} points at {g['serves'][-1]['t']}s (a game needs >= 4)")
json.dump({"serves": serves, "games": [{"team": g["team"], "n": len(g["serves"]), "t": [s["t"] for s in g["serves"]]} for g in games], "flags": flags},
          open("work/serves.json", "w"), indent=1)
print(f"serves {len(serves)}, games {len(games)}")
for gi, g in enumerate(games):
    print(f"game {gi+1} ({g['team']}): " + "  ".join(f"{s['t']:.1f}s {s['name']} {s['side']}" for s in g["serves"]))
print("flags:"); [print(" -", f) for f in flags]
