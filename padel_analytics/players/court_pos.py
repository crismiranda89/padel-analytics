"""Player positions in court metres for the whole game (10 fps samples from work/players.jsonl).

Court axes (right-handed, from calib.py): x 0..10 across (x=0 = left side in the picture), net at y=0,
near back wall y=-10 (near team), far back wall y=+10 (far team).
Feet = bottom-centre of the box -> reference image (camera motion removed) -> ray hits the floor (z=0).
Near players are often cut off at the bottom of the picture: then use the head (top of box) at z=1.75 m.
Out: work/court_pos.json {frame: {slot: [x, y, how]}}  how: f = feet, h = from head."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ballistic as BL
FR = BL.Frames(0, 21000)
out = {}
for l in open("work/players.jsonl"):
    r = json.loads(l); i = r["i"]; row = {}
    for slot, (x1, y1, x2, y2) in r["s"].items():
        if y2 < 1065:
            q = FR.to_ref(i, (x1 + x2) / 2, y2); z, how = 0.0, "f"
        else:
            q = FR.to_ref(i, (x1 + x2) / 2, y1); z, how = 1.75, "h"
        if q is None: continue
        P = BL.ray_at_height(q[0], q[1], z)
        if not (-3 < P[0] < 13 and -13 < P[1] < 13): continue
        row[slot] = [round(float(P[0]), 2), round(float(P[1]), 2), how]
    out[i] = row
json.dump(out, open("work/court_pos.json", "w"))
n = len(out); print("samples", n, {s: sum(s in v for v in out.values()) for s in ("near_green", "near_black", "far_L", "far_R")})
