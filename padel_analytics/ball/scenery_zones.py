"""Scenery no-go zones for the zoom tracker.

Cells of the reference image where zoom finds keep coming back in 3+ separate runs are scenery
(a yellow-green fence sign, roof lights). Cells on the court floor or the net are never zones:
real balls sit and fly there. The tracker still accepts a find inside a zone when the ball was
right next to it a moment ago, or when it sits on a confident gravity prediction.
usage: scenery_zones.py <tracker output json> <t0> <t1>   -> work/scenery_zones.json"""
import json, sys, cv2, numpy as np
from collections import defaultdict
import ballistic as BL
z = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
A, B = int(float(sys.argv[2]) * 60), int(float(sys.argv[3]) * 60)
FR = BL.Frames(A, B); C = 25
runs = []; cur = []
for i in range(A, B):
    if i in z and z[i][2] in "DH": cur.append(i)
    elif cur: runs.append(cur); cur = []
if cur: runs.append(cur)
cell = defaultdict(set)
for k, rn in enumerate(runs):
    for i in rn:
        q = FR.to_ref(i, *z[i][:2])
        if q is not None: cell[(int(q[0] // C), int(q[1] // C))].add(k)
pts = [[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0] for a, b in [((0, -10), (10, -10)), ((10, -10), (10, 10)), ((10, 10), (0, 10)), ((0, 10), (0, -10))] for t in np.linspace(0, 1, 40)]
floor = BL.project(np.array(pts)).astype(np.float32)
net = cv2.convexHull(BL.project(np.array([[x, 0, zz] for x in np.linspace(0, 10, 30) for zz in (0, 1.0)])).astype(np.float32))
cells = [list(c) for c, ks in cell.items() if len(ks) >= 3
         and cv2.pointPolygonTest(floor, ((c[0] + .5) * C, (c[1] + .5) * C), True) <= -12
         and cv2.pointPolygonTest(net, ((c[0] + .5) * C, (c[1] + .5) * C), True) <= -12]
json.dump({"cell": C, "cells": sorted(cells)}, open("work/scenery_zones.json", "w"))
print("zones", len(cells))
