import os
"""Racket boxes at 10 fps (COCO 'tennis racket' class works for padel rackets), each assigned
to the player slot whose wrist-height region it overlaps most."""
import json, sys, cv2, numpy as np
from ultralytics import YOLO
work = sys.argv[1]
m = YOLO(os.environ.get("PA_MODELS", ".") + "/yolo11m.pt")
P = {r["i"]: r["s"] for r in (json.loads(l) for l in open(f"{work}/players.jsonl"))}
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4"); out = open(f"{work}/rackets.jsonl", "w"); i = 0; got = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % 6 == 0:
        r = m(f, imgsz=1920, conf=0.2, classes=[38], verbose=False, device="mps")[0]
        rk = []
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; owner = None; bd = 1e9
            for k, pb in P.get(i, {}).items():
                x1, y1, x2, y2 = pb; h = y2 - y1
                # racket centre must be within ~0.7 body heights of the player's box
                dx = max(x1 - cx, 0, cx - x2); dy = max(y1 - 0.4 * h - cy, 0, cy - y2)
                d = np.hypot(dx, dy) / h
                if d < 0.7 and d < bd: owner, bd = k, d
            rk.append({"b": [round(float(v), 1) for v in b], "c": round(float(c), 2), "p": owner})
        got += len(rk)
        out.write(json.dumps({"i": i, "r": rk}) + "\n")
    i += 1
print("done", i, "racket boxes", got)
