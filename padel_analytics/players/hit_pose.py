import os
"""Confirm 'hit' events with pose: ball within racket reach of a wrist.
Reach = 0.55 x body height from the wrist (padel racket ~45 cm + forearm play)."""
import json, sys, cv2, numpy as np
from ultralytics import YOLO
work = sys.argv[1]
ev = json.load(open(f"{work}/events.json"))
pose = YOLO(os.environ.get("PA_MODELS", ".") + "/yolo11m-pose.pt")
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4")
for e in ev:
    if e["type"] != "hit": continue
    cap.set(cv2.CAP_PROP_POS_FRAMES, e["i"]); ok, f = cap.read()
    r = pose(f, imgsz=1280, conf=0.3, verbose=False, device="mps")[0]
    best = None
    if r.keypoints is not None:
        for kp, cf, b in zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            h = b[3] - b[1]
            if h < 60: continue
            for w in (9, 10):                          # left / right wrist
                if cf[w] < 0.3: continue
                d = np.hypot(kp[w][0] - e["x"], kp[w][1] - e["y"]) / h
                if best is None or d < best: best = d
    e["wrist_d"] = None if best is None else round(float(best), 2)
    if e["where"] == "joint":
        e["confirmed"] = bool(best is not None and best <= 0.45 and e.get("angle", 0) >= 60)
    else:
        e["confirmed"] = bool(best is not None and best <= 0.30 and e.get("v", 0) >= 10)
    if not e["confirmed"]: e["type"] = "near_player"
json.dump(ev, open(f"{work}/events.json", "w"), indent=0)
from collections import Counter
print(Counter(e["type"] for e in ev))
