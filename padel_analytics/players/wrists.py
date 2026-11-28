import os
"""Wrist positions per player at 10 fps (YOLO pose on the 1080 proxy), for the 'ball is in a hand' prior.
Out: work/wrists_<t0>_<t1>.json  {frame: [[x1,y1,x2,y2, [[wx,wy],...]], ...]}  (1080 coords, wrists with conf > 0.3)"""
import json, sys, cv2
from ultralytics import YOLO
T0, T1 = float(sys.argv[1]), float(sys.argv[2]); FPS = 60
m = YOLO(os.environ.get("PA_MODELS", ".") + "/yolo11m-pose.pt")
cap = cv2.VideoCapture("work/trim_1080.mp4"); cap.set(cv2.CAP_PROP_POS_FRAMES, int(T0 * FPS)); i = int(T0 * FPS); out = {}
while i < int(T1 * FPS):
    ok, f = cap.read()
    if not ok: break
    if i % 6 == 0:
        r = m(f, imgsz=1920, conf=0.25, verbose=False, device="mps")[0]; ps = []
        for kp, cf, b in zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            ws = [[round(float(kp[w][0]), 1), round(float(kp[w][1]), 1)] for w in (9, 10) if cf[w] > 0.3]
            ps.append([round(float(v), 1) for v in b] + [ws])
        out[i] = ps
    i += 1
json.dump(out, open(f"work/wrists_{int(T0)}_{int(T1)}.json", "w")); print("frames", len(out))
