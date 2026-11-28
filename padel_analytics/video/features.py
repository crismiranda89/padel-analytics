import os
"""One pass over the 1080p proxy.
 - every frame: moving yellow blobs (ball candidates)  -> ball_cands.jsonl
 - every 6th frame (10 fps at 60): YOLO persons + ByteTrack -> people.jsonl
"""
import sys, json, time, cv2, numpy as np
from ultralytics import YOLO

src, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS); N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
model = YOLO(os.environ.get("PA_MODELS", ".") + "/yolo11m.pt")
fb = open(f"{out}/ball_cands.jsonl", "w"); fp = open(f"{out}/people.jsonl", "w")
prev = None; i = 0; t0 = time.time()
LO, HI = np.array([22, 70, 110]), np.array([48, 255, 255])
k3 = np.ones((3, 3), np.uint8)
while True:
    ok, f = cap.read()
    if not ok: break
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, LO, HI)
    c = []
    if prev is not None:
        mot = cv2.dilate((cv2.absdiff(g, prev) > 18).astype(np.uint8), k3)
        m = cv2.morphologyEx(yel & (mot * 255), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if 3 <= a <= 600 and max(w, h) <= 6 * max(1, min(w, h)) + 4:
                fill = a / (w * h)
                c.append([round(float(cen[j][0]), 1), round(float(cen[j][1]), 1), int(a), int(w), int(h), round(fill, 2)])
    fb.write(json.dumps({"i": i, "c": c}) + "\n")
    if i % 6 == 0:
        r = model.track(f, persist=True, classes=[0], imgsz=1280, conf=0.25, verbose=False, device="mps", tracker="bytetrack.yaml")[0]
        ps = []
        if r.boxes is not None and len(r.boxes):
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
            for b, cf, tid in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids):
                ps.append({"id": tid, "b": [round(v, 1) for v in b], "c": round(cf, 2)})
        fp.write(json.dumps({"i": i, "p": ps}) + "\n")
    prev = g; i += 1
    if i % 1200 == 0:
        print(f"{i}/{N} {i/(time.time()-t0):.0f} fps", flush=True)
json.dump({"fps": fps, "n": i, "w": 1920}, open(f"{out}/meta.json", "w"))
print("done", i)
