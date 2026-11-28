"""Per-frame global camera motion (similarity transform) at 480p using LK flow on corners.
Writes cam.jsonl: i, dx, dy (px at 1080 scale), rot (deg), scale, inlier ratio."""
import sys, json, cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1]); out = open(sys.argv[2], "w")
prev = None; i = 0; S = 1080 / 480
while True:
    ok, f = cap.read()
    if not ok: break
    g = cv2.cvtColor(cv2.resize(f, (854, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    rec = {"i": i, "dx": 0, "dy": 0, "r": 0, "s": 1, "q": 0}
    if prev is not None:
        p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 12)
        if p0 is not None and len(p0) > 20:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            a, b = p0[st == 1], p1[st == 1]
            if len(a) > 15:
                M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2)
                if M is not None:
                    rec = {"i": i, "dx": round(float(M[0, 2]) * S, 2), "dy": round(float(M[1, 2]) * S, 2),
                           "r": round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 3),
                           "s": round(float(np.hypot(M[0, 0], M[1, 0])), 4), "q": round(float(inl.mean()), 2)}
    out.write(json.dumps(rec) + "\n"); prev = g; i += 1
print("done", i)
