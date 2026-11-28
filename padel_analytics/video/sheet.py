"""Debug contact sheet: frames from t0 every dt seconds, with raw candidates (red) and tracklet trails (yellow)."""
import sys, json, cv2, numpy as np
work, t0, dt, n, tlf, outp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
C = open(f"{work}/ball_cands.jsonl").readlines(); tl = json.load(open(tlf))
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4"); tiles = []
for k in range(n):
    i = int((t0 + k * dt) * 60); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = cap.read()
    for c in json.loads(C[i])["c"]: cv2.circle(f, (int(c[0]), int(c[1])), 12, (0, 0, 255), 2)
    for t in tl:
        if t["a"] <= i <= t["b"] + 20:
            p = np.array([[x, y] for j, x, y in t["pts"] if i - 25 <= j <= i], np.int32)
            if len(p) > 1: cv2.polylines(f, [p], False, (0, 255, 255), 3)
    f = cv2.resize(f, (640, 360)); cv2.putText(f, f"{i/60:.2f}s", (8, 30), 0, 1, (255, 255, 255), 2); tiles.append(f)
cols = 4; rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)]
cv2.imwrite(outp, np.vstack(rows))
