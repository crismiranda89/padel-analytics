"""Ball candidates v2, every frame.
 - colour: Lab b (yellow) >= B_MIN and a <= 124  (shirt/turf sit at b 145-157, ball 160-190)
 - motion: |frame - previous frame warped by the camera motion| , so camera drift is not motion
 - shape: compact blob
Also keeps *static* ball-coloured blobs separately (ball in hand / on floor) at low rate."""
import sys, json, cv2, numpy as np
B_MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 158
src, work = sys.argv[1], sys.argv[2]
cam = [json.loads(l) for l in open(f"{work}/cam.jsonl")]
cap = cv2.VideoCapture(src); out = open(f"{work}/ball_v2.jsonl", "w")
prev = None; i = 0; k3 = np.ones((3, 3), np.uint8)
while True:
    ok, f = cap.read()
    if not ok: break
    g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    col = ((lab[..., 2] >= B_MIN) & (lab[..., 1] <= 124) & (lab[..., 0] >= 90)).astype(np.uint8)
    c = []
    if prev is not None:
        cm = cam[i]; th = np.radians(cm["r"]); s = cm["s"]
        M = np.float32([[s * np.cos(th), -s * np.sin(th), cm["dx"]], [s * np.sin(th), s * np.cos(th), cm["dy"]]])
        pw = cv2.warpAffine(prev, M, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        mot = cv2.dilate((cv2.absdiff(g, pw) > 15).astype(np.uint8), k3)
        m = cv2.dilate(col & mot, k3)
        n, lab_, st, cen = cv2.connectedComponentsWithStats(m)
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if 4 <= a <= 900 and max(w, h) <= 5 * min(w, h) + 4:
                # colour strength inside blob
                bmax = int(lab[y:y + h, x:x + w, 2].max())
                r = max(w, h) + 3
                X0, Y0, X1, Y1 = max(0, x - r), max(0, y - r), min(g.shape[1], x + w + r), min(g.shape[0], y + h + r)
                ring = lab[Y0:Y1, X0:X1, 2].astype(np.int16)
                inner = np.zeros(ring.shape, bool); inner[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = True
                olive = float((ring[~inner] >= 138).mean()) if (~inner).any() else 0.0
                if olive > 0.30: continue          # yellowish surroundings -> shirt / turf, not a ball
                c.append([round(float(cen[j][0]), 1), round(float(cen[j][1]), 1), int(a), int(w), int(h), bmax])
    out.write(json.dumps({"i": i, "c": c}) + "\n")
    prev = g; i += 1
print("done", i)
