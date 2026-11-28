"""Assign person detections to 4 fixed player slots (instead of fragmenting tracker IDs).
 near_green / near_black : the two near players, told apart by shirt colour (torso Lab)
 far_L / far_R           : people standing on OUR court's floor (largest blue region) beyond
                           the near pair, ordered left/right in the image
Spectators and people on neighbouring courts are dropped."""
import json, sys, cv2, numpy as np
work = sys.argv[1]
rows = [json.loads(l) for l in open(f"{work}/people.jsonl")]
cap = cv2.VideoCapture(f"{work}/trim_1080.mp4")
out = open(f"{work}/players.jsonl", "w")
stats = {"near_green": 0, "near_black": 0, "far_L": 0, "far_R": 0}
for r in rows:
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["i"]); ok, f = cap.read()
    if not ok: break
    small = cv2.resize(f, (480, 270)); hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (95, 120, 80), (125, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue)
    court = lab == (1 + np.argmax(st[1:, 4])) if n > 1 else np.zeros_like(blue, bool)
    lab_img = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    people = []
    for p in r["p"]:
        x1, y1, x2, y2 = p["b"]; h = y2 - y1; w = x2 - x1
        if h < 45: continue
        fx, fy = (x1 + x2) / 2, y2
        # on our court? check a small patch just below the feet (or the bottom edge of the frame)
        sx, sy = int(fx / 4), int(min(269, fy / 4 + 2))
        on = court[max(0, sy - 3):sy + 4, max(0, sx - 4):sx + 5].any() or y2 > 1070
        if not on: continue
        tx1, tx2 = int(x1 + 0.3 * w), int(x2 - 0.3 * w); ty1, ty2 = int(y1 + 0.2 * h), int(y1 + 0.45 * h)
        torso = lab_img[max(0, ty1):ty2, max(0, tx1):tx2].reshape(-1, 3)
        L, A, B = torso.mean(0) if len(torso) else (0, 128, 128)
        people.append({"b": p["b"], "h": h, "L": float(L), "B": float(B), "fx": fx, "fy": fy})
    people.sort(key=lambda q: -q["h"])
    slots = {}
    near = [q for q in people if q["h"] >= 150][:2]
    for q in near:
        key = "near_green" if q["B"] - 128 > 8 and q["L"] > 70 else "near_black"
        if key in slots:                                  # both look alike: greener one is green
            other = slots[key]; g = max([q, other], key=lambda z: z["B"]); k = min([q, other], key=lambda z: z["B"])
            slots["near_green"], slots["near_black"] = g, k
        else: slots[key] = q
    far = [q for q in people if q["h"] < 150 and q not in near]
    if near: far = [q for q in far if q["fy"] < min(z["fy"] for z in near)]
    far = sorted(far, key=lambda q: -q["h"])[:2]
    for k, q in zip(["far_L", "far_R"], sorted(far, key=lambda q: q["fx"])):
        if len(far) == 1: k = "far_L" if q["fx"] < 960 else "far_R"
        slots[k] = q
    for k in slots: stats[k] += 1
    out.write(json.dumps({"i": r["i"], "s": {k: [round(v, 1) for v in q["b"]] for k, q in slots.items()}}) + "\n")
print({k: round(v / len(rows), 2) for k, v in stats.items()}, "of", len(rows), "samples")
