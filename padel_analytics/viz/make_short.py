"""Portrait Short v2 (1080x1920): ball map animation -> 4 players -> ball follow -> net shot -> rackets.
Reuses existing tracking; pieces go to short/v2/, joined with game audio by short/v2/join.sh."""
import os, subprocess, sys, cv2, numpy as np
from clips import render, W
OUT = (1080, 1920); D = "short/v2"; os.makedirs(D, exist_ok=True)

def text(img, s, y, scale, col=(255, 255, 255), th=2):
    (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, scale, th)
    cv2.putText(img, s, ((img.shape[1] - w) // 2, y), cv2.FONT_HERSHEY_DUPLEX, scale, col, th, cv2.LINE_AA)

# 1) ball map animation, landscape panel inside a portrait frame
cap = cv2.VideoCapture("deliver/4_ball_map_animated.mp4"); w = W(f"{D}/a_map.mp4", OUT)
while True:
    ok, f = cap.read()
    if not ok: break
    f = cv2.resize(f[48:], (1080, 567), interpolation=cv2.INTER_AREA)
    img = np.full((1920, 1080, 3), 18, np.uint8); img[640:1207] = f
    text(img, "WHERE THE BALL LANDS", 470, 1.9, th=4)
    text(img, "near side  -  last second of each flight", 545, 1.0, (0, 230, 255))
    text(img, "players removed from the court", 1330, 1.0, (200, 200, 200))
    text(img, "tracked from one phone camera", 1390, 1.0, (200, 200, 200))
    w.write(img)
w.close(); print("map")

# 2) ball follow, multi-ball trail
w = W(f"{D}/c_ball.mp4", OUT)
render(35.0, 41.2, "ball", 2000, OUT, "Ball follow", "zoom + multi-ball trail", writer=w, sigma=12); w.close(); print("ball")

# 3) ball into the net
w = W(f"{D}/d_net.mp4", OUT)
render(100.9, 103.0, "ball", 2160, OUT, "Ball to the net", "into the net", writer=w, sigma=14); w.close(); print("net")

# 4) racket tracking, 3 near-side hits
w = W(f"{D}/e_racket.mp4", OUT)
for k, (t, slot) in enumerate([(76.02, "near_black"), (89.87, "near_green"), (273.93, "near_green")]):
    render(t - 1.3, t + 1.0, slot, 1250, OUT, "Racket tracking", f"hit {k+1} of 3", writer=w, sigma=8, rackets=True)
w.close(); print("racket")
