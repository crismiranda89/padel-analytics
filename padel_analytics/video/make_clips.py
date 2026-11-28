import sys; sys.path.insert(0, "src")
from clips import render, W
OUT = (1920, 1080)
# 1) follow the ball, multi-ball trail
w = W("deliver/1_ball_follow_zoom.mp4", OUT)
render(35.0, 41.2, "ball", 1300, OUT, "Ball follow  -  zoom + multi-ball trail", "game time 0:40 + 35s", writer=w, sigma=12); w.close()
# 2) each player, 3 hits
hits = {"near_black": [38.02, 85.18, 156.12], "near_green": [36.38, 81.37, 237.92],
        "far_L": [140.63, 191.37, 217.40], "far_R": [48.95, 100.95, 195.42]}
names = {"near_black": "Player near-right (black #1)", "near_green": "Player near-left (green)",
         "far_L": "Player far-left", "far_R": "Player far-right"}
for slot, ts in hits.items():
    w = W(f"deliver/2_player_{slot}.mp4", OUT)
    for k, t in enumerate(ts):
        far = slot.startswith("far")
        render(t - 1.3, t + 1.0, slot, 620 if far else 900, OUT, names[slot], f"hit {k+1} of {len(ts)}   ({t:.1f}s)", writer=w, sigma=8)
    w.close(); print("done", slot)
# 3) balls into the net
w = W("deliver/3_net_shots.mp4", OUT)
for t0, t1, s in [(100.9, 103.0, "into the net  (clear)"), (16.2, 18.2, "drops at the net  (likely)"), (141.0, 143.0, "off the net top  (likely)")]:
    render(t0, t1, "ball", 1500, OUT, "Ball to the net", s, writer=w, sigma=14)
w.close(); print("done net")
