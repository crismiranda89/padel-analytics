"""Far edge of the court floor in the reference image (work/court_bg.jpg) -> work/far_floor_edge.npy.
Strict floor colour (hue 103-112, saturated) so the teal banner on the back glass is NOT counted as floor.
In a low corner view the far back-wall base hides behind the net tape; what stays visible are the side-wall
bases (x = 0 and x = 10 from the net posts back to the far corners). calib.py uses those."""
import cv2, numpy as np
f = cv2.imread("work/court_bg.jpg"); hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
fl = cv2.morphologyEx(cv2.inRange(hsv, (103, 140, 60), (112, 255, 255)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
pts = []
for x in range(560, 1400, 8):
    run = np.convolve((fl[480:780, x] > 0).astype(int), np.ones(6, int), "valid")
    ys = np.nonzero(run == 6)[0]
    if len(ys): pts.append((x, 480 + ys[0]))
np.save("work/far_floor_edge.npy", np.array(pts, float)); print("edge points", len(pts))
