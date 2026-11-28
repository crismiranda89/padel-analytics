"""The padel court as a 3D box (metres; x 0..10 across, net y = 0, back walls y = +-10, z up).

Standard court (FIP): 20 x 10 m floor; service lines 6.95 m from the net; centre line between the service lines;
back walls: glass 3 m high + mesh up to 4 m; side walls: glass 3 m high for the first 2 m from each back wall,
then 2 m high for the next 2 m, then mesh up to 3 m towards the net; net 0.88 m in the middle, 0.92 m at the posts.
Used to draw the box on video (check of the calibration) and as the walls/floor the ball bounces off."""
import numpy as np

def segments():
    """list of (name, A, B) 3D segments"""
    S = []
    def add(n, a, b): S.append((n, np.array(a, float), np.array(b, float)))
    # floor
    for y in (-10, 10): add("floor back", (0, y, 0), (10, y, 0))
    for x in (0, 10): add("floor side", (x, -10, 0), (x, 10, 0))
    for y in (-6.95, 6.95): add("service line", (0, y, 0), (10, y, 0))
    add("centre line", (5, -6.95, 0), (5, 6.95, 0))
    # net
    add("net top", (0, 0, 0.92), (5, 0, 0.88)); add("net top", (5, 0, 0.88), (10, 0, 0.92))
    for x in (0, 10): add("net post", (x, 0, 0), (x, 0, 0.92))
    # back walls: glass 3 m, mesh to 4 m
    for y in (-10, 10):
        add("glass top", (0, y, 3), (10, y, 3)); add("mesh top", (0, y, 4), (10, y, 4))
        for x in (0, 10): add("corner", (x, y, 0), (x, y, 4))
    # side walls
    for x in (0, 10):
        for sg in (-1, 1):
            add("glass top", (x, 10 * sg, 3), (x, 8 * sg, 3)); add("glass step", (x, 8 * sg, 3), (x, 8 * sg, 2))
            add("glass top", (x, 8 * sg, 2), (x, 6 * sg, 2)); add("glass end", (x, 6 * sg, 0), (x, 6 * sg, 2))
            add("mesh top", (x, 6 * sg, 3), (x, 0, 3))
    return S

COL = {"floor back": (0, 255, 0), "floor side": (0, 255, 0), "service line": (0, 0, 255), "centre line": (0, 0, 255),
       "net top": (255, 0, 255), "net post": (255, 0, 255), "glass top": (255, 255, 0), "glass step": (255, 255, 0),
       "glass end": (255, 255, 0), "corner": (0, 200, 255), "mesh top": (180, 180, 180)}

def draw(img, project, H_inv=None, thick=2, depth=None):
    """project: 3D points -> reference-image px; H_inv: reference -> this frame (camera motion);
    depth: 3D points -> distance in front of the camera (parts behind / too close are not drawn)"""
    import cv2
    for n, a, b in segments():
        W = a + np.linspace(0, 1, 80)[:, None] * (b - a)
        if depth is not None:
            W = W[depth(W) > 1.0]
            if len(W) < 2: continue
        q = project(W)
        if H_inv is not None:
            q = np.c_[q, np.ones(len(q))] @ H_inv.T; q = q[:, :2] / q[:, 2:]
        ok = np.all(np.isfinite(q), 1) & (np.abs(q).max(1) < 5000)
        if ok.sum() >= 2: cv2.polylines(img, [q[ok].astype(np.int32)], False, COL[n], thick, cv2.LINE_AA)
    return img
