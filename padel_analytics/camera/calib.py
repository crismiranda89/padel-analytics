"""Calibrate the reference frame (130 s, court_bg.jpg): focal, pose and radial lens term from court marks.
Court frame (metres): x across 0..10 (left->right in this view), y along, net at y=0, near back wall y=-10, far back wall y=+10, z up (right-handed)."""
import json, cv2, numpy as np
from scipy.optimize import least_squares
import os
REF_FRAME = 7800   # a calm frame with the camera in its final (stable) position; 130 s in the example game
if not os.path.exists("work/court_bg.jpg"):
    cap = cv2.VideoCapture("work/trim_1080.mp4"); cap.set(cv2.CAP_PROP_POS_FRAMES, REF_FRAME); cv2.imwrite("work/court_bg.jpg", cap.read()[1])
bg = cv2.imread("work/court_bg.jpg"); W, H = 1920, 1080
# Court marks below are pixel positions read on the EXAMPLE game's reference frame; re-read them for a new venue.
hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV); white = (hsv[..., 1] < 70) & (hsv[..., 2] > 170); ys, xs = np.nonzero(white)
m = np.abs(ys - (774.6 + 0.2030 * xs)) < 10; sv_pts = np.c_[xs[m], ys[m]][::40].astype(float)          # near service line pixels
m = (np.abs(xs - (-0.1809 * ys + 1078.7)) < 8) & (ys > 690) & (ys < 950); cl_pts = np.c_[xs[m], ys[m]][::20].astype(float)  # centre line
# side-wall bases, measured automatically where the strict floor colour ends (work/far_floor_edge.npy):
# left wall x=0 from the net post back to the far-left corner, right wall x=10 likewise. (The far back-wall base
# itself is hidden behind the net tape in this low view.)
_fe = np.load("work/far_floor_edge.npy")
ls_pts = _fe[(_fe[:, 0] >= 560) & (_fe[:, 0] <= 760)]; rs_pts = _fe[(_fe[:, 0] >= 1200) & (_fe[:, 0] <= 1392)]
P_img = np.array([[537, 587], [1397, 753], [960, 669], [905, 958]], float)
P_w = np.array([[0, 0, 0], [10, 0, 0], [5, 0, 0], [5, -6.95, 0]], float)
def unpack(p):
    f, k1 = p[0], p[1]; r, t = p[2:5], p[5:8]
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]]); return K, np.array([k1, 0, 0, 0.]), r, t
def proj(p, X):
    K, d, r, t = unpack(p); q, _ = cv2.projectPoints(X.reshape(-1, 1, 3), r, t, K, d); return q.reshape(-1, 2)
def res(p):
    out = [(proj(p, P_w) - P_img).ravel() * 1.0]
    # line pixels: distance to projected world line, sampled densely
    for pts, a, b in ((sv_pts, (-3, -6.95, 0), (13, -6.95, 0)), (cl_pts, (5, 0, 0), (5, -6.95, 0)), (ls_pts, (0, 0, 0), (0, 10, 0)), (rs_pts, (10, 0, 0), (10, 10, 0))):
        L = proj(p, np.linspace(a, b, 400)); d = np.min(np.linalg.norm(pts[:, None, :] - L[None], axis=2), 1); out.append((1.5 if (pts is ls_pts or pts is rs_pts) else 0.5) * d)
    return np.concatenate(out)
best = None
for f0 in np.arange(500, 3001, 50):
    K0 = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1.]])
    ok, r0, t0 = cv2.solvePnP(P_w, P_img, K0, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok: continue
    p0 = np.r_[f0, 0.0, r0.ravel(), t0.ravel()]
    e = np.sum(res(p0) ** 2)
    if best is None or e < best[0]: best = (e, p0)
print("grid best f", best[1][0], "err", best[0])
best = least_squares(res, best[1], loss="soft_l1", f_scale=3)
p = best.x; K, d, r, t = unpack(p); R, _ = cv2.Rodrigues(r); C = -R.T @ t
rp = proj(p, P_w) - P_img
for nm, pts, a_, b_ in (("left wall base", ls_pts, (0, 0, 0), (0, 10, 0)), ("right wall base", rs_pts, (10, 0, 0), (10, 10, 0)), ("near service", sv_pts, (-3, -6.95, 0), (13, -6.95, 0))):
    Lq = proj(p, np.linspace(a_, b_, 400)); print(nm, "residual px (median, max)", np.round(np.median(np.min(np.linalg.norm(pts[:, None] - Lq[None], axis=2), 1)), 1), np.round(np.max(np.min(np.linalg.norm(pts[:, None] - Lq[None], axis=2), 1)), 1))
print(f"f={p[0]:.0f}px k1={p[1]:.3f}  camera at x={C[0]:.2f} y={C[1]:.2f} z={C[2]:.2f} m;  point errors px:", np.round(np.linalg.norm(rp, axis=1), 1))
json.dump({"K": K.tolist(), "dist": d.tolist(), "rvec": r.tolist(), "tvec": t.tolist(), "ref_frame": REF_FRAME}, open("work/court_cam.json", "w"))
ov = bg.copy()
def L(a, b, c=(0, 0, 255)):
    q = proj(p, np.linspace(a, b, 60)).astype(int)
    for u, v in zip(q, q[1:]): cv2.line(ov, tuple(u), tuple(v), c, 3)
for yv in (10, 6.95, 0, -6.95, -10): L((0, yv, 0), (10, yv, 0))
L((0, 10, 0), (0, -10, 0)); L((10, 10, 0), (10, -10, 0)); L((5, 6.95, 0), (5, -6.95, 0))
L((0, 0, 0.92), (5, 0, 0.88), (0, 255, 0)); L((5, 0, 0.88), (10, 0, 0.92), (0, 255, 0))   # net top
L((0, 10, 0), (0, 10, 3), (255, 0, 255)); L((10, 10, 0), (10, 10, 3), (255, 0, 255))   # far back corners, 3 m glass
cv2.imwrite("work/court_fit.jpg", cv2.resize(ov, (1280, 720)))
