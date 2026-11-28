"""3D ball flight with gravity, seen by one moving, calibrated camera.

- Reference camera (frame 7800 = 130 s) calibrated from court marks: work/court_cam.json (src/calib.py).
- Any frame i is mapped to the reference image by a homography Hof(i): SIFT registration at keyframes
  every 15 frames + the per-frame camera chain in between (handheld camera moves / tilts).
- A flight = observations (i, u, v) in 1080 px of frame i. We fit X(t) = X0 + V t + 0.5 g t^2 (g = 9.81 down)
  in court metres by least squares on reprojection error in the reference image, then predict forward with
  bounces on the floor (z=0) and the back glass (y = +-10) and side glass (x = 0 / 10).
- Uncertainty: parameter covariance from the fit -> sampled trajectories -> spread per future frame."""
import json, os, sys, cv2, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(__file__))
from register import Reg
from ball_track import world_mats
FPS = 60.0; G = np.array([0, 0, -9.81])
C = json.load(open("work/court_cam.json"))
K = np.array(C["K"]); D = np.array(C["dist"]); RV = np.array(C["rvec"], float).reshape(3, 1); TV = np.array(C["tvec"], float).reshape(3, 1)
REF = C["ref_frame"]
cam = [json.loads(l) for l in open("work/cam.jsonl")]; Ws = world_mats(cam)

class Frames:
    """frame -> reference homography (1080 px), cached per range"""
    def __init__(self, a, b, step=15):
        path = f"work/hof_{a}_{b}.json"
        if os.path.exists(path):
            self.Hk = {int(k): (np.array(v) if v is not None else None) for k, v in json.load(open(path)).items()}
        else:
            cap = cv2.VideoCapture("work/trim_1080.mp4")
            def grab(i): cap.set(cv2.CAP_PROP_POS_FRAMES, i); return cap.read()[1]
            reg = Reg(grab(REF)); self.Hk = {}
            for k in range((a // step) * step, b + step, step):
                g_ = grab(k)
                if g_ is None: self.Hk[k] = None; continue
                H, n = reg.H(g_); self.Hk[k] = H if (H is not None and n >= 40) else None
            json.dump({k: (v.tolist() if v is not None else None) for k, v in self.Hk.items()}, open(path, "w"))
        self.step = step
    def H(self, i):
        k = (i // self.step) * self.step
        for kk in (k, k + self.step, k - self.step, k + 2 * self.step, k - 2 * self.step):
            if self.Hk.get(kk) is not None: return self.Hk[kk] @ Ws[kk] @ np.linalg.inv(Ws[i])
        return None
    def to_ref(self, i, x, y):
        H = self.H(i)
        if H is None: return None
        q = H @ np.array([x, y, 1.]); return q[:2] / q[2]
    def from_ref(self, i, u, v):
        H = self.H(i)
        if H is None: return None
        q = np.linalg.inv(H) @ np.array([u, v, 1.]); return q[:2] / q[2]

def project(X):
    q, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), RV, TV, K, D); return q.reshape(-1, 2)

def cam_depth(X):
    """distance in front of the reference camera (m) for 3D points"""
    Rm, _ = cv2.Rodrigues(RV); return (np.asarray(X, float).reshape(-1, 3) @ Rm.T + TV.ravel())[:, 2]

def ray_at_height(u, v, z):
    """court point on the camera ray through ref pixel (u,v) at height z"""
    Rm, _ = cv2.Rodrigues(RV); Cw = (-Rm.T @ TV).ravel()
    d = Rm.T @ np.linalg.inv(K) @ np.array([u, v, 1.]); s = (z - Cw[2]) / d[2]; return Cw + s * d

def fit(obs):
    """obs: [(t_seconds, u_ref, v_ref)] -> params (X0, V at t=obs[0].t), covariance, rms px"""
    t = np.array([o[0] for o in obs]) - obs[0][0]; uv = np.array([[o[1], o[2]] for o in obs])
    def model(p, tt): return p[:3] + np.outer(tt, p[3:]) + 0.5 * np.outer(tt ** 2, G)
    def res(p): return (project(model(p, t)) - uv).ravel()
    best = None
    for z0 in (0.4, 1.0, 1.8, 3.0):                         # several starting heights (depth is the weak direction)
        A = ray_at_height(*uv[0], z0); B = ray_at_height(*uv[-1], z0 + 0.5 * 9.81 * 0 )
        dt = max(t[-1], 1 / FPS); V0 = (B - A) / dt; V0[2] += 0.5 * 9.81 * dt
        p0 = np.r_[A, V0]
        try:
            s = least_squares(res, p0, bounds=([-3, -14, 0, -45, -45, -25], [13, 14, 8, 45, 45, 25]))
        except Exception: continue
        if best is None or s.cost < best.cost: best = s
    if best is None: return None
    J = best.jac; r = best.fun; dof = max(1, len(r) - 6); s2 = max(1.0, float(r @ r) / dof)
    try: cov = np.linalg.pinv(J.T @ J) * s2
    except Exception: cov = np.eye(6)
    return best.x, cov, float(np.sqrt(np.mean(r ** 2))), obs[0][0]

def simulate(p, t_from, ts, rest=0.7, wall=0.6):
    """positions at absolute times ts (seconds) starting from params p defined at t_from, with bounces"""
    X = p[:3].copy(); V = p[3:].copy(); t = t_from; out = []; dt = 1 / 240.0; bounces = []
    for T in ts:
        while t < T - 1e-9:
            h = min(dt, T - t); X = X + V * h + 0.5 * G * h * h; V = V + G * h; t += h
            if X[2] < 0 and V[2] < 0: X[2] = -X[2]; V[2] = -V[2] * rest; V[:2] *= 0.85; bounces.append(("floor", t, X.copy()))
            for ax, lo, hi in ((1, -10, 10), (0, 0, 10)):
                if X[ax] > hi and V[ax] > 0: X[ax] = 2 * hi - X[ax]; V[ax] = -V[ax] * wall; bounces.append(("wall", t, X.copy()))
                if X[ax] < lo and V[ax] < 0: X[ax] = 2 * lo - X[ax]; V[ax] = -V[ax] * wall; bounces.append(("wall", t, X.copy()))
        out.append(X.copy())
    return np.array(out), bounces

def predict(fitres, ts, n_samples=40, seed=0):
    """mean projected path (ref px) and per-time spread (px) from sampled parameter sets"""
    p, cov, rms, t0 = fitres
    mean, bnc = simulate(p, t0, ts)
    rng = np.random.default_rng(seed); spread = []
    try: S = rng.multivariate_normal(p, cov + 1e-9 * np.eye(6), n_samples)
    except Exception: S = np.repeat(p[None], n_samples, 0)
    R = rng.uniform(0.55, 0.85, n_samples); Wl = rng.uniform(0.45, 0.75, n_samples)   # bounce is less predictable
    paths = np.array([project(simulate(q, t0, ts, rest=r, wall=w)[0]) for q, r, w in zip(S, R, Wl)])
    mp = project(mean)
    sp = np.sqrt(np.mean(np.sum((paths - mp[None]) ** 2, axis=2), axis=0)) + rms
    return mp, sp, mean, bnc
