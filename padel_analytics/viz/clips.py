"""Zoomed highlight clips from the 4K trim, driven by the existing tracking (work/).
Virtual camera = smoothed crop that follows a target (ball or player); 'ghost' trail
draws the ball at its last positions like a multi-exposure photo."""
import json, subprocess, sys, cv2, numpy as np
W4, H4 = 3840, 2160; FPS = 60
SRC = "game.mp4"; WORK = "work"
st = {int(k): v for k, v in json.load(open(f"{WORK}/ball_state.json")).items()}
P = {r["i"]: r["s"] for r in (json.loads(l) for l in open(f"{WORK}/players.jsonl"))}
cam = [json.loads(l) for l in open(f"{WORK}/cam.jsonl")]
RK = {r["i"]: r["r"] for r in (json.loads(l) for l in open(f"{WORK}/rackets.jsonl"))}
EV = {e["i"]: e for e in json.load(open(f"{WORK}/events.json")) if e["type"] in ("hit", "bounce")}

def frames(t0, t1):
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", SRC, "-t", f"{t1 - t0:.3f}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE); n = W4 * H4 * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H4, W4, 3).copy()

def ball(i):
    s = st.get(i); return (s["x"] * 2, s["y"] * 2) if s else None

def player(i, slot):
    k = (i // 6) * 6; a = P.get(k, {}).get(slot); b = P.get(k + 6, {}).get(slot)
    if a is None and b is None: return None
    a = a or b; b = b or a; w = (i - k) / 6
    return [2 * (a[j] * (1 - w) + b[j] * w) for j in range(4)]

def smooth_track(raw, sigma):
    """raw: list of (cx, cy, h) or None -> filled + gaussian smoothed array"""
    idx = [k for k, r in enumerate(raw) if r is not None]
    if not idx: return None
    arr = np.array([raw[k] if raw[k] is not None else [np.nan] * 3 for k in range(len(raw))], float)
    for c in range(3):
        arr[:, c] = np.interp(np.arange(len(raw)), idx, arr[idx, c])
    k = np.arange(-3 * sigma, 3 * sigma + 1); g = np.exp(-k ** 2 / (2 * sigma ** 2)); g /= g.sum()
    pad = np.pad(arr, ((3 * sigma, 3 * sigma), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, c], g, "valid") for c in range(3)], 1)

def label(img, text, sub=None):
    k = img.shape[1] / 1920 if img.shape[1] >= img.shape[0] else img.shape[1] / 1080 * 0.85
    cv2.rectangle(img, (0, 0), (img.shape[1], int((64 if sub is None else 104) * k)), (20, 20, 20), -1)
    cv2.putText(img, text, (int(24 * k), int(46 * k)), cv2.FONT_HERSHEY_DUPLEX, 1.3 * k, (255, 255, 255), max(2, int(2 * k)), cv2.LINE_AA)
    if sub: cv2.putText(img, sub, (int(24 * k), int(88 * k)), cv2.FONT_HERSHEY_DUPLEX, 0.9 * k, (0, 230, 255), max(1, int(1 * k)), cv2.LINE_AA)

def render(t0, t1, target, zoom_h, out_wh, title, sub=None, ghost=True, sigma=10, writer=None, rackets=False):
    i0 = int(round(t0 * FPS)); n = int(round((t1 - t0) * FPS))
    raw = []
    for i in range(i0, i0 + n):
        if target == "ball":
            b = ball(i); raw.append(None if b is None else (b[0], b[1], zoom_h))
        else:
            p = player(i, target)
            raw.append(None if p is None else ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2 - 0.05 * (p[3] - p[1]),
                                               max(zoom_h, 1.9 * (p[3] - p[1]))))
    tr = smooth_track(raw, sigma)
    if tr is None: print("no target for", title); return
    hist = []; flash = []
    for k, f in enumerate(frames(t0, t1)):
        if k >= n: break
        i = i0 + k; c = cam[i]
        hist = [(x + 2 * c["dx"], y + 2 * c["dy"], j) for x, y, j in hist if i - j <= 36]
        b = ball(i)
        if b: hist.append((b[0], b[1], i))
        if ghost:
            ov = f.copy()
            for x, y, j in hist:
                if (i - j) % 3: continue
                a = 1 - (i - j) / 40
                cv2.circle(ov, (int(x), int(y)), 15, (40, 235, 255), -1, cv2.LINE_AA)
                cv2.circle(ov, (int(x), int(y)), 15, (0, 120, 160), 2, cv2.LINE_AA)
            f = cv2.addWeighted(ov, 0.75, f, 0.25, 0)
            if b: cv2.circle(f, (int(b[0]), int(b[1])), 22, (0, 255, 255), 4, cv2.LINE_AA)
        if rackets:
            k6 = (i // 6) * 6; wt = (i - k6) / 6
            for r in RK.get(k6, []):
                if r["p"] is None: continue
                b = np.array(r["b"]); nx = [np.array(q["b"]) for q in RK.get(k6 + 6, []) if q["p"] == r["p"]]
                if nx:
                    q = min(nx, key=lambda q: np.hypot(*(q[:2] - b[:2])))
                    if np.hypot(*(q[:2] - b[:2])) < 120: b = b * (1 - wt) + q * wt
                x1, y1, x2, y2 = [int(2 * v) for v in b]
                cv2.rectangle(f, (x1, y1), (x2, y2), (80, 255, 80), 6, cv2.LINE_AA)
                cv2.putText(f, "RACKET", (x1, max(40, y1 - 14)), cv2.FONT_HERSHEY_DUPLEX, 1.6, (80, 255, 80), 3, cv2.LINE_AA)
        if i in EV: flash.append([EV[i], 36])
        for fl in flash:
            e = fl[0]; col = (60, 60, 255) if e["type"] == "hit" else (255, 200, 0)
            cv2.circle(f, (int(2 * e["x"]), int(2 * e["y"])), 46, col, 5, cv2.LINE_AA)
            cv2.putText(f, e["type"].upper(), (int(2 * e["x"]) + 52, int(2 * e["y"]) - 10), cv2.FONT_HERSHEY_DUPLEX, 1.8, col, 3, cv2.LINE_AA); fl[1] -= 1
        flash = [fl for fl in flash if fl[1] > 0]
        cx, cy, h = tr[k]; h = min(h, H4); w = h * out_wh[0] / out_wh[1]
        x0 = int(np.clip(cx - w / 2, 0, W4 - w)); y0 = int(np.clip(cy - h / 2, 0, H4 - h))
        crop = cv2.resize(f[y0:y0 + int(h), x0:x0 + int(w)], out_wh, interpolation=cv2.INTER_AREA)
        label(crop, title, sub); writer.write(crop)

def open_writer(path, wh):
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{wh[0]}x{wh[1]}", "-r", str(FPS), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "40M" if max(wh) > 2000 else "12M",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)

class W:
    def __init__(self, path, wh): self.p = open_writer(path, wh)
    def write(self, img): self.p.stdin.write(img.tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()
