"""Per-second features for the rally classifier."""
import json, numpy as np
def build(work, tl, fps=60):
    n = sum(1 for _ in open(f"{work}/cam.jsonl")); S = int(n // fps)
    cam = [json.loads(l) for l in open(f"{work}/cam.jsonl")]
    camm = np.array([np.hypot(c["dx"], c["dy"]) for c in cam])
    hits = [h["t"] for h in json.load(open(f"{work}/audio_hits.json"))]
    H = np.histogram(hits, bins=np.arange(S + 1))[0]
    ball = np.zeros(n); fast = np.zeros(n); starts = np.zeros(S)
    for t in tl:
        ball[t["a"]:t["b"] + 1] = 1
        if t["speed"] >= 8: fast[t["a"]:t["b"] + 1] = 1
        starts[min(S - 1, t["a"] // fps)] += 1
    rows = [json.loads(l) for l in open(f"{work}/people.jsonl")]
    P = np.zeros((S, 8))
    prevs = {}
    per = [[] for _ in range(S)]
    for r in rows:
        s = r["i"] // fps
        if s >= S: continue
        big = [p for p in r["p"] if p["b"][3] - p["b"][1] > 60]
        hs = sorted([p["b"][3] - p["b"][1] for p in big], reverse=True)
        feet = [((p["b"][0] + p["b"][2]) / 2, p["b"][3]) for p in big]
        sp = []
        for p in big:
            if p["id"] in prevs:
                j, x, y, h = prevs[p["id"]]
                if r["i"] - j <= 12:
                    x2, y2 = (p["b"][0] + p["b"][2]) / 2, p["b"][3]
                    sp.append(np.hypot(x2 - x, y2 - y) / (p["b"][3] - p["b"][1]) * fps / (r["i"] - j))
            prevs[p["id"]] = (r["i"], (p["b"][0] + p["b"][2]) / 2, p["b"][3], 0)
        # nearest pair spread (two biggest people)
        spread = abs(feet[0][0] - feet[1][0]) / 1920 if len(feet) >= 2 else 0
        per[s].append([len(big), hs[0] / 1080 if hs else 0, hs[1] / 1080 if len(hs) > 1 else 0,
                       np.mean(sp) if sp else 0, np.max(sp) if sp else 0, spread])
    for s in range(S):
        a = np.array(per[s]) if per[s] else np.zeros((1, 6))
        P[s, :6] = a.mean(0); P[s, 6] = a[:, 4].max(); P[s, 7] = a[:, 3].std()
    X = []
    for s in range(S):
        sl = slice(s * fps, (s + 1) * fps)
        X.append([ball[sl].mean(), fast[sl].mean(), starts[s], H[s], camm[sl].mean(), *P[s]])
    X = np.array(X)
    # temporal context: +-2 s and +-5 s means
    def ctx(w):
        k = np.ones(2 * w + 1) / (2 * w + 1)
        return np.stack([np.convolve(X[:, j], k, "same") for j in range(X.shape[1])], 1)
    return np.hstack([X, ctx(2), ctx(5)])
NAMES = ["ball", "fast", "starts", "hits", "cam", "npeople", "h1", "h2", "spd_mean", "spd_max", "spread", "spd_maxmax", "spd_std"]
