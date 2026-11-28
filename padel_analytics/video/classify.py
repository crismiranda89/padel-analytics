import json, sys, numpy as np
from sec_features import build
from evaluate import score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
work = "work"; tl = json.load(open(f"{work}/tracklets.json")); gt = json.load(open(f"{work}/gt.json"))
X = build(work, tl); S = len(X); t = np.arange(S) + 0.5
y = np.zeros(S, int); w = np.ones(S)
for a, b in gt["play"]: y[(t >= a) & (t < b)] = 1
for a, b in gt["play"]:
    w[(abs(t - a) < 1) | (abs(t - b) < 1)] = 0
for a, b in gt["unsure"]: w[(t >= a) & (t < b)] = 0
def to_segs(prob, th, pre, post, mingap=3):
    on = prob >= th; segs = []
    for s in range(S):
        if on[s]:
            if segs and s - segs[-1][1] <= mingap: segs[-1][1] = s + 1
            else: segs.append([s, s + 1])
    return [{"a": max(0, a - pre), "b": min(S, b + post)} for a, b in segs if b - a >= 2]
for name, mk in [("logreg", lambda: LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
                 ("gbm", lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0))]:
    prob = np.zeros(S); B = 50
    for k in range(0, S, B):                      # leave-one-block-out (50 s blocks)
        te = np.zeros(S, bool); te[k:k + B] = True
        tr = ~te & (w > 0)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        m = mk(); m.fit((X[tr] - mu) / sd, y[tr]); prob[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    sm = np.convolve(prob, np.ones(3) / 3, "same")
    for th in [0.3, 0.4, 0.5]:
        for pre, post in [(1, 1), (1.5, 1.5)]:
            print(name, th, pre, post, score(to_segs(sm, th, pre, post), gt, S))
    np.save(f"{work}/prob_{name}.npy", sm)
