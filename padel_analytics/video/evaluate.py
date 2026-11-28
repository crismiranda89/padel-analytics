"""Score rally segments against hand labels at 0.1 s resolution, ignoring +-MARGIN s at each label boundary."""
import json, sys, numpy as np
MARGIN = 1.0
def score(rallies, gt, dur):
    t = np.arange(0, dur, 0.1); y = np.zeros(len(t), bool); ign = np.zeros(len(t), bool); p = np.zeros(len(t), bool)
    for a, b in gt["play"]:
        y |= (t >= a) & (t < b); ign |= (abs(t - a) < MARGIN) | (abs(t - b) < MARGIN)
    for a, b in gt.get("unsure", []): ign |= (t >= a) & (t < b)
    for r in rallies: p |= (t >= r["a"]) & (t < r["b"])
    m = ~ign; tp = (p & y & m).sum(); fp = (p & ~y & m).sum(); fn = (~p & y & m).sum(); tn = (~p & ~y & m).sum()
    return {"play_kept(recall)": round(tp / (tp + fn), 3), "kept_is_play(precision)": round(tp / (tp + fp), 3),
            "dead_removed": round(tn / (tn + fp), 3), "kept_s": round(p.sum() / 10, 1), "gt_play_s": round(y.sum() / 10, 1)}
if __name__ == "__main__":
    work = sys.argv[1]; r = json.load(open(f"{work}/rallies.json")); gt = json.load(open(f"{work}/gt.json"))
    print(score(r["rallies"], gt, r["dur"]))
