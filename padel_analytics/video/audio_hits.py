"""Hit candidates from audio: sharp broadband transients (racket/glass/floor impacts)."""
import sys, json, numpy as np, wave
from scipy.signal import butter, sosfilt, find_peaks

def load(p):
    w = wave.open(p); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x, sr

def hits(x, sr, hop=0.005):
    sos = butter(4, 1500, 'hp', fs=sr, output='sos')
    y = sosfilt(sos, x)
    n = int(sr * hop)
    e = np.sqrt(np.add.reduceat(y**2, np.arange(0, len(y), n)) / n) + 1e-6
    db = 20 * np.log10(e)
    base = np.convolve(db, np.ones(200) / 200, 'same')         # 1 s local background
    flux = np.maximum(np.diff(db, prepend=db[0]), 0)            # sudden rise
    score = (db - base) * (flux > 6)
    pk, pr = find_peaks(score, height=12, distance=int(0.12 / hop))
    return [{"t": round(i * hop, 3), "db": round(float(db[i]), 1), "s": round(float(score[i]), 1)} for i in pk], db

if __name__ == "__main__":
    x, sr = load(sys.argv[1])
    h, db = hits(x, sr)
    json.dump(h, open(sys.argv[2], "w"))
    print(len(h), "hits"); print([x["t"] for x in h[:60]])
