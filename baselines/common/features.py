
import os, sys, pickle, argparse
from multiprocessing import Pool
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

DATA = os.environ.get("EQNET_DATA", "data")
CACHE = os.path.join(DATA, "features")
BANDS = [(4, 6), (6.5, 8), (8.5, 10), (10.5, 13), (13.5, 18), (18.5, 30), (30.5, 40), (40, 49.5)]

DS = {"zuco": dict(fs=500.0, dir=DATA + "/zuco/{level}", win=200), "cofett": dict(fs=250.0, dir=DATA + "/cofett/{level}", win=100)}
SOSD = {d: [butter(4, b, btype="bandpass", fs=c["fs"], output="sos") for b in BANDS] for d, c in DS.items()}
MAXWIN = 64
def prefix(ds): return "" if ds == "zuco" else ds + "_"

def feat840(x, ds="zuco"):

    SOS = SOSD[ds]
    x = np.asarray(x, np.float64)
    x = x - x.mean(-1, keepdims=True)
    out = []
    for sos in SOS:
        y = sosfiltfilt(sos, x, axis=-1, padlen=min(x.shape[-1] - 1, 3 * (2 * len(sos) + 1)))
        out.append(np.abs(hilbert(y, axis=-1)).mean(-1))
    return np.concatenate(out).astype(np.float32)

def _one(args):
    level, eeg, ds = args
    if level == "sentence": return feat840(eeg, ds)
    if level == "swin":
        w = DS[ds]["win"]; n = max(1, min(MAXWIN, int(round(eeg.shape[-1] / w))))
        return np.stack([feat840(eeg[:, i * w:(i + 1) * w] if (i + 1) * w <= eeg.shape[-1] else eeg[:, -w:], ds) for i in range(n)])
    return np.stack([feat840(w, ds) for w in eeg])

def build(level, split, procs=4, ds="zuco"):
    f = os.path.join(CACHE, f"{prefix(ds)}{level}_{split}_raw.npz")
    if os.path.exists(f):
        return
    raw = pickle.load(open(DS[ds]["dir"].format(level="sentence" if level == "swin" else level) + f"/{split}_split.pkl", "rb"))
    raw = [s for s in raw if s.get("eeg") is not None and str(s.get("content", "")).strip()]
    with Pool(procs) as p:
        feats = p.map(_one, [(level, s["eeg"], ds) for s in raw], chunksize=16)
    texts = np.array([str(s["content"]).strip() for s in raw])
    os.makedirs(CACHE, exist_ok=True)
    if level == "sentence":
        np.savez(f, feats=np.stack(feats), texts=texts)
    else:
        lens = np.array([len(x) for x in feats]); np.savez(f, feats=np.concatenate(feats), lens=lens, texts=texts)
    print(f"{level}/{split}: {len(texts)} samples -> {f}", flush=True)

def load(level, split, kind=None, ds="zuco"):

    tr = np.load(os.path.join(CACHE, f"{prefix(ds)}{level}_train_raw.npz"), allow_pickle=True)
    mu, sd = tr["feats"].mean(0), tr["feats"].std(0) + 1e-6
    z = np.load(os.path.join(CACHE, f"{prefix(ds)}{level}_{split}_{kind + '_' if kind else ''}raw.npz"), allow_pickle=True)
    f = np.nan_to_num((z["feats"] - mu) / sd).astype(np.float32)
    if level in ("word", "swin"):
        f = np.split(f, np.cumsum(z["lens"])[:-1])
    texts = [str(t) for t in z["texts"]]
    u = {t: i for i, t in enumerate(dict.fromkeys(texts))}
    return f, texts, np.array([u[t] for t in texts])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--level", default="sentence"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--dataset", default="zuco")
    a = ap.parse_args()
    for sp in ("train", "val", "test"):
        build(a.level, sp, a.procs, a.dataset)
