# Converts ISP-MED WFDB records to the array used by the analyses: 12 leads, first 10 s, 100 Hz, mV,
# per-lead median removed, clipped to +/-10 mV. Output: work/ispmed_out/X.npy (records in map_file.csv order).
import os, numpy as np, pandas as pd, scipy.signal

W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work")))
D = f"{W}/.cache/mxecg/x/ecg_dataset"; OUT = f"{W}/ispmed_out"; os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(f"{D}/map_file.csv", sep=";")
X = []
for rid in M.ID:
    h = open(f"{D}/data/{rid}.hea").read().splitlines()
    n, fs, ns = int(h[0].split()[1]), int(h[0].split()[2]), int(h[0].split()[3])
    g = [float(l.split()[2].split("(")[0]) for l in h[1:1 + n]]
    v = np.fromfile(f"{D}/data/{rid}.dat", "<i4")[: ns * n].reshape(ns, n).T.astype(np.float32) / np.array(g, np.float32)[:, None] / 1000.0
    v = scipy.signal.resample_poly(v[:, : 10 * fs], 100, fs, axis=1)[:, :1000].astype(np.float32)
    if v.shape[1] < 1000:
        v = np.pad(v, ((0, 0), (0, 1000 - v.shape[1])))
    X.append(np.clip(np.nan_to_num(v - np.median(v, 1, keepdims=True)), -10, 10))
X = np.stack(X); np.save(f"{OUT}/X.npy", X)
print("saved", X.shape)
