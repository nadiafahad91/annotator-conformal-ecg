# VTaC patient-context headroom test. Plan: vtac_headroom_plan.md (fixed before training).
# Deviation from plan, decided before training: the "5 seeds" of M_single are the 5 record-level fold models
# of the training split (each early-stopped on val), so that training events get out-of-fold logits from the
# same model family that scores val and test; the context uses the other events' logits only (mean, max),
# because embedding spaces of different models are not comparable.
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work"))); V = f"{W}/.cache/vtac"; AW = f"{V}/aw"; OUT = f"{W}/vtac_out"; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count())
E = pd.read_csv(f"{V}/event_labels.csv"); S = pd.read_csv(f"{V}/benchmark_data_split.csv")
E = E.merge(S[["event", "split"]], on="event"); E["y"] = E.decision.astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)
FS, ON, PRE, POST = 250, 300, 10, 5
L = (PRE + POST) * FS

def read_wfdb(base):
    lines = [l for l in open(base + ".hea").read().strip().splitlines() if l and not l.startswith("#")]
    n, fs, ns = int(lines[0].split()[1]), float(lines[0].split()[2]), int(lines[0].split()[3])
    gains, bases, names = [], [], []
    for l in lines[1:1 + n]:
        p = l.split(); g = p[2].split("/")[0]
        if "(" in g:
            gv, bv = g.split("("); bv = float(bv.rstrip(")"))
        else:
            gv, bv = g, float(p[4]) if len(p) > 4 else 0.0
        gains.append(float(gv) or 200.0); bases.append(bv); names.append(p[8] if len(p) > 8 else f"s{len(names)}")
    raw = np.fromfile(base + ".dat", dtype="<i2")
    raw = raw[: (len(raw) // n) * n].reshape(-1, n).astype(np.float32)
    raw[raw == -32768] = np.nan
    return (raw - np.array(bases)) / np.array(gains), names, fs

def event_array(rec, ev):
    sig, names, fs = read_wfdb(f"{AW}/{rec}/{ev}")
    a, b = int((ON - PRE) * fs), int((ON + POST) * fs)
    seg = sig[a:b]
    up = [nm.upper() for nm in names]
    ecg = [i for i, nm in enumerate(up) if nm not in ("PLETH", "ABP", "RESP", "PPG", "ART")]
    def ch(i):
        x = seg[:, i].copy() if i is not None else np.zeros(len(seg), np.float32)
        if i is not None:
            med = np.nanmedian(x); iqr = np.nanpercentile(x, 75) - np.nanpercentile(x, 25)
            x = np.clip((x - med) / (iqr if iqr > 1e-6 else 1.0), -20, 20)
        return np.nan_to_num(x)
    pl = up.index("PLETH") if "PLETH" in up else None
    ab = next((up.index(k) for k in ("ABP", "ART") if k in up), None)
    chans = [ch(ecg[0] if len(ecg) > 0 else None), ch(ecg[1] if len(ecg) > 1 else None), ch(pl), ch(ab),
             np.full(len(seg), float(pl is not None)), np.full(len(seg), float(ab is not None))]
    x = np.stack(chans).astype(np.float32)
    if x.shape[1] < L:
        x = np.pad(x, ((0, 0), (0, L - x.shape[1])))
    return x[:, :L]

cache = f"{V}/X_events.npy"
if os.path.exists(cache):
    X = np.load(cache)
else:
    X = np.stack([event_array(r, e) for r, e in zip(E.record, E.event)]); np.save(cache, X)
print("X", X.shape, flush=True)
Y = E.y.values.astype(np.float32)

class Block(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 7, stride, 3); self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 7, 1, 3); self.b2 = nn.BatchNorm1d(c)
        self.sk = nn.Conv1d(c, c, 1, stride) if stride > 1 else nn.Identity()
    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sk(x))
class Net(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(6, c, 15, 2, 7), nn.BatchNorm1d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(c, 2) for _ in range(4)])
        self.head = nn.Linear(c, 1); self.drop = nn.Dropout(0.3)
    def forward(self, x):
        return self.head(self.drop(self.blocks(self.stem(x)).mean(-1))).squeeze(-1)

def predict(net, idx):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(idx), 256):
            out.append(net(torch.from_numpy(X[idx[b:b + 256]])).numpy())
    return np.concatenate(out)

def train(tr, va, seed, max_ep=30, pat=5):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    pw = torch.tensor((Y[tr] == 0).sum() / (Y[tr] == 1).sum())
    best, state, bad = -1, None, 0
    for ep in range(max_ep):
        net.train(); perm = rng.permutation(tr)
        for b in range(0, len(perm), 64):
            ib = perm[b:b + 64]
            xb = torch.from_numpy(X[ib]); shift = int(rng.integers(-125, 126)); xb = torch.roll(xb, shift, -1)
            loss = F.binary_cross_entropy_with_logits(net(xb), torch.from_numpy(Y[ib]), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        sc = roc_auc_score(Y[va], predict(net, va))
        if sc > best: best, bad, state = sc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= pat: break
    net.load_state_dict(state); return net, best, ep + 1

tr_all = np.where(E.split == "train")[0]; va = np.where(E.split == "val")[0]; te = np.where(E.split == "test")[0]
logit = np.full(len(E), np.nan); evalpred = np.zeros(len(E)); log = []
for k, (a, b) in enumerate(GroupKFold(5).split(tr_all, groups=E.record.values[tr_all])):
    f = f"{OUT}/fold{k}.npy"
    if os.path.exists(f):
        r = np.load(f, allow_pickle=True).item()
    else:
        t0 = time.time(); net, vb, eps = train(tr_all[a], va, 100 + k)
        r = {"oof_idx": tr_all[b], "oof": predict(net, tr_all[b]), "evalidx": np.r_[va, te], "eval": predict(net, np.r_[va, te]),
             "val_auc": vb, "epochs": eps, "min": round((time.time() - t0) / 60, 1)}
        np.save(f, r, allow_pickle=True)
    logit[r["oof_idx"]] = r["oof"]; evalpred[r["evalidx"]] += r["eval"] / 5
    log.append({k2: r[k2] for k2 in ("val_auc", "epochs", "min")}); print("fold", k, log[-1], flush=True)
logit[np.r_[va, te]] = evalpred[np.r_[va, te]]
E["logit"] = logit
# context features from the patient's other events (waveform-derived logits only; labels never used)
g = E.groupby("record").logit
E["n_other"] = g.transform("size") - 1
E["ctx_mean"] = np.where(E.n_other > 0, (g.transform("sum") - E.logit) / E.n_other.clip(lower=1), 0.0)
def others_max(s):
    v = s.values; out = np.zeros(len(v))
    for i in range(len(v)):
        o = np.delete(v, i); out[i] = o.max() if len(o) else 0.0
    return pd.Series(out, index=s.index)
E["ctx_max"] = g.transform(others_max)
E["none"] = (E.n_other == 0).astype(float)
E["y_ctx_oracle"] = np.where(E.n_other > 0, (E.groupby("record").y.transform("sum") - E.y) / E.n_other.clip(lower=1), np.nan)
FEAT = ["logit", "ctx_mean", "ctx_max", "n_other", "none"]
lr = LogisticRegression(C=1.0, max_iter=2000).fit(E.loc[tr_all, FEAT], Y[tr_all])
lr1 = LogisticRegression(C=1.0, max_iter=2000).fit(E.loc[tr_all, ["logit"]], Y[tr_all])
E["p_context"] = lr.predict_proba(E[FEAT])[:, 1]; E["p_single"] = lr1.predict_proba(E[["logit"]])[:, 1]
E.to_csv(f"{OUT}/event_predictions.csv", index=False)

def boot(idx, B=2000, seed=0):
    d = E.iloc[idx]; recs = d.record.unique(); rng = np.random.default_rng(seed); out = []
    byrec = {r: np.where(d.record.values == r)[0] for r in recs}
    for _ in range(B):
        pick = np.concatenate([byrec[r] for r in rng.choice(recs, len(recs))])
        yy = d.y.values[pick]
        if yy.min() == yy.max(): continue
        out.append(roc_auc_score(yy, d.p_context.values[pick]) - roc_auc_score(yy, d.p_single.values[pick]))
    return np.percentile(out, [2.5, 97.5])
rows = []
for name, idx in [("test (primary)", te), ("val", va), ("test, records with other events", te[E.n_other.values[te] > 0])]:
    d = E.iloc[idx]; ci = boot(idx)
    rows.append({"set": name, "n_events": len(d), "n_true": int(d.y.sum()), "auroc_single": roc_auc_score(d.y, d.p_single),
                 "auroc_context": roc_auc_score(d.y, d.p_context), "diff": roc_auc_score(d.y, d.p_context) - roc_auc_score(d.y, d.p_single),
                 "CI_low": ci[0], "CI_high": ci[1],
                 "auroc_label_oracle_(not_deployable)": roc_auc_score(d.y[d.n_other > 0], d.y_ctx_oracle[d.n_other > 0]) if (d.n_other > 0).sum() > 10 else np.nan})
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/headroom_results.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string(index=False))
print("context model coefficients:", dict(zip(FEAT, lr.coef_[0].round(3))))
print("DECISION:", "PURSUE" if res.iloc[0].CI_low > 0 else "DROP")
