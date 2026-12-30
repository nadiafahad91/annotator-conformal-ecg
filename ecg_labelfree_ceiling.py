# Ceiling check: label-free performance estimation for 12-lead ECG classifiers across sites.
# Plan: ecg_labelfree_plan.md (fixed before data loading). Deviation noted in the plan's spirit:
# ATC estimates accuracy, not F1, so ATC is reported for per-class accuracy as a secondary line;
# the primary F1/AUROC baseline is CBPE (expected metric from calibrated probabilities).
import os, glob, time, numpy as np, pandas as pd, scipy.io, scipy.signal, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score
from scipy.stats import spearmanr
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work"))); D = f"{W}/.cache/cinc21/training"; OUT = f"{W}/ecg_lf_out"; os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(os.cpu_count()); rng0 = np.random.default_rng(0)
EQ = {"59118001": "713427006", "63593006": "284470004", "17338001": "427172004"}
SITES = {"ptb-xl": "PTB-XL", "cpsc_2018": "CPSC", "cpsc_2018_extra": "CPSC-Extra", "georgia": "Georgia", "chapman_shaoxing": "Chapman", "ningbo": "Ningbo"}

def load_all():
    cache = f"{OUT}/arrays.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return z["X"], pd.DataFrame(z["meta"].tolist())
    X, meta = [], []
    for src in SITES:
        for h in sorted(glob.glob(f"{D}/{src}/*/*.hea")):
            m = h[:-4] + ".mat"
            if not (os.path.exists(m) and os.path.getsize(m) > 0): continue
            lines = open(h).read().splitlines(); fs = float(lines[0].split()[2])
            gb = [l.split()[2].split("/")[0] for l in lines[1:13]]
            gains = [float(g.split("(")[0]) or 1000.0 for g in gb]
            bases = [float(g.split("(")[1].rstrip(")")) if "(" in g else float(l.split()[4]) for g, l in zip(gb, lines[1:13])]
            dx = age = sex = None
            for l in lines:
                l = "#" + l.lstrip("#").strip() if l.startswith("#") else l
                if l.startswith("#Dx"): dx = [EQ.get(c.strip(), c.strip()) for c in l.split(":", 1)[1].split(",")]
                if l.startswith("#Age"):
                    try: age = float(l.split(":", 1)[1])
                    except ValueError: age = np.nan
                if l.startswith("#Sex"): sex = l.split(":", 1)[1].strip().lower()[:1]
            try: v = (scipy.io.loadmat(m)["val"].astype(np.float32) - np.array(bases, np.float32)[:, None]) / np.array(gains, np.float32)[:, None]
            except Exception: continue
            n10 = int(10 * fs)
            if v.shape[1] < n10: v = np.pad(v, ((0, 0), (0, n10 - v.shape[1])))
            v = scipy.signal.resample_poly(v[:, :n10], 100, int(fs), axis=1)[:, :1000].astype(np.float32)
            v = np.nan_to_num(v); v = np.clip((v - np.median(v, 1, keepdims=True)), -10, 10)
            X.append(v); meta.append(dict(site=SITES[src], rec=os.path.basename(h)[:-4], dx=dx or [], age=age, sex=sex))
    X = np.stack(X); np.savez(cache, X=X, meta=np.array(meta, dtype=object)); return X, pd.DataFrame(meta)

X, M = load_all(); print("X", X.shape, M.site.value_counts().to_dict(), flush=True)
targets = ["CPSC", "CPSC-Extra", "Georgia", "Chapman", "Ningbo"]
codes = pd.Series([c for d in M.dx for c in d]).value_counts().index
def npos(site, c): return sum(c in d for d in M.dx[M.site == site])
CL = [c for c in codes if npos("PTB-XL", c) >= 100 and sum(npos(t, c) >= 50 for t in targets) >= 3]
print("classes", CL, flush=True)
Y = np.array([[c in d for c in CL] for d in M.dx], np.float32)

src = np.where(M.site == "PTB-XL")[0]; perm = rng0.permutation(src); va = perm[: len(src) // 10]; tr = perm[len(src) // 10:]
LIMB, PREC = list(range(6)), list(range(6, 12))

class Block(nn.Module):
    def __init__(s, ci, co, st):
        super().__init__(); s.c1 = nn.Conv1d(ci, co, 7, st, 3); s.b1 = nn.BatchNorm1d(co); s.c2 = nn.Conv1d(co, co, 7, 1, 3); s.b2 = nn.BatchNorm1d(co)
        s.sk = nn.Conv1d(ci, co, 1, st) if (st > 1 or ci != co) else nn.Identity()
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))
class Net(nn.Module):
    def __init__(s, k):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(12, 64, 15, 2, 7), nn.BatchNorm1d(64), nn.ReLU(), Block(64, 64, 2), Block(64, 128, 2), Block(128, 128, 2), Block(128, 128, 2))
        s.h = nn.Linear(128, k)
    def forward(s, x): return s.h(s.f(x).mean(-1))
def mask(xb, rng):
    xb = xb.clone(); r = rng.random(len(xb))
    for i in np.where(r < 0.25)[0]: xb[i, PREC] = 0
    for i in np.where((r >= 0.25) & (r < 0.5))[0]: xb[i, LIMB] = 0
    return xb
def logits(net, idx, zero=None):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(idx), 512):
            xb = torch.from_numpy(X[idx[b:b + 512]])
            if zero is not None: xb[:, zero] = 0
            out.append(net(xb).numpy())
    return np.concatenate(out)
mp = f"{OUT}/net.pt"; net = Net(len(CL))
if os.path.exists(mp): net.load_state_dict(torch.load(mp))
else:
    rng = np.random.default_rng(1); torch.manual_seed(1); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    pw = torch.from_numpy(np.clip((1 - Y[tr].mean(0)) / Y[tr].mean(0), 1, 50)); best, bad, state = -1, 0, None
    for ep in range(25):
        t0 = time.time(); net.train(); p = rng.permutation(tr)
        for b in range(0, len(p), 64):
            ib = p[b:b + 64]; xb = mask(torch.from_numpy(X[ib]), rng)
            loss = F.binary_cross_entropy_with_logits(net(xb), torch.from_numpy(Y[ib]), pos_weight=pw); opt.zero_grad(); loss.backward(); opt.step()
        lv = logits(net, va); sc = np.mean([roc_auc_score(Y[va, k], lv[:, k]) for k in range(len(CL)) if 0 < Y[va, k].sum() < len(va)])
        print(f"epoch {ep} val macro AUROC {sc:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if sc > best: best, bad, state = sc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(state); torch.save(state, mp)

# per-class temperature and F1 threshold on source validation
lv = logits(net, va); T = np.ones(len(CL)); TH = np.zeros(len(CL))
for k in range(len(CL)):
    ts = np.linspace(0.3, 5, 95); nll = [F.binary_cross_entropy_with_logits(torch.tensor(lv[:, k] / t), torch.tensor(Y[va, k])).item() for t in ts]; T[k] = ts[int(np.argmin(nll))]
    pk = 1 / (1 + np.exp(-lv[:, k] / T[k])); cand = np.linspace(0.02, 0.98, 49)
    TH[k] = cand[int(np.argmax([f1_score(Y[va, k], pk >= c, zero_division=0) for c in cand]))]
sig = lambda z: 1 / (1 + np.exp(-z / T))
Pv = sig(lv)
# ATC thresholds (accuracy) per class on source val, confidence = max(p, 1-p) of thresholded prediction
atc_t = np.zeros(len(CL))
for k in range(len(CL)):
    conf = np.maximum(Pv[:, k], 1 - Pv[:, k]); acc = ((Pv[:, k] >= TH[k]) == Y[va, k]).mean(); atc_t[k] = np.quantile(conf, 1 - acc)

def cbpe_auc(p):
    o = np.argsort(p); ps = p[o]; neg = np.cumsum(1 - ps) - (1 - ps)  # sum of (1-p_j) over j ranked below i
    num = (ps * neg).sum(); den = p.sum() * (1 - p).sum() - (p * (1 - p)).sum()
    return num / den
def cbpe_f1(p, t):
    tp = p[p >= t].sum(); fp = (1 - p[p >= t]).sum(); fn = p[p < t].sum(); return 2 * tp / (2 * tp + fp + fn)

tgt = np.where(M.site.isin(targets))[0]
Pt = sig(logits(net, tgt)); Pl = sig(logits(net, tgt, zero=PREC)); Pp = sig(logits(net, tgt, zero=LIMB))
Mt = M.iloc[tgt].reset_index(drop=True); Yt = Y[tgt]
sets = []
for s in targets:
    base = (Mt.site == s).values; sets.append((s, base))
    sets += [(f"{s}|sex={g}", base & (Mt.sex == g).values) for g in ("m", "f")]
    sets += [(f"{s}|age<60", base & (Mt.age < 60).values), (f"{s}|age>=60", base & (Mt.age >= 60).values)]
rows = []
for name, sm in sets:
    for k, c in enumerate(CL):
        y = Yt[sm, k]; p = Pt[sm, k]
        if y.sum() < 20 or (1 - y).sum() < 20: continue
        conf = np.maximum(p, 1 - p)
        rows.append(dict(set=name, cls=c, n=int(sm.sum()), npos=int(y.sum()),
                         auc_true=roc_auc_score(y, p), auc_cbpe=cbpe_auc(p),
                         f1_true=f1_score(y, p >= TH[k], zero_division=0), f1_cbpe=cbpe_f1(p, TH[k]),
                         acc_true=((p >= TH[k]) == y).mean(), acc_atc=(conf > atc_t[k]).mean(), acc_ac=conf.mean(),
                         lead_disagree=np.abs(Pl[sm, k] - Pp[sm, k]).mean()))
R = pd.DataFrame(rows)
R["err_auc"] = R.auc_cbpe - R.auc_true; R["err_f1"] = R.f1_cbpe - R.f1_true
R.to_csv(f"{OUT}/ecg_labelfree_units.tsv", sep="\t", index=False)
mae_auc, mae_f1 = R.err_auc.abs().mean(), R.err_f1.abs().mean()
rho_auc = spearmanr(R.lead_disagree, R.err_auc).correlation; rho_f1 = spearmanr(R.lead_disagree, R.err_f1).correlation
summ = pd.DataFrame([
    dict(quantity="units (set x class)", value=len(R)),
    dict(quantity="MAE CBPE AUROC", value=mae_auc), dict(quantity="MAE CBPE F1", value=mae_f1),
    dict(quantity="MAE ATC accuracy (secondary)", value=(R.acc_atc - R.acc_true).abs().mean()),
    dict(quantity="MAE AC accuracy (secondary)", value=(R.acc_ac - R.acc_true).abs().mean()),
    dict(quantity="Spearman lead_disagree vs signed AUROC error", value=rho_auc),
    dict(quantity="Spearman lead_disagree vs signed F1 error", value=rho_f1),
    dict(quantity="Spearman lead_disagree vs true AUROC", value=spearmanr(R.lead_disagree, R.auc_true).correlation)])
summ.to_csv(f"{OUT}/ecg_labelfree_summary.tsv", sep="\t", index=False); print(summ.to_string(index=False))
c1 = mae_auc >= 0.03 or mae_f1 >= 0.05; c2 = max(abs(rho_auc), abs(rho_f1)) >= 0.3
print("criterion1 headroom", c1, "| criterion2 signal", c2); print("DECISION:", "PURSUE" if (c1 and c2) else "DROP")
print(R.groupby(R.set.str.split("|").str[0])[["auc_true", "auc_cbpe", "f1_true", "f1_cbpe"]].mean().round(3))
