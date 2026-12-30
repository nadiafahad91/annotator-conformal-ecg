# Plan: ispmed_conformal_plan.md
import os, ast, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from collections import Counter
from sklearn.linear_model import LogisticRegression
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work"))); D = f"{W}/.cache/mxecg/x/ecg_dataset"
M = pd.read_csv(f"{D}/map_file.csv", sep=";"); docs = [f"doctor{i}" for i in range(1, 8)]
L = {d: M[d].apply(ast.literal_eval) for d in docs}
X = np.load(f"{W}/ispmed_out/X.npy")
class Block(nn.Module):
    def __init__(s, ci, co, st):
        super().__init__(); s.c1 = nn.Conv1d(ci, co, 7, st, 3); s.b1 = nn.BatchNorm1d(co); s.c2 = nn.Conv1d(co, co, 7, 1, 3); s.b2 = nn.BatchNorm1d(co)
        s.sk = nn.Conv1d(ci, co, 1, st) if (st > 1 or ci != co) else nn.Identity()
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))
class Net(nn.Module):
    def __init__(s, k):
        super().__init__(); s.f = nn.Sequential(nn.Conv1d(12, 64, 15, 2, 7), nn.BatchNorm1d(64), nn.ReLU(), Block(64, 64, 2), Block(64, 128, 2), Block(128, 128, 2), Block(128, 128, 2))
        s.h = nn.Linear(128, k)
net = Net(17); net.load_state_dict(torch.load(f"{W}/ecg_lf_out/net.pt")); net.eval()
with torch.no_grad(): E = np.concatenate([net.f(torch.from_numpy(X[b:b + 256])).mean(-1).numpy() for b in range(0, len(X), 256)])
E = (E - E.mean(0)) / (E.std(0) + 1e-6)
fold = np.random.default_rng(0).integers(0, 5, len(M))

def task_labels(is_member):
    raw = np.full((len(M), 7), None, dtype=object)
    for j, d in enumerate(docs):
        for i, l in enumerate(L[d]):
            if len(l) == 0: continue
            cs = sorted({c.rstrip("?") for c in l if is_member(c.rstrip("?"))})
            if len(cs) == 1: raw[i, j] = cs[0]
    cnt = Counter(v for v in raw.ravel() if v is not None)
    keep = {c for c, n in cnt.items() if n >= 30}
    lab = np.vectorize(lambda v: None if v is None else (v if v in keep else "other"), otypes=[object])(raw)
    classes = sorted({v for v in lab.ravel() if v is not None}); idx = {c: k for k, c in enumerate(classes)}
    Y = np.full((len(M), 7), -1);
    for i in range(len(M)):
        for j in range(7):
            if lab[i, j] is not None: Y[i, j] = idx[lab[i, j]]
    return Y, classes

def qhat(scores, alpha=0.1):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]

def run(Y, classes, name, alpha=0.1):
    K = len(classes); P = np.zeros((len(M), K))
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        ii, jj = np.where(Y[tr] >= 0); m = LogisticRegression(C=0.1, max_iter=3000).fit(E[tr][ii], Y[tr][ii, jj])
        pr = np.zeros((len(te), K)); pr[:, m.classes_] = m.predict_proba(E[te]); P[te] = pr
    nd = (Y >= 0).sum(1); maj = np.full(len(M), -1)
    for i in range(len(M)):
        if nd[i] >= 3:
            c = Counter(Y[i][Y[i] >= 0]); top, n = c.most_common(1)[0]
            if n > nd[i] / 2: maj[i] = top
    rng = np.random.default_rng(42); res = []
    for s in range(100):
        cal = np.zeros(len(M), bool)
        for f in range(5):
            te = np.where(fold == f)[0]; cal[rng.choice(te, len(te) // 2, replace=False)] = True
        ev = ~cal & (nd > 0)
        t0 = qhat(1 - P[cal & (maj >= 0), maj[cal & (maj >= 0)]], alpha)
        ci, cj = np.where((Y >= 0) & cal[:, None]); t1 = qhat(1 - P[ci, Y[ci, cj]], alpha)
        tds = [qhat(1 - P[ci[cj == d], Y[ci[cj == d], d]], alpha) for d in range(7) if (cj == d).sum() > 0]; t2 = max(tds)
        for nm, t in [("C0 majority", t0), ("C1 pooled annotators", t1), ("C2 per-doctor max", t2)]:
            S = (1 - P) <= t; ei, ej = np.where((Y >= 0) & ev[:, None]); cov = S[ei, Y[ei, ej]]
            per = {docs[d]: cov[ej == d].mean() for d in range(7) if (ej == d).sum() > 0}
            res.append(dict(task=name, split=s, method=nm, marginal_cov=cov.mean(), worst_doc_cov=min(per.values()), mean_set=S[ev].sum(1).mean(), **per))
    R = pd.DataFrame(res); A = R.drop(columns="split").groupby(["task", "method"]).mean().reset_index()
    return A, classes

out = []
Ya, ca = task_labels(lambda c: c.startswith("AX") or c in ("LAD", "RAD")); Aa, _ = run(Ya, ca, "axis"); out.append(Aa); print("axis classes", ca)
RH = {"SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "SVTAC", "PSVT", "SVARR", "BIGU", "TRIGU", "PACE", "NODRH", "ATRRH"}
Yr, cr = task_labels(lambda c: c in RH); Ar, _ = run(Yr, cr, "rhythm"); out.append(Ar); print("rhythm classes", cr)
A = pd.concat(out); A.to_csv(f"{W}/ispmed_conformal.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); print(A.round(3).to_string(index=False))
ax = Aa.set_index("method")
c1 = ax.loc["C0 majority", "worst_doc_cov"] < 0.87 and ax.loc["C1 pooled annotators", "worst_doc_cov"] < 0.87
c2 = ax.loc["C2 per-doctor max", "worst_doc_cov"] >= 0.89 and ax.loc["C2 per-doctor max", "mean_set"] <= 1.25 * ax.loc["C1 pooled annotators", "mean_set"]
print(f"criterion1 problem exists: {c1} | criterion2 method works: {c2}")
print("DECISION:", "PURSUE" if (c1 and c2) else "DROP")
