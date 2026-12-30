# Confirmatory analysis. Plan: annotator_conformal_confirmatory_plan.md (fixed before running).
import os, ast, numpy as np, pandas as pd, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work")))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ispmed_conformal.py")).read().split("out = []")[0])  # M, docs, L, E, fold, task_labels, qhat

def qh(s, a):
    n = len(s); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else np.sort(s)[k - 1]

def eval_task(P, Y, grp, name, alphas=(0.05, 0.1, 0.2), nsplit=200):
    A = Y.shape[1]; nd = (Y >= 0).sum(1); maj = np.full(len(Y), -1)
    for i in np.where(nd >= 2)[0]:
        top, n = Counter(Y[i][Y[i] >= 0]).most_common(1)[0]
        if n > nd[i] / 2: maj[i] = top
    ug = np.unique(grp); rng = np.random.default_rng(42); rows = []
    for s in range(nsplit):
        cg = set(rng.choice(ug, len(ug) // 2, replace=False)); cal = np.array([g in cg for g in grp])
        ev = ~cal & (nd > 0); ci, cj = np.where((Y >= 0) & cal[:, None]); ei, ej = np.where((Y >= 0) & ev[:, None])
        Sc = 1 - P[ci, Y[ci, cj]]
        def measure(t):
            S = (1 - P) <= t; cov = S[ei, Y[ei, ej]]
            per = {a: cov[ej == a].mean() for a in range(A) if (ej == a).sum() > 0}
            return per, S[ev].sum(1).mean()
        for al in alphas:
            incl = [a for a in range(A) if (cj == a).sum() >= int(np.ceil(1 / al))]
            th = {"C0": qh(1 - P[cal & (maj >= 0), maj[cal & (maj >= 0)]], al), "C1": qh(Sc, al),
                  "C2": max(qh(Sc[cj == a], al) for a in incl)}
            for m_, t in th.items():
                per, sz = measure(t); w = min(per[a] for a in incl if a in per)
                rows.append(dict(task=name, alpha=al, split=s, method=m_, worst=w, size=sz, n_incl=len(incl), **{f"a{a}": v for a, v in per.items()}))
            for ao in np.round(np.arange(0.01, al + 1e-9, 0.005), 3):
                per, sz = measure(qh(Sc, ao)); w = min(per[a] for a in incl if a in per)
                rows.append(dict(task=name, alpha=al, split=s, method=f"oracle_{ao}", worst=w, size=sz))
    return pd.DataFrame(rows)

def wlog(Xf, t, C=0.1):
    X2 = np.r_[Xf, Xf]; y2 = np.r_[np.ones(len(Xf)), np.zeros(len(Xf))]; w2 = np.r_[t, 1 - t]; k = w2 > 1e-9
    return LogisticRegression(C=C, max_iter=3000).fit(X2[k], y2[k], sample_weight=w2[k])


def known_reader(P, Y, grp, name, al=0.1, nsplit=200):
    A=Y.shape[1]; nd=(Y>=0).sum(1); ug=np.unique(grp); rng=np.random.default_rng(42); rows=[]
    for s in range(nsplit):
        cg=set(rng.choice(ug,len(ug)//2,replace=False)); cal=np.array([g in cg for g in grp]); ev=~cal&(nd>0)
        ci,cj=np.where((Y>=0)&cal[:,None]); Sc=1-P[ci,Y[ci,cj]]
        incl=[a for a in range(A) if (cj==a).sum()>=int(np.ceil(1/al))]
        ta={a:qh(Sc[cj==a],al) for a in incl}; t2=max(ta.values())
        for a in incl:
            idx=np.where(ev&(Y[:,a]>=0))[0]
            if len(idx)==0: continue
            y=Y[idx,a]
            for m_,t in [("C2",t2),("known reader",ta[a])]:
                S=(1-P[idx])<=t; rows.append(dict(task=name,split=s,annotator=a,method=m_,cov=S[np.arange(len(idx)),y].mean(),size=S.sum(1).mean()))
    return pd.DataFrame(rows)
results = []
grp_isp = M.ID.values
# ISP-MED multiclass (exploratory tasks, reported again)
for nm, mem in [("ISP axis", lambda c: c.startswith("AX") or c in ("LAD", "RAD")),
                ("ISP rhythm", lambda c: c in {"SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "SVTAC", "PSVT", "SVARR", "BIGU", "TRIGU", "PACE", "NODRH", "ATRRH"})]:
    Y, cls = task_labels(mem); K = len(cls); P = np.zeros((len(M), K))
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]; ii, jj = np.where(Y[tr] >= 0)
        m = LogisticRegression(C=0.1, max_iter=3000).fit(E[tr][ii], Y[tr][ii, jj]); pr = np.zeros((len(te), K)); pr[:, m.classes_] = m.predict_proba(E[te]); P[te] = pr
    results.append(known_reader(P, Y, grp_isp, nm)); print(nm, "done", flush=True)
# ISP-MED 19 binary tasks
CL = ['AXNOR', 'SR', 'CRBBB', 'AXVER', 'LAD', 'AXHOR', 'SBRAD', 'AFIB', 'SARRH', 'STACH', 'PVC', 'CLBBB', 'INVT', 'LAFB', 'QWAVE', '1AVB', 'TACHO', 'IRBBB', 'LVH']
for c in CL:
    Y = np.full((len(M), 7), -1)
    for j, d in enumerate(docs):
        for i, l in enumerate(L[d]):
            if len(l): Y[i, j] = int(c in l or c + "?" in l)
    frac = np.array([Y[i][Y[i] >= 0].mean() if (Y[i] >= 0).any() else 0 for i in range(len(M))]); p1 = np.zeros(len(M))
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]; p1[te] = wlog(E[tr], frac[tr]).predict_proba(E[te])[:, 1]
    results.append(known_reader(np.c_[1 - p1, p1], Y, grp_isp, f"ISP bin {c}"))
print("ISP binary done", flush=True)
# VTaC
VA = pd.read_csv(f"{W}/.cache/vtac/event_label_per_annotator.csv"); VA = VA[(VA.is_adjudication.astype(str).str.upper() != "TRUE") & VA.decision.isin(["TRUE", "FALSE"])]
EP = pd.read_csv(f"{W}/vtac_out/event_predictions.csv"); ev_idx = {e: k for k, e in enumerate(EP.event)}
ann = sorted(VA.annotator.unique()); aidx = {a: k for k, a in enumerate(ann)}; Yv = np.full((len(EP), len(ann)), -1)
for r in VA.itertuples():
    if r.event in ev_idx: Yv[ev_idx[r.event], aidx[r.annotator]] = int(r.decision == "TRUE")
pv = EP.p_single.values; results.append(known_reader(np.c_[1 - pv, pv], Yv, EP.record.values, "VTaC true alarm"))
print("VTaC done; annotators", ann, flush=True)


R=pd.concat(results,ignore_index=True)
G=R.groupby(["task","method","annotator"])[["cov","size"]].mean().reset_index()
T=G.groupby(["task","method"]).agg(worst_cov=("cov","min"),mean_size=("size","mean")).reset_index()
p=T.pivot(index="task",columns="method",values=["worst_cov","mean_size"])
p.columns=[f"{a}_{b}" for a,b in p.columns]; p["size_reduction_%"]=100*(1-p["mean_size_known reader"]/p["mean_size_C2"])
p.round(4).to_csv(f"{W}/known_reader.tsv",sep="\t"); print(p.round(3).to_string()); print("median size reduction %",round(p["size_reduction_%"].median(),1))
