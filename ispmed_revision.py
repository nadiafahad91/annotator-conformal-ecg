# Revision, ISP-MED clean design (plan: plans/revision_plan.md). Usage: python ispmed_revision.py STAGE
#   STAGE = main | labels | heads | panel | calsize | special
import os, sys, ast, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ac_revision_lib import evaluate, summarise, paired
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(HERE, "..", "work")))
exec(open(os.path.join(HERE, "ispmed_conformal.py")).read().split("out = []")[0])  # M, docs, L, E (frozen PTB-XL embedding)
OUT = f"{W}/revision"; os.makedirs(OUT, exist_ok=True)
STAGE = sys.argv[1] if len(sys.argv) > 1 else "main"
N = len(M); rng = np.random.default_rng(2026); TR = np.zeros(N, bool); TR[rng.choice(N, int(round(0.3 * N)), replace=False)] = True
POOL = np.where(~TR)[0]; TRI = np.where(TR)[0]
UNI = M.unified_decision.apply(ast.literal_eval)
AX = lambda c: c.startswith("AX") or c in ("LAD", "RAD")
RH_SET = {"SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "SVTAC", "PSVT", "SVARR", "BIGU", "TRIGU", "PACE", "NODRH", "ATRRH"}
RH = lambda c: c in RH_SET
CL = ['AXNOR', 'SR', 'CRBBB', 'AXVER', 'LAD', 'AXHOR', 'SBRAD', 'AFIB', 'SARRH', 'STACH', 'PVC', 'CLBBB', 'INVT', 'LAFB', 'QWAVE', '1AVB', 'TACHO', 'IRBBB', 'LVH']

def bin_labels(c, mode="pos"):
    """mode pos: uncertain '?' counts as positive (paper); neg: as negative; drop: label missing"""
    Y = np.full((N, 7), -1)
    for j, d in enumerate(docs):
        for i, l in enumerate(L[d]):
            if not len(l): continue
            sure, unc = c in l, (c + "?") in l
            if sure: Y[i, j] = 1
            elif unc: Y[i, j] = {"pos": 1, "neg": 0, "drop": -1}[mode]
            else: Y[i, j] = 0
    adj = np.array([int(c in u or c + "?" in u) if len(u) else -1 for u in UNI])
    return Y, adj

def mc_labels(mem, mode="pos"):
    raw = np.full((N, 7), None, dtype=object)
    for j, d in enumerate(docs):
        for i, l in enumerate(L[d]):
            if not len(l): continue
            cs = sorted({x.rstrip("?") for x in l if mem(x.rstrip("?")) and (mode == "pos" or not x.endswith("?"))})
            if mode == "drop" and any(mem(x.rstrip("?")) and x.endswith("?") for x in l): continue
            if len(cs) == 1: raw[i, j] = cs[0]
    from collections import Counter
    cnt = Counter(v for v in raw.ravel() if v is not None); keep = {c for c, n in cnt.items() if n >= 30}
    cls = sorted({(v if v in keep else "other") for v in raw.ravel() if v is not None}); idx = {c: k for k, c in enumerate(cls)}
    Y = np.full((N, 7), -1)
    for i in range(N):
        for j in range(7):
            if raw[i, j] is not None: Y[i, j] = idx[raw[i, j] if raw[i, j] in keep else "other"]
    adj = np.full(N, -1)
    for i, u in enumerate(UNI):
        cs = sorted({x.rstrip("?") for x in u if mem(x.rstrip("?"))})
        if len(cs) == 1: adj[i] = idx.get(cs[0] if cs[0] in keep else "other", -1)
    return Y, adj, cls

def fit_bin(Xf, Yf, head="lr"):
    """soft-label training: every annotator label is one sample"""
    ii, jj = np.where(Yf >= 0); X2, y2 = Xf[ii], Yf[ii, jj]; w = 1.0 / (Yf >= 0).sum(1)[ii]  # each record weighs 1
    if head == "mlp": return MLPClassifier((64,), alpha=1e-2, max_iter=300, early_stopping=True, random_state=0).fit(X2, y2)
    m = LogisticRegression(C=0.1, max_iter=3000) if head == "lr" else HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    return m.fit(X2, y2, sample_weight=w)

def proba(m, X, K):
    p = np.zeros((len(X), K)); p[:, m.classes_.astype(int)] = m.predict_proba(X); return p

def build(task, mode="pos", head="lr", score="lac"):
    if task in ("axis", "rhythm"):
        Y, adj, cls = mc_labels(AX if task == "axis" else RH, mode); K = len(cls)
    else:
        Y, adj = bin_labels(task, mode); K = 2; cls = ["neg", "pos"]
    m = fit_bin(E[TRI], Y[TRI], head); P = proba(m, E[POOL], K)
    # annotator-specific heads (C3): fitted on each annotator's training labels; pooled model where impossible
    Pa = np.repeat(P[:, None, :], 7, 1)
    if head == "lr":
        for a in range(7):
            ii = TRI[Y[TRI, a] >= 0]; ya = Y[ii, a]
            if len(np.unique(ya)) >= 2 and min(np.bincount(ya)[np.unique(ya)]) >= 5:
                ma = LogisticRegression(C=0.1, max_iter=3000).fit(E[ii], ya); Pa[:, a, :] = proba(ma, E[POOL], K)
    if score == "lac":
        Sc = 1 - P; Sa = 1 - Pa
    else:  # deterministic APS: mass of labels at least as probable as y
        Sc = np.array([[p[p >= p[y]].sum() for y in range(K)] for p in P]); Sa = None
    return Sc, Y[POOL], adj[POOL], Sa, P, cls

def aurocs(P, Y, adj, K):
    out = {}
    if K == 2:
        for a in range(7):
            m = Y[:, a] >= 0
            if m.sum() > 20 and len(np.unique(Y[m, a])) == 2: out[f"auc_a{a}"] = roc_auc_score(Y[m, a], P[m, 1])
        m = adj >= 0
        if len(np.unique(adj[m])) == 2: out["auc_adj"] = roc_auc_score(adj[m], P[m, 1])
    else:
        m = adj >= 0; cl = [k for k in range(K) if (adj[m] == k).sum() >= 5 and (adj[m] != k).sum() >= 5]
        out["auc_adj_macro"] = np.mean([roc_auc_score(adj[m] == k, P[m, k]) for k in cl])
    return out

TASKS = ["axis", "rhythm"] + CL
NAME = lambda t: f"ISP {t}" if t in ("axis", "rhythm") else f"ISP bin {t}"
t0 = time.time()
if STAGE == "main":
    Rs, info = [], []
    for t in TASKS:
        Sc, Y, adj, Sa, P, cls = build(t)
        R = evaluate(Sc, Y, M.ID.values[POOL], NAME(t), adj=adj, Sa=Sa); Rs.append(R)
        info.append(dict(task=NAME(t), n_pool=len(POOL), n_train=len(TRI), K=len(cls), classes=",".join(cls), labels_pool=int((Y >= 0).sum()),
                         pos_rate=float((Y[Y >= 0] == 1).mean()) if len(cls) == 2 else np.nan, **aurocs(P, Y, adj, len(cls))))
        print(NAME(t), f"{time.time() - t0:.0f}s", flush=True)
    R = pd.concat(Rs, ignore_index=True); R.to_csv(f"{OUT}/isp_main_raw.tsv.gz", sep="\t", index=False)
    summarise(R).to_csv(f"{OUT}/isp_main_summary.tsv", sep="\t", index=False); paired(R).to_csv(f"{OUT}/isp_main_paired.tsv", sep="\t", index=False)
    pd.DataFrame(info).to_csv(f"{OUT}/isp_task_info.tsv", sep="\t", index=False)
    # APS score for the multiclass tasks (S9)
    Ra = [evaluate(build(t, score="aps")[0], build(t)[1], M.ID.values[POOL], NAME(t) + " APS", adj=build(t)[2], methods=("C1", "C2", "KR")) for t in ("axis", "rhythm")]
    summarise(pd.concat(Ra)).to_csv(f"{OUT}/isp_aps_summary.tsv", sep="\t", index=False)
elif STAGE == "labels":  # S1, S2 uncertain findings
    Rs = []
    for mode in ("neg", "drop"):
        for t in TASKS:
            Sc, Y, adj, Sa, P, cls = build(t, mode=mode)
            Rs.append(evaluate(Sc, Y, M.ID.values[POOL], f"{NAME(t)} [{mode}]", alphas=(0.1,), methods=("C1", "C2"), nsplit=100))
        print(mode, f"{time.time() - t0:.0f}s", flush=True)
    summarise(pd.concat(Rs)).to_csv(f"{OUT}/isp_labels_summary.tsv", sep="\t", index=False)
elif STAGE == "heads":  # S8 other classifiers
    Rs, info = [], []
    for head in ("mlp", "hgb"):
        for t in TASKS:
            Sc, Y, adj, Sa, P, cls = build(t, head=head)
            Rs.append(evaluate(Sc, Y, M.ID.values[POOL], f"{NAME(t)} [{head}]", alphas=(0.1,), methods=("C1", "C2"), nsplit=100))
            info.append(dict(task=NAME(t), head=head, **aurocs(P, Y, adj, len(cls))))
        print(head, f"{time.time() - t0:.0f}s", flush=True)
    summarise(pd.concat(Rs)).to_csv(f"{OUT}/isp_heads_summary.tsv", sep="\t", index=False); pd.DataFrame(info).to_csv(f"{OUT}/isp_heads_auroc.tsv", sep="\t", index=False)
elif STAGE == "panel":  # S5 panel size
    rs = np.random.default_rng(7); Rs = []
    for t in TASKS:
        Sc, Y, adj, Sa, P, cls = build(t)
        for k in (3, 5):
            for r in range(100):
                sub = np.sort(rs.choice(7, k, replace=False)); Ys = Y[:, sub]
                if ((Ys >= 0).sum(1) > 0).sum() < 200: continue
                R = evaluate(Sc, Ys, M.ID.values[POOL], NAME(t), alphas=(0.1,), methods=("C1", "C2"), nsplit=10, seed=r)
                R["panel"] = k; R["subset"] = r; Rs.append(R)
        print(t, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.concat(Rs); R.to_csv(f"{OUT}/isp_panel_raw.tsv.gz", sep="\t", index=False)
elif STAGE == "calsize":  # S6
    Rs = []
    for t in TASKS:
        Sc, Y, adj, Sa, P, cls = build(t)
        for fr in (0.25, 0.5):
            R = evaluate(Sc, Y, M.ID.values[POOL], NAME(t), alphas=(0.1,), methods=("C1", "C2", "KR"), nsplit=100, cal_frac=fr); R["cal_frac"] = fr; Rs.append(R)
        print(t, f"{time.time() - t0:.0f}s", flush=True)
    R = pd.concat(Rs); R.to_csv(f"{OUT}/isp_calsize_raw.tsv.gz", sep="\t", index=False)
elif STAGE == "special":  # S7 reader specialisation by age
    age = M.age.values[POOL].astype(float); med = np.nanmedian(age); young = age < med
    keep = np.zeros((len(POOL), 7), bool); keep[:, :4] = young[:, None]; keep[:, 4:] = ~young[:, None]
    Rs = []
    for t in TASKS:
        Sc, Y, adj, Sa, P, cls = build(t)
        Rs.append(evaluate(Sc, Y, M.ID.values[POOL], NAME(t), alphas=(0.1,), methods=("C1", "C2"), nsplit=100, cal_keep=keep))
    summarise(pd.concat(Rs)).to_csv(f"{OUT}/isp_special_summary.tsv", sep="\t", index=False)
print("done", STAGE, f"{time.time() - t0:.0f}s")
