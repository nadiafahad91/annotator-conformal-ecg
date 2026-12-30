import os, numpy as np, pandas as pd
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work")))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ispmed_conformal.py")).read().split("out = []")[0])
def base_probs(Y, idx_fit, idx_pred, K):
    ii, jj = np.where(Y[idx_fit] >= 0); m = LogisticRegression(C=0.1, max_iter=3000).fit(E[idx_fit][ii], Y[idx_fit][ii, jj])
    pr = np.full((len(idx_pred), K), 1e-6); pr[:, m.classes_] = m.predict_proba(E[idx_pred]); return pr / pr.sum(1, keepdims=True)
def feats(lp, d): oh = np.eye(7)[d]; return np.c_[lp, oh, (oh[:, :, None] * lp[:, None, :]).reshape(len(lp), -1)]
def evaluate(Y, name):
    K = Y.max() + 1; P = np.zeros((len(M), K)); PD = np.zeros((len(M), 7, K))
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]
        oof = np.zeros((len(tr), K)); inner = np.random.default_rng(1).integers(0, 5, len(tr))
        for g in range(5): oof[inner == g] = base_probs(Y, tr[inner != g], tr[inner == g], K)
        ii, jj = np.where(Y[tr] >= 0); lp = np.log(oof[ii])
        rc = LogisticRegression(C=1.0, max_iter=5000).fit(feats(lp, jj), Y[tr][ii, jj])
        pt = base_probs(Y, tr, te, K); P[te] = pt; lpt = np.log(pt)
        for d in range(7):
            q = np.full((len(te), K), 1e-9); q[:, rc.classes_] = rc.predict_proba(feats(lpt, np.full(len(te), d))); PD[te, d] = q / q.sum(1, keepdims=True)
    nd = (Y >= 0).sum(1); rng = np.random.default_rng(42); rows = []
    for s in range(100):
        cal = np.zeros(len(M), bool)
        for f in range(5):
            te = np.where(fold == f)[0]; cal[rng.choice(te, len(te) // 2, replace=False)] = True
        ev = ~cal & (nd > 0); ci, cj = np.where((Y >= 0) & cal[:, None]); ei, ej = np.where((Y >= 0) & ev[:, None])
        def score(S):
            cov = S[ei, Y[ei, ej]]; return min(cov[ej == d].mean() for d in range(7)), S[ev].sum(1).mean()
        for a in np.round(np.arange(0.02, 0.1001, 0.005), 3):
            w, sz = score((1 - P) <= qhat(1 - P[ci, Y[ci, cj]], a)); rows.append(dict(task=name, method="pooled", alpha=a, worst=w, size=sz))
        U = np.zeros(P.shape, bool)
        for d in range(7):
            sel = cj == d; U |= (1 - PD[:, d, :]) <= qhat(1 - PD[ci[sel], d, Y[ci[sel], d]], 0.1)
        w, sz = score(U); rows.append(dict(task=name, method="C3 union", alpha=0.1, worst=w, size=sz))
    R = pd.DataFrame(rows).groupby(["task", "method", "alpha"]).mean().reset_index()
    pool = R[R.method == "pooled"].sort_values("worst"); c3 = R[R.method == "C3 union"].iloc[0]
    ref = np.interp(c3.worst, pool.worst, pool["size"]); ratio = c3["size"] / ref
    print(name, f"C3 worst {c3.worst:.3f} size {c3['size']:.3f} | pooled size at same worst {ref:.3f} | ratio {ratio:.3f}")
    return R, ratio
Ya, _ = task_labels(lambda c: c.startswith("AX") or c in ("LAD", "RAD"))
RH = {"SR", "SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "SVTAC", "PSVT", "SVARR", "BIGU", "TRIGU", "PACE", "NODRH", "ATRRH"}
Yr, _ = task_labels(lambda c: c in RH)
Ra, ra = evaluate(Ya, "axis"); Rr, rr = evaluate(Yr, "rhythm")
pd.concat([Ra, Rr]).to_csv(f"{W}/ispmed_conformal_union.tsv", sep="\t", index=False)
print("DECISION:", "PURSUE" if (ra <= 0.90 and rr <= 1.0) else "DROP")
