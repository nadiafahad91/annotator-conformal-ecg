# Revision analysis library (plan: plans/revision_plan.md). Evaluates all calibration methods on the same splits.
import numpy as np, pandas as pd
from collections import Counter

def qh(s, a):
    """k-th smallest score, k = ceil((n+1)(1-a)); inf if k > n."""
    n = len(s); k = int(np.ceil((n + 1) * (1 - a) - 1e-12))
    return np.inf if (k > n or n == 0) else np.partition(s, k - 1)[k - 1]

def wqh(s, w, a, w_test):
    """weighted split-conformal quantile with test-point mass w_test placed at +inf"""
    o = np.argsort(s); s, w = s[o], w[o]; cw = np.cumsum(w) / (w.sum() + w_test)
    k = np.searchsorted(cw, 1 - a - 1e-12)
    return np.inf if k >= len(s) else s[k]

def majority(Y, min_readers=2):
    nd = (Y >= 0).sum(1); maj = np.full(len(Y), -1)
    for i in np.where(nd >= min_readers)[0]:
        top, n = Counter(Y[i][Y[i] >= 0]).most_common(1)[0]
        if n > nd[i] / 2: maj[i] = top
    return maj

def elig_min(al, rule):
    return int(np.ceil(1 / al - 1e-12)) - (1 if rule == "exact" else 0)

def evaluate(Sc, Y, grp, name, adj=None, Sa=None, alphas=(0.05, 0.1, 0.2), nsplit=200, seed=42, rule="exact",
             methods=("C0-maj", "C0-adj", "C1", "C1-tuned", "C1-w", "C2", "C2-relaxed", "C2-cls", "C3", "KR", "C1-one"),
             cal_frac=1.0, cal_keep=None, tune_grid_step=0.005):
    """Sc: (N,K) score matrix (lower = more plausible). Y: (N,A) labels, -1 missing. grp: (N,) split groups.
    adj: (N,) adjudicated label or -1. Sa: (N,A,K) annotator-specific scores for C3 (optional).
    cal_keep: optional (N,A) boolean mask of calibration labels to keep (reader-specialisation analysis)."""
    N, K = Sc.shape; A = Y.shape[1]; nd = (Y >= 0).sum(1); maj = majority(Y)
    ug = np.unique(grp); rng = np.random.default_rng(seed); rows = []
    gidx = {g: k for k, g in enumerate(ug)}; gi = np.array([gidx[g] for g in grp])
    for s in range(nsplit):
        perm = rng.permutation(len(ug)); cgs = np.zeros(len(ug), bool); cgs[perm[: len(ug) // 2]] = True
        cal = cgs[gi].copy()
        if cal_frac < 1:
            cg = np.where(cgs)[0]; keep = np.zeros(len(ug), bool); keep[rng.choice(cg, int(round(cal_frac * len(cg))), replace=False)] = True
            cal &= keep[gi]
        ev = ~cgs[gi] & (nd > 0)
        Lc = (Y >= 0) & cal[:, None]
        if cal_keep is not None: Lc &= cal_keep
        ci, cj = np.where(Lc); sc = Sc[ci, Y[ci, cj]]
        ei, ej = np.where((Y >= 0) & ev[:, None]); ey = Y[ei, ej]
        Sev = Sc[ev]; evpos = np.cumsum(ev) - 1
        # fit/tune halves of the calibration groups for C1-tuned; one rating per record for C1-one
        cgl = perm[: len(ug) // 2]; fitg = np.zeros(len(ug), bool); fitg[cgl[: len(cgl) // 2]] = True
        fit_l = fitg[gi[ci]]
        key = rng.random(len(ci)); o_ = np.lexsort((key, ci)); first = np.r_[True, ci[o_][1:] != ci[o_][:-1]]
        one = np.zeros(len(ci), bool); one[o_[first]] = True
        def per_cov(setmask):  # setmask: (n_ev, K) boolean for eval records
            cov = setmask[evpos[ei], ey]
            return cov
        for al in alphas:
            nmin = elig_min(al, rule)
            incl = [a for a in range(A) if (cj == a).sum() >= max(nmin, 1)]
            if not incl: continue
            ta = {a: qh(sc[cj == a], al) for a in incl}
            def stats(setmask, mname, extra=None):
                cov = per_cov(setmask); per = {}
                for a in range(A):
                    m = ej == a
                    if m.any(): per[f"cov{a}"] = cov[m].mean(); per[f"n{a}"] = int(m.sum())
                w = min(per[f"cov{a}"] for a in incl if f"cov{a}" in per)
                sz = setmask.sum(1)
                d = dict(task=name, alpha=al, split=s, method=mname, worst=w, size=sz.mean(), f_empty=(sz == 0).mean(),
                         f_single=(sz == 1).mean(), f_full=(sz == K).mean(), n_incl=len(incl), **per,
                         **{f"elig{a}": int(a in incl) for a in range(A)})
                for k in range(K):
                    mk = ey == k
                    d[f"clscov{k}"] = cov[mk].mean() if mk.any() else np.nan
                    # worst eligible annotator within class k
                    wk = [cov[mk & (ej == a)].mean() for a in incl if (mk & (ej == a)).sum() >= 5]
                    d[f"clsworst{k}"] = min(wk) if wk else np.nan
                if extra: d.update(extra)
                rows.append(d)
            T = {}
            if "C0-maj" in methods:
                m0 = cal & (maj >= 0); T["C0-maj"] = qh(Sc[m0, maj[m0]], al)
            if "C0-adj" in methods and adj is not None:
                m0 = cal & (adj >= 0); T["C0-adj"] = qh(Sc[m0, adj[m0]], al)
            if "C1" in methods: T["C1"] = qh(sc, al)
            if "C1-one" in methods: T["C1-one"] = qh(sc[one], al)
            if "C1-w" in methods:
                na = np.bincount(cj, minlength=A).astype(float); w = 1.0 / na[cj]
                T["C1-w"] = wqh(sc, w, al, w.max())
            if "C2" in methods: T["C2"] = max(ta.values())
            if "C2-relaxed" in methods and len(incl) >= 2: T["C2-relaxed"] = sorted(ta.values())[-2]
            if "C2-cls" in methods:  # amendment: per-annotator AND per-class thresholds (label-conditional), max over annotators
                yl = Y[ci, cj]; tk = np.full(K, np.inf)
                for k in range(K):
                    vals = [qh(sc[(cj == a) & (yl == k)], al) for a in incl if ((cj == a) & (yl == k)).sum() >= max(nmin, 1)]
                    if vals: tk[k] = max(vals)
                stats(Sev <= tk[None, :], "C2-cls")
            if "C1-tuned" in methods:
                tune_i = np.where(~fit_l)[0]; fit_i = np.where(fit_l)[0]; chosen = tune_grid_step
                for ap in np.round(np.arange(al, tune_grid_step - 1e-9, -tune_grid_step), 3):
                    t = qh(sc[fit_i], ap); okk = sc[tune_i] <= t
                    ws = [okk[cj[tune_i] == a].mean() for a in incl if (cj[tune_i] == a).sum() > 0]
                    if ws and min(ws) >= 1 - al: chosen = ap; break
                T["C1-tuned"] = qh(sc, chosen); tuned_ap = chosen
            for mname, t in T.items():
                stats(Sev <= t, mname, {"alpha_used": tuned_ap} if mname == "C1-tuned" else None)
            if "C3" in methods and Sa is not None:
                U = np.zeros_like(Sev, bool)
                for a in incl:
                    mm = cj == a; ta3 = qh(Sa[ci[mm], a, Y[ci[mm], a]], al); U |= Sa[ev, a, :] <= ta3
                stats(U, "C3")
            if "KR" in methods:  # each annotator's labels covered by its own threshold; size over its own eval records
                cov = np.zeros(len(ei), bool); szs = []; szc2 = []; per = {}
                t2 = max(ta.values())
                for a in incl:
                    m = ej == a
                    if not m.any(): continue
                    sm = Sev[evpos[ei[m]]] <= ta[a]; cov[m] = sm[np.arange(m.sum()), ey[m]]
                    per[f"cov{a}"] = cov[m].mean(); per[f"n{a}"] = int(m.sum())
                    szs.append(sm.sum(1)); szc2.append((Sev[evpos[ei[m]]] <= t2).sum(1))
                w = min(per[f"cov{a}"] for a in incl if f"cov{a}" in per); sz = np.concatenate(szs); s2 = np.concatenate(szc2)
                rows.append(dict(task=name, alpha=al, split=s, method="KR", worst=w, size=sz.mean(), size_C2_same=s2.mean(),
                                 f_empty=(sz == 0).mean(), f_single=(sz == 1).mean(), f_full=(sz == K).mean(), n_incl=len(incl), **per))
    return pd.DataFrame(rows)

def summarise(R, target_col="alpha"):
    out = []
    for (t, a, m), g in R.groupby(["task", "alpha", "method"]):
        d = dict(task=t, alpha=a, method=m, worst_mean=g.worst.mean(), worst_sd=g.worst.std(), worst_lo=g.worst.quantile(.025),
                 worst_hi=g.worst.quantile(.975), worst_rmse=np.sqrt(((g.worst - (1 - a)) ** 2).mean()), size=g["size"].mean(),
                 size_sd=g["size"].std(), f_empty=g.f_empty.mean(), f_single=g.f_single.mean(), f_full=g.f_full.mean(), n_incl=g.n_incl.mean())
        covs = [c for c in g.columns if c.startswith("cov") and g[c].notna().any()]
        per = {}
        for c in covs:
            a_ = int(c[3:]); el = g[f"elig{a_}"].fillna(1) == 1 if f"elig{a_}" in g else pd.Series(True, index=g.index)  # KR rows carry no elig flags
            x = g.loc[el, c].dropna()
            if len(x):
                per[a_] = x.mean()
                d[f"a{a_}_mean"] = x.mean(); d[f"a{a_}_sd"] = x.std(); d[f"a{a_}_rmse"] = np.sqrt(((x - (1 - a)) ** 2).mean())
                d[f"a{a_}_n"] = g[f"n{a_}"].mean(); d[f"a{a_}_elig"] = el.mean()
        if per:
            wa = min(per, key=per.get); d["min_annotator_mean"] = per[wa]
            d["overcov_others"] = np.mean([v - (1 - a) for k, v in per.items() if k != wa]) if len(per) > 1 else np.nan
            d["max_annotator_mean"] = max(per.values())
        for c in [c for c in g.columns if c.startswith("clscov") or c.startswith("clsworst")]:
            d[c] = g[c].mean()
        if "size_C2_same" in g: d["size_C2_same"] = g.size_C2_same.mean()
        if "alpha_used" in g: d["alpha_used_mean"] = g.alpha_used.mean()
        out.append(d)
    return pd.DataFrame(out)

def paired(R, ref="C2"):
    out = []
    for (t, a), g in R.groupby(["task", "alpha"]):
        r = g[g.method == ref].set_index("split")
        for m in g.method.unique():
            if m == ref: continue
            o = g[g.method == m].set_index("split"); j = r.index.intersection(o.index)
            dw = r.loc[j, "worst"] - o.loc[j, "worst"]; ds = r.loc[j, "size"] - o.loc[j, "size"]
            out.append(dict(task=t, alpha=a, comparator=m, d_worst=dw.mean(), d_worst_lo=dw.quantile(.025), d_worst_hi=dw.quantile(.975),
                            share_worst_higher=(dw > 0).mean(), d_size=ds.mean(), d_size_lo=ds.quantile(.025), d_size_hi=ds.quantile(.975)))
    return pd.DataFrame(out)
