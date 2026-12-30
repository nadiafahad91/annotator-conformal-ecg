# Revision, VTaC clean design (plan: plans/revision_plan.md). Run after vtac_clean_model.py.
import os, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ac_revision_lib import evaluate, summarise, paired
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(HERE, "..", "work"))); V = f"{W}/.cache/vtac"; C = f"{W}/vtac_clean"; OUT = f"{W}/revision"
os.makedirs(OUT, exist_ok=True)
P = pd.read_csv(f"{C}/pool_predictions.csv")
VA = pd.read_csv(f"{V}/event_label_per_annotator.csv"); VA = VA[(VA.is_adjudication.astype(str).str.upper() != "TRUE") & VA.decision.isin(["TRUE", "FALSE"])]
ann = sorted(VA.annotator.unique()); aidx = {a: k for k, a in enumerate(ann)}
def label_matrix(events):
    ix = {e: k for k, e in enumerate(events)}; Y = np.full((len(events), len(ann)), -1)
    for r in VA.itertuples():
        if r.event in ix: Y[ix[r.event], aidx[r.annotator]] = int(r.decision == "TRUE")
    return Y
Y = label_matrix(P.event.values); adj = P.y.values.astype(int); p = P.p.values; Sc = np.c_[p, 1 - p]  # score 1 - p(y): column 0 = y=0
# annotator-specific scores (C3): per-annotator Platt recalibration of the ensemble logit on inner-validation labels
E = pd.read_csv(f"{V}/event_labels.csv").merge(pd.read_csv(f"{V}/benchmark_data_split.csv")[["event", "split"]], on="event")
tr_all = np.where(E.split == "train")[0]; recs = np.unique(E.record.values[tr_all]); rng = np.random.default_rng(2026)
inner = set(rng.choice(recs, int(round(0.15 * len(recs))), replace=False)); iv = np.array([i for i in tr_all if E.record.values[i] in inner])
lg_iv = np.mean([np.load(f"{C}/seed{s}.npy", allow_pickle=True).item()["iv"] for s in range(5)], 0)
Yiv = label_matrix(E.event.values[iv]); Sa = np.repeat(Sc[:, None, :], len(ann), 1); n_c3 = {}
for a in range(len(ann)):
    m = Yiv[:, a] >= 0; n_c3[a] = int(m.sum())
    if m.sum() >= 30 and len(np.unique(Yiv[m, a])) == 2:
        pa = LogisticRegression(C=1.0, max_iter=2000).fit(lg_iv[m, None], Yiv[m, a]).predict_proba(P.logit.values[:, None])[:, 1]; Sa[:, a, :] = np.c_[pa, 1 - pa]
grp = P.record.values
info = dict(task="VTaC true alarm", n_pool_events=len(P), n_pool_records=P.record.nunique(), labels_pool=int((Y >= 0).sum()),
            **{f"labels_a{a}": int((Y[:, a] >= 0).sum()) for a in range(len(ann))}, auc_adj=roc_auc_score(adj, p),
            **{f"auc_a{a}": roc_auc_score(Y[Y[:, a] >= 0, a], p[Y[:, a] >= 0]) for a in range(len(ann)) if len(np.unique(Y[Y[:, a] >= 0, a])) == 2},
            **{f"c3_innerval_labels_a{a}": n for a, n in n_c3.items()})
pd.DataFrame([info]).to_csv(f"{OUT}/vtac_task_info.tsv", sep="\t", index=False); print(info)
R = evaluate(Sc, Y, grp, "VTaC true alarm", adj=adj, Sa=Sa); R.to_csv(f"{OUT}/vtac_main_raw.tsv.gz", sep="\t", index=False)
summarise(R).to_csv(f"{OUT}/vtac_main_summary.tsv", sep="\t", index=False); paired(R).to_csv(f"{OUT}/vtac_main_paired.tsv", sep="\t", index=False)
# S10 previous eligibility rule
summarise(evaluate(Sc, Y, grp, "VTaC [rule ceil(1/alpha)]", adj=adj, methods=("C1", "C2"), rule="old")).to_csv(f"{OUT}/vtac_rule_summary.tsv", sep="\t", index=False)
# S4 one random alarm per patient record (20 different draws x 50 splits)
Rs = []
for d in range(20):
    pick = P.groupby("record").sample(1, random_state=d).index.values
    r = evaluate(Sc[pick], Y[pick], grp[pick], "VTaC [one alarm per record]", adj=adj[pick], methods=("C0-adj", "C1", "C2", "KR"), nsplit=50, seed=d); r["draw"] = d; Rs.append(r)
R1 = pd.concat(Rs); R1["split"] = R1.draw * 1000 + R1.split
summarise(R1).to_csv(f"{OUT}/vtac_onealarm_summary.tsv", sep="\t", index=False)
# S6 calibration size
Rs = [evaluate(Sc, Y, grp, f"VTaC [cal {fr}]", alphas=(0.1,), methods=("C1", "C2", "KR"), nsplit=100, cal_frac=fr) for fr in (0.25, 0.5)]
summarise(pd.concat(Rs)).to_csv(f"{OUT}/vtac_calsize_summary.tsv", sep="\t", index=False)
print("done")
