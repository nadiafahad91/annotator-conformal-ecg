# Revision, clean design for VTaC (plan: plans/revision_plan.md, section 1).
# CNN ensemble trained on benchmark train records only; early stopping and Platt calibration on a
# record-level 15% inner-validation part of the train records; val + test events form the conformal pool.
import os, time, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "vtac_headroom.py")).read().split("tr_all = np.where")[0]  # data, Net, train, predict
exec(src)
OUT2 = f"{W}/vtac_clean"; os.makedirs(OUT2, exist_ok=True)
tr_all = np.where(E.split == "train")[0]; pool = np.where(E.split != "train")[0]
recs = np.unique(E.record.values[tr_all]); rng = np.random.default_rng(2026)
inner = set(rng.choice(recs, int(round(0.15 * len(recs))), replace=False))
iv = np.array([i for i in tr_all if E.record.values[i] in inner]); fit = np.array([i for i in tr_all if E.record.values[i] not in inner])
print("fit events", len(fit), "inner-val events", len(iv), "pool events", len(pool), flush=True)
lg_iv = np.zeros(len(iv)); lg_pool = np.zeros(len(pool)); log = []
for seed in range(5):
    f = f"{OUT2}/seed{seed}.npy"
    if os.path.exists(f):
        r = np.load(f, allow_pickle=True).item()
    else:
        t0 = time.time(); net, vb, eps = train(fit, iv, 500 + seed)
        r = {"iv": predict(net, iv), "pool": predict(net, pool), "inner_auc": vb, "epochs": eps, "min": round((time.time() - t0) / 60, 1)}
        np.save(f, r, allow_pickle=True)
    lg_iv += r["iv"] / 5; lg_pool += r["pool"] / 5; log.append({k: r[k] for k in ("inner_auc", "epochs", "min")}); print("seed", seed, log[-1], flush=True)
platt = LogisticRegression(C=1.0, max_iter=2000).fit(lg_iv[:, None], Y[iv])
P = E.iloc[pool][["record", "event", "split", "y"]].copy(); P["logit"] = lg_pool; P["p"] = platt.predict_proba(lg_pool[:, None])[:, 1]
P.to_csv(f"{OUT2}/pool_predictions.csv", index=False)
pd.DataFrame(log).to_csv(f"{OUT2}/training_log.tsv", sep="\t", index=False)
print("pool AUROC vs final label:", round(roc_auc_score(P.y, P.p), 4), "| val", round(roc_auc_score(P.y[P.split == "val"], P.p[P.split == "val"]), 4),
      "| test", round(roc_auc_score(P.y[P.split == "test"], P.p[P.split == "test"]), 4), flush=True)
