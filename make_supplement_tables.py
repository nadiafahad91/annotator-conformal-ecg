"""Builds the supplementary tab-separated tables (results_revision/supplement/) from the outputs of
ispmed_revision.py and vtac_revision.py (work/revision/) and the first-version results (results/)."""
import os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
W = os.environ.get("CS_WORKDIR", os.path.join(ROOT, "work")); R = f"{W}/revision/"
OUT = os.path.join(ROOT, "results_revision", "supplement") + "/"; os.makedirs(OUT, exist_ok=True)
NAMES = {'1AVB': 'First-degree AV block', 'AFIB': 'Atrial fibrillation', 'AXHOR': 'Horizontal axis', 'AXNOR': 'Normal axis',
         'AXVER': 'Vertical axis', 'CLBBB': 'Complete LBBB', 'CRBBB': 'Complete RBBB', 'INVT': 'T-wave inversion',
         'IRBBB': 'Incomplete RBBB', 'LAD': 'Left axis deviation', 'LAFB': 'LAFB', 'LVH': 'LVH', 'PVC': 'PVC', 'QWAVE': 'Q waves',
         'SARRH': 'Sinus arrhythmia', 'SBRAD': 'Sinus bradycardia', 'SR': 'Sinus rhythm', 'STACH': 'Sinus tachycardia',
         'TACHO': 'Tachycardia', 'ISP axis': 'QRS axis (multiclass)', 'ISP rhythm': 'Rhythm (multiclass)', 'VTaC true alarm': 'VTaC true alarm'}
nm = lambda t: NAMES[t.replace("ISP bin ", "")]
rd = lambda f: pd.read_csv(R + f, sep="\t")

M = pd.concat([rd("isp_main_summary.tsv"), rd("vtac_main_summary.tsv")], ignore_index=True); M["Task"] = M.task.map(nm)

rows = []
for _, r in M[(M.alpha == 0.1) & M.method.isin(["C1", "C2", "C2-cls", "KR"])].iterrows():
    for k in range(7):
        if f"a{k}_mean" in r and pd.notna(r.get(f"a{k}_mean")):
            rows.append(dict(task=r.Task, method=r.method, annotator=k + 1, mean_coverage=r[f"a{k}_mean"], sd=r[f"a{k}_sd"], rmse=r[f"a{k}_rmse"],
                             mean_eval_labels=r[f"a{k}_n"], share_eligible=r[f"a{k}_elig"]))
pd.DataFrame(rows).to_csv(OUT + "S2_per_annotator_alpha0.1.tsv", sep="\t", index=False)

meth = ["C0-maj", "C0-adj", "C1", "C1-one", "C1-w", "C1-tuned", "C2-relaxed", "C3", "C2", "C2-cls", "KR"]
M[M.method.isin(meth)][["Task", "alpha", "method", "worst_mean", "worst_sd", "worst_lo", "worst_hi", "worst_rmse", "size", "size_sd", "f_empty",
                        "f_single", "f_full", "min_annotator_mean", "max_annotator_mean", "overcov_others"]].to_csv(OUT + "S3_all_methods_all_alphas.tsv", sep="\t", index=False)
PI = pd.concat([rd("isp_main_paired.tsv"), rd("vtac_main_paired.tsv")]); PI["Task"] = PI.task.map(nm)
PI.to_csv(OUT + "S3b_paired_differences_C2_minus_comparator.tsv", sep="\t", index=False)

def lab(t):
    m = re.match(r"(.*?)\s*\[(.*)\]$", t)
    return (m.group(1), m.group(2)) if m else (t, "")
parts = []
COLS = ["analysis", "variant", "Task", "alpha", "method", "worst_mean", "worst_sd", "worst_lo", "min_annotator_mean", "size"]
def add(df, analysis, var_from_task=True):
    d = df[df.method.isin(["C1", "C2", "C2-cls"])].copy()
    if var_from_task:
        tv = d.task.map(lab); d["base"] = [a for a, b in tv]; d["variant"] = [b for a, b in tv]
    else:
        d["base"] = d.task; d["variant"] = ""
    d["Task"] = d.base.str.replace(" APS", "", regex=False).map(nm); d["analysis"] = analysis
    parts.append(d[COLS])
add(rd("isp_labels_summary.tsv"), "uncertain labels")
add(rd("isp_heads_summary.tsv"), "classifier head")
a = rd("isp_aps_summary.tsv"); a["task"] = a.task.str.replace(" APS", ""); add(a, "APS score", False)
add(rd("isp_special_summary.tsv"), "reader specialisation", False)
for f, an in [("vtac_onealarm_summary.tsv", "one alarm per record"), ("vtac_rule_summary.tsv", "eligibility rule n>=ceil(1/alpha)"),
              ("vtac_calsize_summary.tsv", "calibration size")]:
    d = rd(f); d["task"] = "VTaC true alarm" + d.task.str.extract(r"(\s*\[.*\])")[0].fillna(""); add(d, an)
def rawsum(D, key, an):
    s = D.groupby(["task", key, "alpha", "method"]).agg(worst_mean=("worst", "mean"), worst_sd=("worst", "std"),
                                                         worst_lo=("worst", lambda x: np.quantile(x, 0.025)), size=("size", "mean")).reset_index()
    s["min_annotator_mean"] = np.nan; s["variant"] = s[key].astype(str); s["Task"] = s.task.map(nm); s["analysis"] = an
    parts.append(s[COLS])
rawsum(pd.read_csv(R + "isp_panel_raw.tsv.gz", sep="\t"), "panel", "panel size")
rawsum(pd.read_csv(R + "isp_calsize_raw.tsv.gz", sep="\t"), "cal_frac", "calibration size")
pd.concat(parts, ignore_index=True).to_csv(OUT + "S4_sensitivity.tsv", sep="\t", index=False)

M[M.alpha.isin([0.05, 0.2]) & M.method.isin(["C0-adj", "C1", "C1-tuned", "C2", "C2-cls", "KR"])][
    ["Task", "alpha", "method", "worst_mean", "worst_sd", "min_annotator_mean", "size"]].to_csv(OUT + "S5_other_alpha_levels.tsv", sep="\t", index=False)

ti = pd.concat([rd("isp_task_info.tsv"), rd("vtac_task_info.tsv")]); ti["Task"] = ti.task.map(nm); ti["head"] = "logistic"
ha = rd("isp_heads_auroc.tsv"); ha["Task"] = ha.task.map(nm)
c = ["Task", "head", "auc_adj_macro", "auc_adj"] + [f"auc_a{k}" for k in range(7)]
pd.concat([ti[c], ha[c]]).to_csv(OUT + "S6_auroc.tsv", sep="\t", index=False)

o = pd.read_csv(os.path.join(ROOT, "results", "ac_confirm_summary.tsv"), sep="\t"); o["Task"] = o.task.map(nm)
o.to_csv(OUT + "S7_first_version_out_of_fold.tsv", sep="\t", index=False)
print("written to", OUT)
