# Draws the two paper figures from the analysis outputs.
#   Figure 1: method schematic (a) and per-cardiologist score distributions for LVH (b)
#   Figure 2: worst-annotator coverage across the 22 tasks at alpha = 0.1
# Run after annotator_conformal_confirm.py. Writes figures/ in the repository root.
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get("CS_WORKDIR", os.path.abspath(os.path.join(HERE, "..", "work")))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures")); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

# ---------------- Figure 2: worst-annotator coverage ----------------
S = pd.read_csv(f"{W}/ac_confirm_summary.tsv", sep="\t"); S = S[S.alpha == 0.1]
p = S.pivot(index="task", columns="method", values="worst").sort_values("C1", ascending=False)
NAMES = {"1AVB": "First-degree AV block", "AFIB": "Atrial fibrillation", "AXHOR": "Horizontal axis", "AXNOR": "Normal axis", "AXVER": "Vertical axis",
         "CLBBB": "Complete LBBB", "CRBBB": "Complete RBBB", "INVT": "T-wave inversion", "IRBBB": "Incomplete RBBB", "LAD": "Left axis deviation",
         "LAFB": "LAFB", "LVH": "LVH", "PVC": "PVC", "QWAVE": "Q waves", "SARRH": "Sinus arrhythmia", "SBRAD": "Sinus bradycardia", "SR": "Sinus rhythm",
         "STACH": "Sinus tachycardia", "TACHO": "Tachycardia", "ISP axis": "QRS axis (multiclass)", "ISP rhythm": "Rhythm (multiclass)", "VTaC true alarm": "VTaC true alarm"}
lab = [NAMES[t.replace("ISP bin ", "")] for t in p.index]  # same task names as Table 2 of the paper
fig, ax = plt.subplots(figsize=(5.6, 4.6)); y = np.arange(len(p))
ax.axvline(0.9, color="0.6", lw=0.8, ls="--", zorder=0)
ax.hlines(y, p.C0, p.C2, color="0.85", lw=1, zorder=1)
ax.scatter(p.C0, y, s=18, facecolor="white", edgecolor="#8c8c8c", lw=0.9, zorder=2, label="Majority-label calibration")
ax.scatter(p.C1, y, s=18, color="#7aa6c2", zorder=3, label="Pooled-annotator calibration")
ax.scatter(p.C2, y, s=22, color="#c2410c", zorder=4, label="Annotator-wise calibration (proposed)")
ax.set_yticks(y); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.set_xlim(0.58, 0.93)
ax.set_xlabel("Coverage of the least-covered annotator (target 0.90, dashed)")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
fig.savefig(f"{FIG}/worst_annotator_coverage.png"); plt.close(fig)

# ---------------- Figure 1: method schematic + LVH example ----------------
exec(open(os.path.join(HERE, "annotator_conformal_confirm.py")).read().split("results = []")[0])  # E, M, docs, L, fold, wlog, qh
c = "LVH"; Y = np.full((len(M), 7), -1)
for j, d in enumerate(docs):
    for i, l in enumerate(L[d]):
        if len(l): Y[i, j] = int(c in l or c + "?" in l)
frac = np.array([Y[i][Y[i] >= 0].mean() if (Y[i] >= 0).any() else 0 for i in range(len(M))]); p1 = np.zeros(len(M))
for f in range(5):
    tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]; p1[te] = wlog(E[tr], frac[tr]).predict_proba(E[te])[:, 1]
P = np.c_[1 - p1, p1]; ii, jj = np.where(Y >= 0); sc = 1 - P[ii, Y[ii, jj]]
al = 0.1; taus = {a: qh(sc[jj == a], al) for a in range(7)}; tpool = qh(sc, al); tmax = max(taus.values()); amax = max(taus, key=taus.get)

fig = plt.figure(figsize=(6.1, 3.1)); gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.32)
ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
def box(x, y, w, h, t, fc="#f2f2f2", ec="#8a8a8a", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7, fontweight="bold" if bold else "normal", linespacing=1.2)
def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#555555", shrinkA=0, shrinkB=0, mutation_scale=7))
box(0.0, 8.3, 4.5, 1.6, "Calibration ECGs,\neach read by several\ncardiologists")
box(5.5, 8.3, 4.5, 1.6, "Score of each label\ns(x, y) = 1 − p̂(y | x)"); arr(4.5, 9.1, 5.5, 9.1)
xs = [0.0, 3.35, 7.2]; w = 2.8
for x, t in zip(xs, ["Reader 1\nthreshold τ₁", "Reader 2\nthreshold τ₂", "Reader K\nthreshold τₖ"]):
    box(x, 5.3, w, 1.7, t, fc="#e8f0f6", ec="#7aa6c2")
ax.plot([7.75, 7.75], [8.3, 7.65], color="#555555", lw=0.8); ax.plot([1.4, 8.6], [7.65, 7.65], color="#555555", lw=0.8)
for x in xs: arr(x + w / 2, 7.65, x + w / 2, 7.0)
ax.text(6.68, 6.15, "…", ha="center", va="center", fontsize=8)
box(2.6, 2.95, 4.8, 1.4, "τ = largest of the τₐ", fc="#fbe3d4", ec="#c2410c", bold=True)
for x in xs: arr(x + w / 2, 5.3, 5.0, 4.35)
box(0.0, 0.0, 10.0, 2.1, "New ECG x:  C(x) = {y : s(x, y) ≤ τ}\ncontains each cardiologist's reading\nwith probability ≥ 1 − α", fc="white", ec="#c2410c")
arr(5.0, 2.95, 5.0, 2.1)
ax.text(-0.03, 1.0, "a", transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
bx = fig.add_subplot(gs[1]); cols = plt.cm.Greys(np.linspace(0.35, 0.75, 7))
for a in range(7):
    s = np.sort(sc[jj == a]); bx.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color="#c2410c" if a == amax else cols[a], lw=1.3 if a == amax else 0.8, zorder=3 if a == amax else 2)
s = np.sort(sc); bx.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color="#4f86ad", lw=1.3, ls="--", zorder=4)
bx.axhline(1 - al, color="0.6", lw=0.7, ls=":", zorder=1)
bx.axvline(tpool, color="#4f86ad", lw=0.8, ymax=0.9); bx.axvline(tmax, color="#c2410c", lw=0.8, ymax=0.9)
bx.text(tpool, 1.02, "pooled τ", color="#3f6f8f", fontsize=7, ha="right", va="bottom", transform=bx.get_xaxis_transform())
bx.text(tmax, 1.02, "max τₐ", color="#c2410c", fontsize=7, ha="left", va="bottom", transform=bx.get_xaxis_transform())
bx.text(0.02, 0.905, "0.90", fontsize=7, color="0.4", transform=bx.get_yaxis_transform(), va="bottom")
bx.set_xlabel("Score s(x, yₐ) of a cardiologist's label"); bx.set_ylabel("Fraction of that cardiologist's\nlabels with score ≤ threshold")
bx.set_xlim(0, 1); bx.set_ylim(0.4, 1.0)
bx.text(0.17, 0.06, "orange: least covered\ndashed blue: pooled\ngrey: other readers", transform=bx.transAxes, fontsize=7, ha="left", va="bottom", color="0.3")
bx.text(-0.22, 1.02, "b", transform=bx.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(f"{FIG}/method_schematic.png"); plt.close(fig)
print("figures written to", FIG, "| LVH thresholds: pooled", round(tpool, 3), "max", round(tmax, 3))
