# %% [markdown]
# ## Replication study — tables and figures

# %%
import os, glob, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("WAFO_OUT", "results_replication"); FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
MAIN = os.environ.get("WAFO_MAIN", "results")          # leakage-free nested-CV run on PIMA
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
r = pd.read_csv(os.path.join(OUT, "replication_raw.csv"))
MET = ["Accuracy", "Precision", "Recall", "F1", "AUC", "MCC"]
g = r.groupby(["Paper", "Protocol", "Method"], sort=False)
summ = g[MET + ["n_features"]].mean().join(g[MET].std(), rsuffix="_sd")
# Karuppasamy part: official 5-seed values from the Colab run (overrides local partial run)
_ov = os.environ.get("REPL_OVERRIDE")
if _ov and os.path.exists(_ov):
    o = pd.read_csv(_ov)
    for _, q in o.iterrows():
        k = ("Karuppasamy", q.Protocol, q.Method)
        for m in ["Accuracy", "Recall", "F1"]:
            summ.loc[k, m] = q[m] / 100; summ.loc[k, m + "_sd"] = q[m + "_sd"] / 100
        for m in ["Precision", "AUC", "MCC"]:          # not reported in the Colab printout
            summ.loc[k, m] = np.nan; summ.loc[k, m + "_sd"] = np.nan
ms = lambda m, s: f"{m*100:.2f} ± {s*100:.2f}"

# leakage-free nested-CV numbers from the main experiment
pc = pd.read_excel(os.path.join(MAIN, "WAFO_results.xlsx"), sheet_name="Per_Classifier_Mean").ffill()
pcs = pd.read_excel(os.path.join(MAIN, "WAFO_results.xlsx"), sheet_name="Per_Classifier_Std").ffill()
mt = pd.read_excel(os.path.join(MAIN, "WAFO_results.xlsx"), sheet_name="Main_Table_numeric", header=[0, 1], index_col=0)
def nested(fam, cn):
    a = pc[(pc.Family == fam) & (pc.Classifier == cn)].Accuracy.iloc[0]; b = pcs[(pcs.Family == fam) & (pcs.Classifier == cn)].Accuracy.iloc[0]
    return ms(a, b)

# ---------------- Table R1: Kangra & Singh ----------------
REP_K = {"NB": (77, 70), "SVM": (75, 76), "DT": (70, 73), "KNN": (74, 78), "LR": (76, 80), "RF": (77, 78)}
t1 = []
for cn, (rep_all, rep_ga) in REP_K.items():
    def acc(proto, meth):
        k = ("Kangra", proto, meth); return ms(summ.loc[k, "Accuracy"], summ.loc[k, "Accuracy_sd"])
    t1.append({"Classifier": cn, "Reported: all features": rep_all, "Reported: GA": rep_ga,
               "Replicated: all features": acc("As reported (70/30)", f"{cn} (all features)"),
               "Replicated: GA, fitness on test": acc("As reported, GA fitness on test", f"GA + {cn}"),
               "Replicated: GA, fitness on train-CV": acc("As reported, GA fitness on train-CV", f"GA + {cn}"),
               "Leakage-free nested CV: all features": nested("Traditional", cn),
               "Leakage-free nested CV: GA": nested("GA", cn)})
t1 = pd.DataFrame(t1).set_index("Classifier")
for meth, lab in [("WAFO Adv PSO+AutoML", "Adv PSO+AutoML"), ("WAFO Adv GA+AutoML", "Adv GA+AutoML")]:
    k = ("Kangra", "As reported (70/30)", meth)
    t1.loc[f"WAFO {lab}"] = ["—", "—", ms(summ.loc[k, "Accuracy"], summ.loc[k, "Accuracy_sd"]), "—", "—",
                             "—", ms(mt.loc[lab, ("Accuracy", "mean")], mt.loc[lab, ("Accuracy", "std")])]

# ---------------- Table R2: Karuppasamy et al. ----------------
REP_P = {"SVM": 91.0, "LR": 89.9, "KNN": 96.7, "DT": 96.6, "Stacking": 97.5}
t2 = []
for cn, rep in REP_P.items():
    meth = "PGS Stacking (proposed)" if cn == "Stacking" else f"PSO + GS + {cn}"
    row = {"Model": "PGS Stacking" if cn == "Stacking" else cn, "Reported accuracy": rep}
    for proto, lab in [("As reported (resample->split)", "Replicated: as reported"), ("Leakage-free (split->resample)", "Leakage-free")]:
        k = ("Karuppasamy", proto, meth)
        for m in ["Accuracy", "Recall", "F1"]:
            row[f"{lab} {m}"] = ms(summ.loc[k, m], summ.loc[k, m + "_sd"])
    t2.append(row)
for meth in ["WAFO Adv PSO+AutoML", "WAFO Adv GA+AutoML"]:
    row = {"Model": meth, "Reported accuracy": "—"}
    for proto, lab in [("As reported (resample->split)", "Replicated: as reported"), ("Leakage-free (split->resample)", "Leakage-free")]:
        k = ("Karuppasamy", proto, meth)
        for m in ["Accuracy", "Recall", "F1"]:
            row[f"{lab} {m}"] = ms(summ.loc[k, m], summ.loc[k, m + "_sd"])
    t2.append(row)
t2 = pd.DataFrame(t2).set_index("Model")

with pd.ExcelWriter(os.path.join(OUT, "Replication_results.xlsx")) as xw:
    t1.to_excel(xw, sheet_name="R1_Kangra_Singh_2024")
    t2.to_excel(xw, sheet_name="R2_Karuppasamy_2025")
    summ.round(4).to_excel(xw, sheet_name="All_mean_and_SD")
    (r[r.Paper == "Kangra"] if _ov else r).round(4).to_excel(xw, sheet_name="Raw_per_seed", index=False)
print(t1.to_string()); print(); print(t2.to_string())

# ---------------- Figures ----------------
def num(s): return float(str(s).split(" ")[0]) if s not in ("—", None) else np.nan
fig, ax = plt.subplots(figsize=(11, 4.6)); x = np.arange(len(t2)); w = 0.26
for j, (col, lab, c) in enumerate([("Reported accuracy", "Reported in paper", "#B03A2E"),
                                   ("Replicated: as reported Accuracy", "Replicated (their protocol: resample → split)", "#F58518"),
                                   ("Leakage-free Accuracy", "Leakage-free (split → resample in train only)", "#4C78A8")]):
    v = [num(s) for s in t2[col]]
    b = ax.bar(x + (j - 1) * w, v, w, label=lab, color=c, edgecolor="black", lw=.4)
    for rect, val in zip(b, v):
        if not np.isnan(val): ax.text(rect.get_x() + rect.get_width() / 2, val + .5, f"{val:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(t2.index, rotation=15); ax.set_ylim(60, 103); ax.set_ylabel("Accuracy (%)")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3); ax.grid(axis="y", alpha=.3)
ax.set_title("Karuppasamy et al. (2025) on PIMA: effect of resampling before the train/test split", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_replication_karuppasamy.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 4.6)); idx = list(REP_K); x = np.arange(len(idx)); w = 0.2
for j, (col, lab, c) in enumerate([("Reported: GA", "Reported (GA)", "#B03A2E"),
                                   ("Replicated: GA, fitness on test", "Replicated: GA fitness on test split", "#F58518"),
                                   ("Replicated: GA, fitness on train-CV", "Replicated: GA fitness on train-CV", "#EECA3B"),
                                   ("Leakage-free nested CV: GA", "Leakage-free nested CV", "#4C78A8")]):
    v = [num(t1.loc[i, col]) for i in idx]
    ax.bar(x + (j - 1.5) * w, v, w, label=lab, color=c, edgecolor="black", lw=.4)
ax.set_xticks(x); ax.set_xticklabels(idx); ax.set_ylim(60, 85); ax.set_ylabel("Accuracy (%)")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=.3)
ax.set_title("Kangra & Singh (2024) GA feature selection on PIMA: reported vs. replicated", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_replication_kangra.png")); plt.close(fig)

# like-for-like: each paper's proposed method vs WAFO under the SAME conditions
cases = [("Kangra 70/30\n(their protocol)", ("Kangra", "As reported, GA fitness on train-CV", "GA + LR"), ("Kangra", "As reported (70/30)", "WAFO Adv GA+AutoML")),
         ("Karuppasamy\n(their protocol)", ("Karuppasamy", "As reported (resample->split)", "PGS Stacking (proposed)"), ("Karuppasamy", "As reported (resample->split)", "WAFO Adv GA+AutoML")),
         ("Karuppasamy\n(leakage-free)", ("Karuppasamy", "Leakage-free (split->resample)", "PGS Stacking (proposed)"), ("Karuppasamy", "Leakage-free (split->resample)", "WAFO Adv GA+AutoML"))]
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (title, kp, kw) in zip(axes, cases):
    for j, (k, lab, c) in enumerate([(kp, "Paper's method", "#8c8c8c"), (kw, "WAFO Adv GA+AutoML", "#C4501B")]):
        vals = [summ.loc[k, m] * 100 for m in ["Accuracy", "Recall", "F1"]]
        sds = [summ.loc[k, m + "_sd"] * 100 for m in ["Accuracy", "Recall", "F1"]]
        ax.bar(np.arange(3) + (j - .5) * .38, vals, .38, yerr=sds, capsize=2, label=lab, color=c, edgecolor="black", lw=.4)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Accuracy", "Recall", "F1"]); ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(40, 100); ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("%"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Like-for-like comparison under identical experimental conditions (mean ± SD, 5 random splits)", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_replication_like_for_like.png")); plt.close(fig)
print("written", OUT)
