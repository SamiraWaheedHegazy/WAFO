# %% [markdown]
# ## WAFO+ results: ablation, extended comparison (10 methods), McNemar tests, figures

# %%
import os, glob, pickle, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, binomtest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score, confusion_matrix, classification_report)

MAIN = os.environ.get("WAFO_MAIN", "results")          # main 8-method run
PLUS = os.environ.get("WAFO_PLUS_OUT", "results_plus")
OUT = os.environ.get("WAFO_FINAL", "results_final"); FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
REP = os.path.join(OUT, "classification_reports"); os.makedirs(REP, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

df = pd.read_csv(os.environ.get("WAFO_DATA", "diabetes.csv")); y = df["Outcome"].values
FEAT = [c for c in df.columns if c != "Outcome"]; N = len(FEAT)
def load(d):
    p = os.path.join(d, "fold_results.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    return {int(os.path.basename(q)[5:-4]): pickle.load(open(q, "rb")) for q in sorted(glob.glob(os.path.join(d, "fold_*.pkl")))}
import sys; sys.path.insert(0, os.getcwd())
from wafo_plus import load_plus
main, plus = load(MAIN), load_plus(PLUS)
_need = os.environ.get("WAFO_PLUS_NEED", "A3 PSO,A3 GA").split(",")
plus = {f: v for f, v in plus.items() if all(k in v["results"] for k in _need)}   # complete folds only
K = len(plus); assert set(main) >= set(plus)

def pick(f, method):
    r = main[f]["results"]
    if method in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[method]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}
        k = max(c, key=lambda k: c[k]["inner_cv"]); rr = dict(c[k]); rr["time"] = sum(v["time"] for v in c.values())
        return rr
    if method.startswith("Seq "):
        rr = dict(r[method]); algo = method.split()[1].split("+")[0]
        rr["time"] = rr["time"] - rr["info"]["t_fs"] + sum(v["time"] for k, v in r.items() if k.startswith(algo + "|"))
        return rr
    if method in r: return r[method]
    return plus[f]["results"][PLUS_KEYS[method]]

BASE = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
PLUS_KEYS = {"WAFO+ PSO": "A3 PSO", "WAFO+ GA": "A3 GA",
             "A1 PSO": "A1 PSO", "A1 GA": "A1 GA", "A2 PSO": "A2 PSO", "A2 GA": "A2 GA"}
METHODS = BASE + ["WAFO+ PSO", "WAFO+ GA"]
SHORT = {"Traditional ML": "Traditional", "PSO": "PSO-FS", "GA": "GA-FS"}
COL = ["#8c8c8c", "#4C78A8", "#F58518", "#54A24B", "#72B7B2", "#EECA3B", "#2E5E99", "#C4501B", "#6A3D9A", "#B2182B"]
MET = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "AUC", "MCC", "Kappa"]

def mets(yt, yp, sc):
    return dict(Accuracy=accuracy_score(yt, yp), Precision=precision_score(yt, yp, zero_division=0),
                Recall=recall_score(yt, yp), F1=f1_score(yt, yp), Specificity=recall_score(yt, yp, pos_label=0),
                AUC=roc_auc_score(yt, sc), MCC=matthews_corrcoef(yt, yp), Kappa=cohen_kappa_score(yt, yp))

rows, pooled = [], {}
ABL = [m for m in ["A1 PSO", "A1 GA", "A2 PSO", "A2 GA"] if plus and all(PLUS_KEYS[m] in plus[f]["results"] for f in plus)]
ALL = METHODS + ABL
for m in ALL:
    yp_all = np.full(len(y), -1);
    for f in sorted(plus):
        rr = pick(f, m); te = main[f]["test_idx"]; yp_all[te] = rr["y_pred"]
        d = mets(y[te], rr["y_pred"], rr["proba"]); info = rr.get("info", {})
        d.update(Method=m, Fold=f + 1, n_features=int(rr["mask"].sum()), FRR=1 - rr["mask"].sum() / N, Time_s=rr["time"],
                 Model=str(info.get("estimator", "")), Sampler={"None": "No resampling"}.get(info.get("sampler", "None"), info.get("sampler")), Threshold=info.get("threshold", 0.5),
                 Features=", ".join(np.array(FEAT)[rr["mask"].astype(bool)]), Config=json.dumps(info.get("config", {}), default=str))
        rows.append(d)
    pooled[m] = yp_all
pf = pd.DataFrame(rows)
agg = pf.groupby("Method", sort=False)[MET + ["n_features", "FRR", "Time_s"]].agg(["mean", "std"])

def table(methods):
    t = pd.DataFrame(index=methods)
    for c in MET:
        s, d = (1, 3) if c in ("MCC", "Kappa") else (100, 2)
        t[c] = [f"{agg.loc[m, (c, 'mean')] * s:.{d}f} ± {agg.loc[m, (c, 'std')] * s:.{d}f}" for m in methods]
    t["#Features"] = [f"{agg.loc[m, ('n_features', 'mean')]:.1f}" for m in methods]
    t["FRR (%)"] = [f"{agg.loc[m, ('FRR', 'mean')] * 100:.1f}" for m in methods]
    t["Time (s)"] = [f"{agg.loc[m, ('Time_s', 'mean')]:.1f}" for m in methods]
    return t
final = table(METHODS)
COMP = {"Adv": "FS+CASH (acc)", "A1": "+ resampling gene (acc)", "A2": "+ resampling + threshold (acc)", "WAFO+": "+ resampling + threshold (MCC) = WAFO+"}
abl_order = [m for a in ["PSO", "GA"] for m in [f"Adv {a}+AutoML", f"A1 {a}", f"A2 {a}", f"WAFO+ {a}"] if m in ALL]
ablation = table(abl_order)
ablation.insert(0, "Components", [COMP[m.split()[0]] for m in abl_order])

# statistics: Friedman over folds + exact McNemar on pooled predictions (WAFO+ vs every other method)
acc = pf[pf.Method.isin(METHODS)].pivot(index="Fold", columns="Method", values="Accuracy")[METHODS]
mcc = pf[pf.Method.isin(METHODS)].pivot(index="Fold", columns="Method", values="MCC")[METHODS]
st = {}
for name, mat in [("Accuracy", acc), ("MCC", mcc)]:
    chi, p = friedmanchisquare(*[mat[m].values for m in METHODS])
    st[name] = (chi, p, mat.rank(axis=1, ascending=False).mean().sort_values())
def mcnemar(a, b):
    ca, cb = pooled[a] == y, pooled[b] == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p
mc = []
for best in ["WAFO+ PSO", "WAFO+ GA"]:
    for m in METHODS:
        if m == best: continue
        n01, n10, p = mcnemar(best, m)
        mc.append(dict(Method_A=best, Method_B=m, A_right_B_wrong=n01, A_wrong_B_right=n10, p_value=round(p, 4)))
mc = pd.DataFrame(mc)
stats_txt = "\n\n".join(f"Friedman ({name}, {K} folds x {len(METHODS)} methods): chi2 = {chi:.3f}, p = {p:.4f}\n"
                        f"Mean ranks:\n{rk.round(2).to_string()}" for name, (chi, p, rk) in st.items())
stats_txt += "\n\nExact McNemar test on pooled out-of-fold predictions (n = %d):\n%s" % (len(y), mc.to_string(index=False))
open(os.path.join(OUT, "statistics_final.txt"), "w").write(stats_txt)
print(final.to_string()); print(); print(ablation.to_string()); print(); print(stats_txt)

# per-fold choices made by WAFO+
choices = pf[pf.Method.isin(["WAFO+ PSO", "WAFO+ GA", "A1 PSO", "A1 GA", "A2 PSO", "A2 GA"])][
    ["Method", "Fold", "Model", "Sampler", "Threshold", "n_features", "Features", "Config", "Accuracy", "Recall", "MCC"]]
cms = {m: confusion_matrix(y, pooled[m]) for m in METHODS}
names = os.environ.get("WAFO_CLASSES", "Non-diabetic (0),Diabetic (1)").split(",")
for m in METHODS:
    rep = classification_report(y, pooled[m], target_names=names, digits=4)
    open(os.path.join(REP, m.replace(" ", "_").replace("+", "plus") + ".txt"), "w").write(
        f"Method: {m}\nPooled out-of-fold predictions (5-fold nested CV, n={len(y)})\n\nConfusion matrix [[TN FP],[FN TP]]:\n{cms[m]}\n\n{rep}")
with pd.ExcelWriter(os.path.join(OUT, "WAFO_final_results.xlsx")) as xw:
    final.to_excel(xw, sheet_name="Final_Table_10_methods")
    ablation.to_excel(xw, sheet_name="Ablation_WAFO_plus")
    agg.round(4).to_excel(xw, sheet_name="Numeric_mean_std")
    pf.round(4).to_excel(xw, sheet_name="Per_fold", index=False)
    choices.round(4).to_excel(xw, sheet_name="WAFO_plus_choices", index=False)
    mc.to_excel(xw, sheet_name="McNemar", index=False)
    pd.DataFrame({m: cms[m].ravel() for m in METHODS}, index=["TN", "FP", "FN", "TP"]).to_excel(xw, sheet_name="Confusion_matrices")

# %% figures
lab = [SHORT.get(m, m) for m in METHODS]
def bar(col, fname, title, pct=True, log=False, ylabel=None):
    s = 100 if pct else 1
    mu, sd = agg.loc[METHODS, (col, "mean")].values * s, np.nan_to_num(agg.loc[METHODS, (col, "std")].values * s)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    b = ax.bar(lab, mu, yerr=sd, capsize=3, color=COL, edgecolor="black", lw=.5)
    for i in (8, 9): b[i].set_hatch("//")
    for r_, v, e in zip(b, mu, sd):
        ax.text(r_.get_x() + r_.get_width() / 2, (v + e) * 1.12 if log else v + e + (0.3 if pct else 0.004),
                f"{v:.1f}" if (pct or v >= 10) else f"{v:.3f}" if col == "MCC" else f"{v:.2f}", ha="center", fontsize=8)
    if log: ax.set_yscale("log")
    elif pct: ax.set_ylim(max(0, (mu - sd).min() - 8), min(100, (mu + sd).max() + 6))
    else: ax.set_ylim(max(0, (mu - sd).min() - .08), (mu + sd).max() + .06)
    ax.set_ylabel(ylabel or (f"{col} (%)" if pct else col)); ax.set_title(title, fontweight="bold"); ax.grid(axis="y", alpha=.3)
    plt.xticks(rotation=28, ha="right"); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)
bar("Accuracy", "fig_final_accuracy.png", "Accuracy — all 10 methods (mean ± SD, 5-fold nested CV)")
bar("Recall", "fig_final_recall.png", "Recall (sensitivity) — all 10 methods")
bar("F1", "fig_final_f1.png", "F1-score — all 10 methods")
bar("Precision", "fig_final_precision.png", "Precision — all 10 methods")
bar("MCC", "fig_final_mcc.png", "Matthews correlation coefficient — all 10 methods", pct=False)
bar("AUC", "fig_final_auc.png", "ROC-AUC — all 10 methods")
bar("FRR", "fig_final_feature_reduction.png", "Feature Reduction Ratio — all 10 methods", ylabel="FRR (%)")
bar("Time_s", "fig_final_execution_time.png", "Total execution time per outer fold", pct=False, log=True, ylabel="Seconds (log)")

# ablation figure
if ABL:
  fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
  for ax, algo in zip(axes, ["PSO", "GA"]):
      order = [f"Adv {algo}+AutoML", f"A1 {algo}", f"A2 {algo}", f"WAFO+ {algo}"]
      xl = ["Adv (base)", "+ resampling", "+ threshold", "WAFO+ (MCC)"]
      for j, (c, cc) in enumerate(zip(["Accuracy", "Recall", "F1", "MCC"], ["#4C78A8", "#54A24B", "#B279A2", "#C4501B"])):
          v = [agg.loc[o, (c, "mean")] * 100 for o in order]
          ax.bar(np.arange(4) + (j - 1.5) * .2, v, .2, label=c if algo == "PSO" else None, color=cc, edgecolor="black", lw=.4)
      ax.set_xticks(range(4)); ax.set_xticklabels(xl, rotation=12); ax.set_title(f"{algo} wrapper", fontweight="bold"); ax.grid(axis="y", alpha=.3)
  axes[0].set_ylabel("Score (%)  (MCC × 100)"); axes[0].set_ylim(30, 85); fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.04))
  fig.suptitle("Ablation of WAFO+ components (5-fold nested CV, PIMA)", fontweight="bold"); fig.tight_layout()
  fig.savefig(os.path.join(FIG, "fig_ablation_wafo_plus.png")); plt.close(fig)

# confusion matrices: 10 methods
def draw(ax, cm, title):
    ax.imshow(cm, cmap="Blues"); tot = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / tot:.1%})", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() * .5 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(title, fontsize=10, fontweight="bold")
fig, axes = plt.subplots(2, 5, figsize=(18, 7.4))
for ax, m in zip(axes.ravel(), METHODS): draw(ax, cms[m], SHORT.get(m, m))
fig.suptitle(f"Confusion matrices — pooled out-of-fold predictions (n = {len(y)})", fontweight="bold"); fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_final_confusion_matrices.png")); plt.close(fig)
for m in ["WAFO+ PSO", "WAFO+ GA"]:
    fig, ax = plt.subplots(figsize=(3.8, 3.4)); draw(ax, cms[m], m)
    fig.savefig(os.path.join(FIG, f"cm_{m.replace(' ', '_').replace('+', 'plus')}.png")); plt.close(fig)

# accuracy-recall map
fig, ax = plt.subplots(figsize=(8, 5))
for m, c in zip(METHODS, COL):
    ax.scatter(agg.loc[m, ("Recall", "mean")] * 100, agg.loc[m, ("Accuracy", "mean")] * 100, s=agg.loc[m, ("n_features", "mean")] * 45,
               color=c, edgecolor="black", zorder=3, marker="*" if "WAFO+" in m else "o")
    ax.annotate(SHORT.get(m, m), (agg.loc[m, ("Recall", "mean")] * 100, agg.loc[m, ("Accuracy", "mean")] * 100),
                textcoords="offset points", xytext={"Traditional ML": (8, -12), "PSO": (-40, -16), "GA": (-40, 10), "Seq PSO+AutoML": (8, -12), "Seq GA+AutoML": (8, 8), "Adv PSO+AutoML": (-20, 12)}.get(m, (7, 4)), fontsize=8)
ax.set_xlabel("Recall (%)"); ax.set_ylabel("Accuracy (%)"); ax.grid(alpha=.3)
ax.set_title("Accuracy vs. recall (marker size = #features; ★ = WAFO+)", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_final_accuracy_vs_recall.png")); plt.close(fig)
print("final results written to", OUT)
