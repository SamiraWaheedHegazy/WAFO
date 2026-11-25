# %% [markdown]
# ## 9. Results: tables, confusion matrices, classification reports, figures

# %%
import os, pickle, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from scipy.stats import friedmanchisquare

OUT = os.environ.get("WAFO_OUT", "results")
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
CMD = os.path.join(FIG, "confusion_matrices"); os.makedirs(CMD, exist_ok=True)
REP = os.path.join(OUT, "classification_reports"); os.makedirs(REP, exist_ok=True)

df = pd.read_csv(os.path.join(OUT, "dataset_used.csv")) if os.path.exists(os.path.join(OUT, "dataset_used.csv")) else pd.read_csv(os.environ.get("WAFO_DATA", "diabetes.csv"))
FEATURES = [c for c in df.columns if c != "Outcome"]; y_all = df["Outcome"].values; N = len(FEATURES)
import glob
_old = os.path.join(OUT, "fold_results.pkl")
folds = pickle.load(open(_old, "rb")) if os.path.exists(_old) else {
    int(os.path.basename(p)[5:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(os.path.join(OUT, "fold_*.pkl")))}
K = len(folds)
CLFS = ["NB", "SVM", "DT", "KNN", "LR", "RF"]
METHODS = ["Traditional ML", "PSO", "GA", "AutoML",
           "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
SHORT = {"Traditional ML": "Traditional", "PSO": "PSO-FS", "GA": "GA-FS", "AutoML": "AutoML",
         "Seq PSO+AutoML": "Seq PSO+AutoML", "Seq GA+AutoML": "Seq GA+AutoML",
         "Adv PSO+AutoML": "Adv PSO+AutoML", "Adv GA+AutoML": "Adv GA+AutoML"}
COLORS = ["#8c8c8c", "#4C78A8", "#F58518", "#54A24B", "#72B7B2", "#EECA3B", "#2E5E99", "#C4501B"]

from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score)
def mets(y, yp, pr):
    return dict(Accuracy=accuracy_score(y, yp), Precision=precision_score(y, yp, zero_division=0),
                Recall=recall_score(y, yp), F1=f1_score(y, yp), Specificity=recall_score(y, yp, pos_label=0),
                AUC=roc_auc_score(y, pr), MCC=matthews_corrcoef(y, yp), Kappa=cohen_kappa_score(y, yp))

def pick(fold_res, method):
    """Resolve a method to the concrete run used in a fold.
    Traditional / PSO / GA: the classifier with the best INNER-CV score (no test peeking)."""
    r = fold_res["results"]
    if method in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[method]
        cands = {k: v for k, v in r.items() if k.startswith(pre + "|")}
        key = max(cands, key=lambda k: cands[k]["inner_cv"])
        rr = dict(cands[key]); rr["time"] = sum(v["time"] for v in cands.values())  # cost of the whole method
        return key, rr
    rr = dict(r[method])
    if method.startswith("Seq "):   # FS stage had to run the wrapper for all 6 classifiers
        algo = method.split()[1].split("+")[0]
        rr["time"] = rr["time"] - rr["info"]["t_fs"] + sum(v["time"] for k, v in r.items() if k.startswith(algo + "|"))
    return method, rr

rows, pooled, chosen = [], {}, {}
for m in METHODS:
    yp_all = np.zeros_like(y_all); pr_all = np.zeros(len(y_all), float)
    for f, fr in folds.items():
        key, rr = pick(fr, m); te = fr["test_idx"]
        yp_all[te] = rr["y_pred"]; pr_all[te] = rr["proba"]
        d = mets(y_all[te], rr["y_pred"], rr["proba"])
        d.update(Method=m, Fold=f + 1, Selected=key, n_features=int(rr["mask"].sum()),
                 FRR=1 - rr["mask"].sum() / N, Time_s=rr["time"], Inner_CV_Acc=rr["inner_cv"],
                 Features=", ".join(np.array(FEATURES)[rr["mask"].astype(bool)]),
                 Model=str(rr["info"].get("estimator", key.split("|")[-1])),
                 Config=json.dumps(rr["info"].get("config", {}), default=str))
        rows.append(d)
    pooled[m] = (yp_all, pr_all)
per_fold = pd.DataFrame(rows)

MET = ["Accuracy", "Precision", "Recall", "F1", "Specificity", "AUC", "MCC", "Kappa"]
agg = per_fold.groupby("Method", sort=False)[MET + ["n_features", "FRR", "Time_s"]].agg(["mean", "std"])

def fmt_table(pct=True):
    t = pd.DataFrame(index=METHODS)
    for c in MET:
        mu, sd = agg[(c, "mean")], agg[(c, "std")]
        s = 100 if (pct and c not in ("MCC", "Kappa")) else 1
        dec = 2 if s == 100 else 3
        t[c] = [f"{mu[i]*s:.{dec}f} ± {sd[i]*s:.{dec}f}" for i in METHODS]
    t["#Features"] = [f"{agg[('n_features','mean')][i]:.1f}" for i in METHODS]
    t["FRR (%)"] = [f"{agg[('FRR','mean')][i]*100:.1f}" for i in METHODS]
    t["Time (s)"] = [f"{agg[('Time_s','mean')][i]:.1f}" for i in METHODS]
    return t
main_table = fmt_table()
print(main_table.to_string())

# ---- Per-classifier tables (Traditional vs PSO vs GA), like Kangra & Singh Tables 3/4 ----
rows = []
for f, fr in folds.items():
    te = fr["test_idx"]
    for k, rr in fr["results"].items():
        if "|" not in k: continue
        fam, cn = k.split("|")
        d = mets(y_all[te], rr["y_pred"], rr["proba"])
        d.update(Family=fam, Classifier=cn, Fold=f + 1, n_features=int(rr["mask"].sum()),
                 Time_s=rr["time"], Unique_evals=rr["info"].get("n_eval", np.nan))
        rows.append(d)
per_clf = pd.DataFrame(rows)
per_clf_mean = per_clf.groupby(["Family", "Classifier"], sort=False)[MET + ["n_features", "Time_s", "Unique_evals"]].mean()
per_clf_std = per_clf.groupby(["Family", "Classifier"], sort=False)[MET].std()

# ---- Feature-selection frequency (stability) ----
freq = pd.DataFrame(0, index=METHODS[1:], columns=FEATURES, dtype=float)
for m in METHODS:
    if m in ("Traditional ML", "AutoML"): continue
    for f, fr in folds.items():
        freq.loc[m] += pick(fr, m)[1]["mask"]
freq = freq.drop(index=[i for i in ["AutoML"] if i in freq.index]) / K

# ---- Friedman test across outer folds ----
acc_mat = per_fold.pivot(index="Fold", columns="Method", values="Accuracy")[METHODS]
try:
    stat, p = friedmanchisquare(*[acc_mat[m].values for m in METHODS])
except Exception:
    stat, p = np.nan, np.nan
ranks = acc_mat.rank(axis=1, ascending=False).mean().sort_values()
stats_txt = (f"Friedman test on outer-fold accuracy ({K} folds x {len(METHODS)} methods): "
             f"chi2 = {stat:.3f}, p = {p:.4f}\nMean ranks (1 = best):\n{ranks.round(2).to_string()}")
print(stats_txt)

# ---- Pooled confusion matrices + classification reports ----
cms, reports = {}, {}
for m in METHODS:
    yp, _ = pooled[m]
    cms[m] = confusion_matrix(y_all, yp)
    reports[m] = classification_report(y_all, yp, target_names=os.environ.get("WAFO_CLASSES", "Negative (0),Positive (1)").split(","), digits=4)
    with open(os.path.join(REP, f"{SHORT[m].replace(' ', '_').replace('+', '_')}.txt"), "w") as fh:
        fh.write(f"Method: {m}\nPooled out-of-fold predictions (5-fold nested CV, n={len(y_all)})\n\n")
        fh.write(f"Confusion matrix [[TN FP],[FN TP]]:\n{cms[m]}\n\n{reports[m]}")
all_rep = "\n".join(f"{'='*70}\n{m}\n{'='*70}\nConfusion matrix [[TN FP],[FN TP]]:\n{cms[m]}\n\n{reports[m]}" for m in METHODS)
open(os.path.join(OUT, "all_classification_reports.txt"), "w").write(all_rep)

# ---- Excel workbook ----
with pd.ExcelWriter(os.path.join(OUT, "WAFO_results.xlsx")) as xw:
    main_table.to_excel(xw, sheet_name="Main_Table")
    agg.round(4).to_excel(xw, sheet_name="Main_Table_numeric")
    per_fold.round(4).to_excel(xw, sheet_name="Per_Fold_All_Methods", index=False)
    per_clf_mean.round(4).to_excel(xw, sheet_name="Per_Classifier_Mean")
    per_clf_std.round(4).to_excel(xw, sheet_name="Per_Classifier_Std")
    freq.round(2).to_excel(xw, sheet_name="Feature_Selection_Freq")
    pd.DataFrame({m: cms[m].ravel() for m in METHODS}, index=["TN", "FP", "FN", "TP"]).to_excel(xw, sheet_name="Confusion_Matrices")
    pd.DataFrame({"Mean rank": ranks}).to_excel(xw, sheet_name="Friedman_Ranks")
open(os.path.join(OUT, "statistics.txt"), "w").write(stats_txt)
main_table.to_csv(os.path.join(OUT, "main_table.csv"))

# %% [markdown]
# ### Figures (300 dpi, thesis-ready)

# %%
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
labels = [SHORT[m] for m in METHODS]

def bar_metric(col, fname, title, pct=True, ylabel=None, log=False):
    mu = agg[(col, "mean")].reindex(METHODS).values * (100 if pct else 1)
    sd = agg[(col, "std")].reindex(METHODS).values * (100 if pct else 1)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    b = ax.bar(labels, mu, yerr=sd, capsize=3, color=COLORS, edgecolor="black", linewidth=0.5)
    sdz = np.nan_to_num(sd)
    for rect, v, e in zip(b, mu, sdz):
        ax.text(rect.get_x() + rect.get_width() / 2, (v + e) * 1.12 if log else v + e + 0.3,
                f"{v:.1f}" if pct or v >= 10 else f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    if log: ax.set_yscale("log")
    elif pct: ax.set_ylim(max(0, np.nanmin(mu - sd) - 8), min(100, np.nanmax(mu + sd) + 6))
    ax.set_ylabel(ylabel or (f"{col} (%)" if pct else col)); ax.set_title(title, fontweight="bold")
    plt.xticks(rotation=25, ha="right"); ax.grid(axis="y", alpha=.3)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)

bar_metric("Accuracy", "fig_accuracy_comparison.png", "Accuracy comparison (mean ± SD, 5-fold nested CV)")
bar_metric("F1", "fig_f1_comparison.png", "F1-score comparison (mean ± SD)")
bar_metric("Recall", "fig_recall_comparison.png", "Recall (sensitivity) comparison (mean ± SD)")
bar_metric("Precision", "fig_precision_comparison.png", "Precision comparison (mean ± SD)")
bar_metric("AUC", "fig_auc_comparison.png", "ROC-AUC comparison (mean ± SD)")
bar_metric("FRR", "fig_feature_reduction_comparison.png", "Feature Reduction Ratio (mean ± SD)", ylabel="FRR (%)")
bar_metric("Time_s", "fig_execution_time_comparison.png", "Total execution time per outer fold (all search + final training)",
           pct=False, ylabel="Seconds (log scale)", log=True)

# grouped multi-metric figure
fig, ax = plt.subplots(figsize=(11, 4.6)); w = 0.2
for j, (c, col) in enumerate(zip(["Accuracy", "Precision", "Recall", "F1"], ["#4C78A8", "#F58518", "#54A24B", "#B279A2"])):
    ax.bar(np.arange(len(METHODS)) + (j - 1.5) * w, agg[(c, "mean")].reindex(METHODS) * 100, w, label=c, color=col, edgecolor="black", lw=.4)
ax.set_xticks(range(len(METHODS))); ax.set_xticklabels(labels, rotation=25, ha="right")
_lo = min(agg[(c, "mean")].min() for c in ["Accuracy", "Precision", "Recall", "F1"]) * 100
ax.set_ylim(max(0, _lo - 10), 100 if _lo > 80 else 90); ax.set_ylabel("Score (%)"); ax.legend(ncol=4, frameon=False, loc="upper left")
ax.set_title("All main metrics per method", fontweight="bold"); ax.grid(axis="y", alpha=.3)
fig.savefig(os.path.join(FIG, "fig_all_metrics_grouped.png")); plt.close(fig)

# confusion matrices: grid + individual
def draw_cm(ax, cm, title):
    ax.imshow(cm, cmap="Blues")
    tot = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / tot:.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * .5 else "black", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(title, fontsize=10, fontweight="bold")
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, m in zip(axes.ravel(), METHODS): draw_cm(ax, cms[m], SHORT[m])
fig.suptitle(f"Confusion matrices (pooled out-of-fold predictions, n = {len(y_all)})", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_confusion_matrices_all.png")); plt.close(fig)
for m in METHODS:
    fig, ax = plt.subplots(figsize=(3.8, 3.4)); draw_cm(ax, cms[m], SHORT[m])
    fig.savefig(os.path.join(CMD, f"cm_{SHORT[m].replace(' ', '_').replace('+', '_')}.png")); plt.close(fig)

# feature-selection frequency heatmap
fig, ax = plt.subplots(figsize=(max(10, 0.55 * N + 3), 3.6))
im = ax.imshow(freq.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(N)); ax.set_xticklabels(FEATURES, rotation=30 if N <= 12 else 60, ha="right", fontsize=10 if N <= 12 else 7)
ax.set_yticks(range(len(freq))); ax.set_yticklabels([SHORT[i] for i in freq.index])
for i in range(freq.shape[0]):
    for j in range(N):
        ax.text(j, i, f"{freq.values[i, j]:.1f}", ha="center", va="center", fontsize=8 if N <= 12 else 6,
                color="white" if freq.values[i, j] > .6 else "black")
plt.colorbar(im, ax=ax, label="Selection frequency across folds")
ax.set_title("Feature selection stability", fontweight="bold")
fig.savefig(os.path.join(FIG, "fig_feature_selection_frequency.png")); plt.close(fig)

# per-classifier: Traditional vs PSO vs GA (accuracy & F1)
for c in ["Accuracy", "F1"]:
    fig, ax = plt.subplots(figsize=(9, 4)); w = .27
    for j, (fam, col) in enumerate(zip(["Traditional", "PSO", "GA"], ["#8c8c8c", "#4C78A8", "#F58518"])):
        v = [per_clf_mean.loc[(fam, cn), c] * 100 for cn in CLFS]
        e = [per_clf_std.loc[(fam, cn), c] * 100 for cn in CLFS]
        ax.bar(np.arange(6) + (j - 1) * w, v, w, yerr=e, capsize=2, label={"Traditional": "All features", "PSO": "PSO-FS", "GA": "GA-FS"}[fam],
               color=col, edgecolor="black", lw=.4)
    _lo = per_clf_mean[c].min() * 100
    ax.set_xticks(range(6)); ax.set_xticklabels(CLFS); ax.set_ylim(max(0, _lo - 12), 100 if _lo > 80 else 90); ax.set_ylabel(f"{c} (%)")
    ax.legend(frameon=False, ncol=3); ax.grid(axis="y", alpha=.3)
    ax.set_title(f"{c} per classifier: with vs. without metaheuristic feature selection", fontweight="bold")
    fig.savefig(os.path.join(FIG, f"fig_per_classifier_{c.lower()}.png")); plt.close(fig)

# convergence curves (fold 1)
fr = folds[0]["results"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for key, col, ls in [("PSO|LR", "#4C78A8", "-"), ("GA|LR", "#F58518", "-"), ("PSO|RF", "#4C78A8", "--"), ("GA|RF", "#F58518", "--")]:
    if key in fr: axes[0].plot(fr[key]["info"]["curve"], color=col, ls=ls, label=key.replace("|", "-FS + "))
axes[0].set_title("Feature-selection wrappers (fold 1)", fontweight="bold")
for key, col in [("Adv PSO+AutoML", "#2E5E99"), ("Adv GA+AutoML", "#C4501B")]:
    axes[1].plot(fr[key]["info"]["curve"], color=col, label=key)
axes[1].set_title("Advanced joint search (fold 1)", fontweight="bold")
for ax in axes: ax.set_xlabel("Iteration / generation"); ax.set_ylabel("Best fitness"); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_convergence_curves.png")); plt.close(fig)

# trade-off: accuracy vs time (bubble = #features)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for m, col in zip(METHODS, COLORS):
    x, yv, s = agg[("Time_s", "mean")][m], agg[("Accuracy", "mean")][m] * 100, agg[("n_features", "mean")][m]
    ax.scatter(x, yv, s=s * 60, color=col, edgecolor="black", alpha=.85, zorder=3)
    ax.annotate(f"{SHORT[m]} ({s:.1f} f)", (x, yv), textcoords="offset points", xytext={"GA": (-95, -14), "PSO": (8, 10)}.get(m, (7, 5)), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("Execution time per fold (s, log)"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy–cost–compactness trade-off (bubble size = #features)", fontweight="bold"); ax.grid(alpha=.3)
fig.savefig(os.path.join(FIG, "fig_tradeoff_accuracy_time_features.png")); plt.close(fig)
print("Report written to", OUT)
