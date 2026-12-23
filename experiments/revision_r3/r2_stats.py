# Round-2 statistics from the SAVED main-run results (3 seeds x 5 outer folds per dataset); nothing is re-run.
# Outputs r2/stats/: metrics_per_fold.csv, metrics_summary.csv, pairwise.csv, feature_reduction.csv,
#                    stability.csv, selection_frequency.csv, seq_mismatch.csv, pareto.csv
import os, sys, glob, json, pickle, itertools, numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score)
B = os.environ.get("WAFO_ROOT", "/home/claude/wafo") + "/"
sys.path.insert(0, B + "exp2"); from ni_lib import RUNS, ylab, pick, load, M
OUT = B + "r2/stats/"; os.makedirs(OUT, exist_ok=True)
RHO = 0.25   # n_test / n_train for 5-fold CV (Nadeau & Bengio correction)
NFEAT = dict(pima=8, heart=13, wdbc=30, parkinson=753)
LAB = {"Traditional ML": "M1", "PSO": "M2", "GA": "M3", "AutoML": "M4", "Seq PSO+AutoML": "M5", "Seq GA+AutoML": "M6",
       "Adv PSO+AutoML": "M7 WAFO-PSO", "Adv GA+AutoML": "M8 WAFO-GA"}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj

def ct(d):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1 / n + RHO) * d.var(ddof=1)); return d.mean(), se, n

# ---------------------------------------------------------------- per-fold metrics for all 8 pipelines
rows, masks, seqinfo = [], [], []
for ds in RUNS:
    y = ylab(ds)
    for seed, d in RUNS[ds]:
        if d.startswith("XL:"):   # Heart and WDBC, seed 42: per-fold metrics saved in the result workbook (no probabilities)
            x = pd.read_excel(B + "results_base/" + d[3:], sheet_name="Per_Fold_All_Methods")
            for _, r in x.iterrows():
                rows.append(dict(dataset=ds, seed=seed, fold=int(r["Fold"]) - 1, method=r["Method"], acc=r["Accuracy"], sens=r["Recall"],
                                 spec=r["Specificity"], prec=r["Precision"], f1=r["F1"], mcc=r["MCC"], auroc=r["AUC"],
                                 bacc=(r["Recall"] + r["Specificity"]) / 2, auprc=np.nan, k=int(r["n_features"]), prev_test=np.nan))
                sel = str(r.get("Selected", ""))
                if r["Method"] in ("Adv GA+AutoML", "Adv PSO+AutoML") and sel and sel != "nan":
                    masks.append(dict(dataset=ds, seed=seed, fold=int(r["Fold"]) - 1, method=r["Method"], mask=sel))
            continue
        F = load(B + d)
        for f, fr in F.items():
            te = fr["test_idx"]; yt = y[te]
            for m in M:
                r = pick(fr["results"], m); yp = np.asarray(r["y_pred"]); pr = np.asarray(r["proba"])
                rows.append(dict(dataset=ds, seed=seed, fold=f, method=m, acc=accuracy_score(yt, yp), sens=recall_score(yt, yp),
                                 spec=recall_score(yt, yp, pos_label=0), prec=precision_score(yt, yp, zero_division=0),
                                 f1=f1_score(yt, yp), mcc=matthews_corrcoef(yt, yp), bacc=balanced_accuracy_score(yt, yp),
                                 auroc=roc_auc_score(yt, pr), auprc=average_precision_score(yt, pr), k=int(np.asarray(r["mask"]).sum()),
                                 prev_test=yt.mean()))
                if m in ("Adv GA+AutoML", "Adv PSO+AutoML"):
                    masks.append(dict(dataset=ds, seed=seed, fold=f, method=m, mask=",".join(map(str, np.flatnonzero(r["mask"])))))
                if m.startswith("Seq "):
                    seqinfo.append(dict(dataset=ds, seed=seed, fold=f, method=m, fs_wrapper=r["info"].get("fs_wrapper"),
                                        automl_estimator=r["info"].get("estimator"), acc=accuracy_score(yt, yp)))
        # majority-class baseline on the same folds
        for f, fr in F.items():
            yt = y[fr["test_idx"]]; tr = np.setdiff1d(np.arange(len(y)), fr["test_idx"]); maj = int(y[tr].mean() >= 0.5)
            yp = np.full(len(yt), maj)
            rows.append(dict(dataset=ds, seed=seed, fold=f, method="Majority class", acc=accuracy_score(yt, yp), sens=recall_score(yt, yp),
                             spec=recall_score(yt, yp, pos_label=0), prec=precision_score(yt, yp, zero_division=0), f1=f1_score(yt, yp, zero_division=0),
                             mcc=0.0, bacc=0.5, auroc=0.5, auprc=yt.mean(), k=0, prev_test=yt.mean()))
    if ds in ("heart", "wdbc"):   # majority baseline for seed 42 from the class counts of the same split
        from sklearn.model_selection import StratifiedKFold
        X0 = np.zeros((len(y), 1))
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X0, y)):
            yt = y[te]; maj = int(y[tr].mean() >= 0.5); yp = np.full(len(yt), maj)
            rows.append(dict(dataset=ds, seed=42, fold=f, method="Majority class", acc=accuracy_score(yt, yp), sens=recall_score(yt, yp),
                             spec=recall_score(yt, yp, pos_label=0), prec=precision_score(yt, yp, zero_division=0), f1=f1_score(yt, yp, zero_division=0),
                             mcc=0.0, bacc=0.5, auroc=0.5, auprc=yt.mean(), k=0, prev_test=yt.mean()))
P = pd.DataFrame(rows); P.to_csv(OUT + "metrics_per_fold.csv", index=False)
MET = ["acc", "bacc", "sens", "spec", "prec", "f1", "mcc", "auroc", "auprc"]
S = P.groupby(["dataset", "method"])[MET + ["k"]].agg(["mean", "std", "count"]); S.to_csv(OUT + "metrics_summary.csv")

# ---------------------------------------------------------------- pairwise: each WAFO variant vs the six other pipelines
pw = []
for ds in RUNS:
    A = P[P.dataset == ds].pivot_table(index=["seed", "fold"], columns="method", values="acc") * 100
    Mc = P[P.dataset == ds].pivot_table(index=["seed", "fold"], columns="method", values="mcc")
    for w in ("Adv GA+AutoML", "Adv PSO+AutoML"):
        block = []
        for m in M[:6]:
            mu, se, n = ct(A[w] - A[m]); df = n - 1
            r = dict(dataset=ds, wafo=LAB[w], vs=LAB[m], n=n, diff=mu, se=se, ci_lo=mu - tdist.ppf(.975, df) * se, ci_hi=mu + tdist.ppf(.975, df) * se,
                     lower95_one_sided=mu - tdist.ppf(.95, df) * se, p_sup=2 * tdist.sf(abs(mu / se), df))
            for dlt in (1, 2, 3): r[f"p_ni{dlt}"] = tdist.sf((mu + dlt) / se, df)
            mm, sm, _ = ct(Mc[w] - Mc[m]); r.update(mcc_diff=mm, mcc_p=2 * tdist.sf(abs(mm / sm), df))
            block.append(r)
        for k in ["p_sup", "p_ni1", "p_ni2", "p_ni3", "mcc_p"]:
            for r, a in zip(block, holm([r[k] for r in block])): r[k + "_holm"] = a
        for dlt in (1, 2, 3):   # intersection-union test: non-inferior to all six jointly iff max raw p < 0.05
            for r in block: r[f"iut_ni{dlt}_p"] = max(q[f"p_ni{dlt}"] for q in block)
        pw += block
PW = pd.DataFrame(pw); PW.to_csv(OUT + "pairwise.csv", index=False)

# ---------------------------------------------------------------- feature reduction per WAFO variant (vs all N features)
fr_rows = []
for ds in RUNS:
    for w in ("Adv GA+AutoML", "Adv PSO+AutoML"):
        k = P[(P.dataset == ds) & (P.method == w)].sort_values(["seed", "fold"])["k"].values.astype(float); N = NFEAT[ds]
        red = 100 * (1 - k / N); mu, se, n = ct(red); df = n - 1
        seed42 = P[(P.dataset == ds) & (P.method == w) & (P.seed == 42)]["k"].mean()
        fr_rows.append(dict(dataset=ds, method=LAB[w], N=N, mean_k=k.mean(), sd_k=k.std(ddof=1), reduction_pct=mu, ci_lo=mu - tdist.ppf(.975, df) * se,
                            ci_hi=mu + tdist.ppf(.975, df) * se, p=2 * tdist.sf(abs(mu / se), df), mean_k_seed42=seed42,
                            reduction_seed42=100 * (1 - seed42 / N), comparator="all N features (M1, M4)"))
pd.DataFrame(fr_rows).to_csv(OUT + "feature_reduction.csv", index=False)

# ---------------------------------------------------------------- stability of the selected subsets across outer folds
MK = pd.DataFrame(masks); st_rows, freq_rows = [], []
names = dict(pima=list(pd.read_csv(B + "diabetes.csv").columns[:-1]), heart=list(pd.read_csv(B + "heart_statlog.csv").drop(columns="Outcome").columns),
             parkinson=list(pd.read_csv(B + "parkinson_subject_mean.csv").drop(columns="Outcome").columns))
from sklearn.datasets import load_breast_cancer; names["wdbc"] = list(load_breast_cancer().feature_names)
def to_set(s, ds):
    s = str(s)
    if all(c.isdigit() or c == "," for c in s.replace(" ", "")): return set(int(v) for v in s.replace(" ", "").split(",") if v != "")
    return set(names[ds].index(v.strip()) for v in s.split(";" if ";" in s else ",") if v.strip() in names[ds])
for (ds, w), g in MK.groupby(["dataset", "method"]):
    sets = [to_set(s, ds) for s in g["mask"]]
    J = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if len(a | b)]
    st_rows.append(dict(dataset=ds, method=LAB[w], n_subsets=len(sets), jaccard_mean=np.mean(J), jaccard_sd=np.std(J, ddof=1)))
    cnt = np.zeros(NFEAT[ds])
    for s in sets:
        for i in s: cnt[i] += 1
    for i in np.argsort(-cnt)[:15]: freq_rows.append(dict(dataset=ds, method=LAB[w], feature=names[ds][i], freq=cnt[i] / len(sets)))
pd.DataFrame(st_rows).to_csv(OUT + "stability.csv", index=False); pd.DataFrame(freq_rows).to_csv(OUT + "selection_frequency.csv", index=False)

# ---------------------------------------------------------------- sequential hybrids: classifier used for FS vs model chosen by AutoML
FAM = dict(lrl1="LR", lrl2="LR", rf="RF", kneighbor="KNN", svc="SVM", extra_tree="ET", lgbm="GBM", xgboost="GBM", xgb_limitdepth="GBM",
           histgb="GBM", catboost="GBM", sgd="LR")
SQ = pd.DataFrame(seqinfo); SQ["automl_family"] = SQ["automl_estimator"].map(lambda e: FAM.get(e, e)); SQ["mismatch"] = SQ["fs_wrapper"] != SQ["automl_family"]
SQ.to_csv(OUT + "seq_mismatch.csv", index=False)

# ---------------------------------------------------------------- Pareto frontier: mean accuracy (max) vs mean % features used (min)
par = []
for ds in RUNS:
    g = P[(P.dataset == ds) & (P.method != "Majority class")].groupby("method").agg(acc=("acc", "mean"), acc_sd=("acc", "std"), k=("k", "mean"))
    g["pct_features"] = 100 * g["k"] / NFEAT[ds]
    for m, r in g.iterrows():
        dom = ((g["acc"] >= r["acc"]) & (g["pct_features"] <= r["pct_features"]) & ((g["acc"] > r["acc"]) | (g["pct_features"] < r["pct_features"]))).any()
        par.append(dict(dataset=ds, method=LAB.get(m, m), acc=100 * r["acc"], acc_sd=100 * r["acc_sd"], pct_features=r["pct_features"], pareto_optimal=not dom))
pd.DataFrame(par).to_csv(OUT + "pareto.csv", index=False)
print("done")
