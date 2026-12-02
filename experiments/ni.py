# Non-inferiority (margin delta) and 95% CI of WAFO minus comparator, corrected resampled t (Nadeau & Bengio 2003),
# plus Wilcoxon tests for feature count and search time, over the 15 outer folds (3 seeds x 5) of each dataset.
import os, glob, pickle, json, sys, numpy as np, pandas as pd
from scipy.stats import t as tdist, wilcoxon
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef
B = os.environ.get("WAFO_ROOT", ".") + "/"; DELTA = 2.0; RHO = 0.25
M = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
def ylab(ds):
    if ds == "heart": return pd.read_csv(B + "heart_statlog.csv")["Outcome"].values
    if ds == "wdbc":
        from sklearn.datasets import load_breast_cancer; return 1 - load_breast_cancer().target
    if ds == "parkinson": return pd.read_csv(B + "parkinson_subject_mean.csv")["Outcome"].values
    return pd.read_csv(B + "diabetes.csv")["Outcome"].values
def pick(r, m):
    if m in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[m]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}; return c[max(c, key=lambda k: c[k]["inner_cv"])]
    return r[m]
def load(d):
    p = d + "/fold_results.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    return {int(os.path.basename(x)[5:-4]): pickle.load(open(x, "rb")) for x in sorted(glob.glob(d + "/fold_*.pkl"))}
RUNS = {"pima": [(42, "results_official"), (7, "results_x_pima_seed7"), (2026, "results_x_pima_seed2026")],
        "heart": [(42, "XL:Heart_8_Methods_Results.xlsx"), (7, "results_x_heart_seed7"), (2026, "results_x_heart_seed2026")],
        "wdbc": [(42, "XL:WDBC_Results.xlsx"), (7, "results_x_wdbc_seed7"), (2026, "results_x_wdbc_seed2026")],
        "parkinson": [(42, "results_parkinson_sparse"), (7, "results_parkinson_sparse_seed7"), (2026, "results_parkinson_sparse_seed2026")]}
def frame(ds):
    y = ylab(ds); rows = []
    for seed, d in RUNS[ds]:
        if d.startswith("XL:"):
            x = pd.read_excel(B + "results_base/" + d[3:], sheet_name="Per_Fold_All_Methods")
            for _, r in x.iterrows():
                rows.append(dict(seed=seed, fold=int(r["Fold"]) - 1, method=r["Method"], acc=r["Accuracy"] * 100, mcc=r["MCC"], nf=int(r["n_features"]), time=r["Time_s"], bacc=np.nan))
            continue
        F = load(B + d)
        if len(F) < 5: print("incomplete", ds, seed, len(F))
        for f, fr in F.items():
            te = fr["test_idx"]
            for m in M:
                r = pick(fr["results"], m); yp = r["y_pred"]; R = fr["results"]
                fs_tot = lambda a: sum(v["t_search"] for k, v in R.items() if k.startswith(a + "|"))
                if m in ("PSO", "GA"): tm_ = fs_tot(m)
                elif m.startswith("Seq "): a = m.split()[1].split("+")[0]; tm_ = fs_tot(a) + (r["time"] - r["info"]["t_fs"])
                elif m == "Traditional ML": tm_ = sum(v["time"] for k, v in R.items() if k.startswith("Traditional|"))
                else: tm_ = r["time"]
                rows.append(dict(seed=seed, fold=f, method=m, acc=accuracy_score(y[te], yp) * 100, bacc=balanced_accuracy_score(y[te], yp) * 100,
                                 mcc=matthews_corrcoef(y[te], yp), nf=int(r["mask"].sum()), time=tm_))
    return pd.DataFrame(rows)
out = {}
for ds in sys.argv[1:]:
    df = frame(ds); piv = df.pivot_table(index=["seed", "fold"], columns="method", values="acc")[M].dropna(); n = len(piv)
    res = []
    for wafo in ("Adv GA+AutoML", "Adv PSO+AutoML"):
        for m in M[:6]:
            dl = (piv[wafo] - piv[m]).values; mu = dl.mean(); se = np.sqrt((1 / n + RHO) * dl.var(ddof=1))
            tq = tdist.ppf(0.975, n - 1); p_ni = tdist.sf((mu + DELTA) / se, n - 1)
            res.append(dict(wafo=wafo, vs=m, diff=mu, ci_lo=mu - tq * se, ci_hi=mu + tq * se, lower95_one_sided=mu - tdist.ppf(0.95, n - 1) * se, p_noninferior=p_ni))
    nf = df.pivot_table(index=["seed", "fold"], columns="method", values="nf")[M]; tm = df.pivot_table(index=["seed", "fold"], columns="method", values="time")[M]
    extra = dict(n=n, nf_wafoga=nf["Adv GA+AutoML"].mean(), nf_all=nf["Traditional ML"].mean(),
                 p_nf_vs_all=wilcoxon(nf["Adv GA+AutoML"], nf["Traditional ML"]).pvalue,
                 time_wafoga=tm["Adv GA+AutoML"].mean(), time_seqga=tm["Seq GA+AutoML"].mean(), time_seqpso=tm["Seq PSO+AutoML"].mean(),
                 p_time_vs_seqga=wilcoxon(tm["Adv GA+AutoML"], tm["Seq GA+AutoML"]).pvalue, p_time_vs_seqpso=wilcoxon(tm["Adv GA+AutoML"], tm["Seq PSO+AutoML"]).pvalue)
    out[ds] = dict(ni=res, extra=extra)
    print("=====", ds, "folds", n); print(pd.DataFrame(res).round(3).to_string()); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in extra.items()})
json.dump(out, open(B + "exp2/ni_" + "_".join(sys.argv[1:]) + ".json", "w"), indent=1, default=float)
