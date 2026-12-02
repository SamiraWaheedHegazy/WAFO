# Repeated CV (3 seeds x 5 folds) on PIMA: per-method accuracy, Friedman, corrected resampled t-test, McNemar per seed
import os, glob, json, pickle, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, t as tdist, binomtest, rankdata
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef
B = os.environ.get("WAFO_ROOT", ".") + "/"
METHODS = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
def load(d):
    p = os.path.join(d, "fold_results.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    return {int(os.path.basename(x)[5:-4]): pickle.load(open(x, "rb")) for x in sorted(glob.glob(d + "/fold_*.pkl"))}
def pick(fr, m):
    r = fr["results"]
    if m in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[m]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}; return c[max(c, key=lambda k: c[k]["inner_cv"])]
    return r[m]
y = pd.read_csv(B + "diabetes.csv")["Outcome"].values
runs = [(42, B + "results_official"), (7, B + "results_x_pima_seed7"), (2026, B + "results_x_pima_seed2026")]
rows, pooled = [], {}
for seed, d in runs:
    F = load(d)
    if len(F) < 5: print("incomplete", d, len(F))
    complete = len(F) == 5
    for m in METHODS:
        yp = np.zeros_like(y)
        for f, fr in F.items():
            r = pick(fr, m); te = fr["test_idx"]; yp[te] = r["y_pred"]
            rows.append(dict(seed=seed, fold=f, method=m, acc=accuracy_score(y[te], r["y_pred"]) * 100,
                             rec=recall_score(y[te], r["y_pred"]) * 100, f1=f1_score(y[te], r["y_pred"]) * 100,
                             mcc=matthews_corrcoef(y[te], r["y_pred"]), nf=int(r["mask"].sum())))
        if complete: pooled[(seed, m)] = yp
df = pd.DataFrame(rows); seeds = sorted(df.seed.unique()); K = len(df[["seed", "fold"]].drop_duplicates())
summ = df.groupby("method").agg(acc=("acc", "mean"), acc_sd=("acc", "std"), rec=("rec", "mean"), f1=("f1", "mean"), mcc=("mcc", "mean"), nf=("nf", "mean")).reindex(METHODS)
piv = df.pivot_table(index=["seed", "fold"], columns="method", values="acc")[METHODS]
fr = friedmanchisquare(*[piv[m].values for m in METHODS])
ranks = piv.apply(lambda r: pd.Series(rankdata(-r.values), index=METHODS), axis=1).mean()
# corrected resampled t-test (Nadeau & Bengio 2003), WAFO-GA vs others; test/train ratio = 1/4
tt = []
for m in METHODS:
    if m == "Adv GA+AutoML": continue
    dlt = (piv["Adv GA+AutoML"] - piv[m]).values; n = len(dlt); var = dlt.var(ddof=1)
    tval = dlt.mean() / np.sqrt((1 / n + 0.25) * var) if var > 0 else np.nan
    p = 2 * tdist.sf(abs(tval), n - 1)
    mc = []
    for s in [s for s in seeds if (s, m) in pooled]:
        a = pooled[(s, "Adv GA+AutoML")] == y; b = pooled[(s, m)] == y; n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
        mc.append(binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0)
    tt.append(dict(method=m, diff=dlt.mean(), t=tval, p=p, mcnemar_p=[round(x, 4) for x in mc]))
out = dict(seeds=[int(s) for s in seeds], K=K, mcnemar_seeds=sorted({int(k[0]) for k in pooled}), summary=summ.reset_index().to_dict("records"),
           friedman=dict(chi2=fr.statistic, p=fr.pvalue), ranks=ranks.to_dict(), ttest=tt,
           per_seed=df.groupby(["seed", "method"]).acc.mean().unstack().reindex(columns=METHODS).to_dict("index"))
json.dump(out, open(B + "exp2/seeds.json", "w"), indent=1, default=float)
print(summ.round(2)); print("Friedman", fr); print(ranks.round(2)); print(pd.DataFrame(tt))
print(pd.DataFrame(out["per_seed"]).T.round(2))
