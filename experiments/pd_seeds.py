import os, glob, pickle, json, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, t as tdist, rankdata
from sklearn.metrics import accuracy_score, matthews_corrcoef, balanced_accuracy_score
B = os.environ.get("WAFO_ROOT", ".") + "/"; y = pd.read_csv(B + "parkinson_subject_mean.csv")["Outcome"].values
M = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
def pick(r, m):
    if m in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[m]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}; return c[max(c, key=lambda k: c[k]["inner_cv"])]
    return r[m]
rows = []
for seed, d in [(42, "results_parkinson_sparse"), (7, "results_parkinson_sparse_seed7"), (2026, "results_parkinson_sparse_seed2026")]:
    F = {int(os.path.basename(p)[5:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(B + d + "/fold_*.pkl"))}
    for f, fr in F.items():
        te = fr["test_idx"]
        for m in M:
            r = pick(fr["results"], m); yp = r["y_pred"]
            rows.append(dict(seed=seed, fold=f, method=m, acc=accuracy_score(y[te], yp) * 100, bacc=balanced_accuracy_score(y[te], yp) * 100,
                             mcc=matthews_corrcoef(y[te], yp), nf=int(r["mask"].sum())))
df = pd.DataFrame(rows)
summ = df.groupby("method").agg(acc=("acc", "mean"), acc_sd=("acc", "std"), bacc=("bacc", "mean"), mcc=("mcc", "mean"), nf=("nf", "mean")).reindex(M)
out = {}
for metric in ("acc", "bacc"):
    piv = df.pivot_table(index=["seed", "fold"], columns="method", values=metric)[M].dropna()
    fr = friedmanchisquare(*[piv[m].values for m in M]); ranks = piv.apply(lambda r: pd.Series(rankdata(-r.values), index=M), axis=1).mean()
    tt = []
    for m in M[:-1]:
        dl = (piv["Adv GA+AutoML"] - piv[m]).values; n = len(dl); v = dl.var(ddof=1); tv = dl.mean() / np.sqrt((1 / n + 0.25) * v)
        tt.append(dict(method=m, diff=dl.mean(), p=2 * tdist.sf(abs(tv), n - 1)))
    out[metric] = dict(K=len(piv), friedman=dict(chi2=fr.statistic, p=fr.pvalue), ranks=ranks.to_dict(), ttest=tt)
    print(metric, "K", len(piv), fr); print(ranks.round(2).to_string()); print(pd.DataFrame(tt).round(3).to_string())
out["summary"] = summ.reset_index().to_dict("records"); out["per_seed"] = df.groupby(["seed", "method"]).acc.mean().unstack().reindex(columns=M).to_dict("index")
json.dump(out, open(B + "exp2/pd_seeds.json", "w"), indent=1, default=float)
print(summ.round(2)); print(pd.DataFrame(out["per_seed"]).T.round(2).to_string())
