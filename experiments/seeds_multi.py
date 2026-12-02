# Repeated CV (seed 42 + 7 + 2026) for Heart / WDBC: per-method accuracy, Friedman, corrected resampled t-test
import os, sys, glob, json, pickle, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, t as tdist, rankdata
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef
B = os.environ.get("WAFO_ROOT", ".") + "/"; DS = sys.argv[1]
XL = {"heart": "Heart_8_Methods_Results.xlsx", "wdbc": "WDBC_Results.xlsx"}[DS]
METHODS = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
if DS == "heart": y = pd.read_csv(B + "heart_statlog.csv")["Outcome"].values
else:
    from sklearn.datasets import load_breast_cancer; y = 1 - load_breast_cancer().target
def pick(fr, m):
    r = fr["results"]
    if m in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[m]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}; return c[max(c, key=lambda k: c[k]["inner_cv"])]
    return r[m]
rows = []
x = pd.read_excel(B + "results_base/" + XL, sheet_name="Per_Fold_All_Methods")
for _, r in x.iterrows():
    rows.append(dict(seed=42, fold=int(r["Fold"]) - 1, method=r["Method"], acc=r["Accuracy"] * 100, rec=r["Recall"] * 100,
                     f1=r["F1"] * 100, mcc=r["MCC"], nf=int(r["n_features"])))
for seed in (7, 2026):
    d = f"{B}results_x_{DS}_seed{seed}"
    F = {int(os.path.basename(p)[5:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(d + "/fold_*.pkl"))}
    if len(F) < 5: print("incomplete", d, len(F))
    for f, fr in F.items():
        te = fr["test_idx"]
        for m in METHODS:
            r = pick(fr, m); yp = r["y_pred"]
            rows.append(dict(seed=seed, fold=f, method=m, acc=accuracy_score(y[te], yp) * 100, rec=recall_score(y[te], yp) * 100,
                             f1=f1_score(y[te], yp) * 100, mcc=matthews_corrcoef(y[te], yp), nf=int(r["mask"].sum())))
df = pd.DataFrame(rows)
summ = df.groupby("method").agg(acc=("acc", "mean"), acc_sd=("acc", "std"), rec=("rec", "mean"), f1=("f1", "mean"), mcc=("mcc", "mean"), nf=("nf", "mean")).reindex(METHODS)
piv = df.pivot_table(index=["seed", "fold"], columns="method", values="acc")[METHODS].dropna()
fr = friedmanchisquare(*[piv[m].values for m in METHODS])
ranks = piv.apply(lambda r: pd.Series(rankdata(-r.values), index=METHODS), axis=1).mean()
tt = []
for m in METHODS:
    if m == "Adv GA+AutoML": continue
    dlt = (piv["Adv GA+AutoML"] - piv[m]).values; n = len(dlt); var = dlt.var(ddof=1)
    tval = dlt.mean() / np.sqrt((1 / n + 0.25) * var) if var > 0 else np.nan
    tt.append(dict(method=m, diff=dlt.mean(), t=tval, p=2 * tdist.sf(abs(tval), n - 1) if var > 0 else 1.0))
out = dict(dataset=DS, K=len(piv), summary=summ.reset_index().to_dict("records"), friedman=dict(chi2=fr.statistic, p=fr.pvalue),
           ranks=ranks.to_dict(), ttest=tt, per_seed=df.groupby(["seed", "method"]).acc.mean().unstack().reindex(columns=METHODS).to_dict("index"))
json.dump(out, open(f"{B}exp2/seeds_{DS}.json", "w"), indent=1, default=float)
print(summ.round(2)); print("Friedman", fr); print(ranks.round(2).to_string()); print(pd.DataFrame(tt).round(3))
print(pd.DataFrame(out["per_seed"]).T.round(2))
