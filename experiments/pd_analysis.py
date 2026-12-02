import os
import sys, glob, os, pickle, json, numpy as np, pandas as pd
from scipy.stats import binomtest, friedmanchisquare, rankdata
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, balanced_accuracy_score
B = os.environ.get("WAFO_ROOT", ".") + "/"; D = sys.argv[1] if len(sys.argv) > 1 else B + "results_parkinson"
y = pd.read_csv(B + "parkinson_subject_mean.csv")["Outcome"].values
F = {int(os.path.basename(p)[5:-4]): pickle.load(open(p, "rb")) for p in sorted(glob.glob(D + "/fold_*.pkl"))}
M = ["Traditional ML", "PSO", "GA", "AutoML", "Seq PSO+AutoML", "Seq GA+AutoML", "Adv PSO+AutoML", "Adv GA+AutoML"]
def pick(r, m):
    if m in ("Traditional ML", "PSO", "GA"):
        pre = {"Traditional ML": "Traditional", "PSO": "PSO", "GA": "GA"}[m]
        c = {k: v for k, v in r.items() if k.startswith(pre + "|")}; k = max(c, key=lambda k: c[k]["inner_cv"]); return c[k], k.split("|")[1]
    return r[m], r[m]["info"].get("estimator", "")
rows, pooled, fa = [], {}, {}
for m in M:
    yp = np.zeros_like(y); acc = []; nf = []; t = []; mods = []
    for f, fr in F.items():
        r, mod = pick(fr["results"], m); te = fr["test_idx"]; yp[te] = r["y_pred"]
        acc.append(accuracy_score(y[te], r["y_pred"]) * 100); nf.append(int(r["mask"].sum())); t.append(r["time"]); mods.append(str(mod))
    pooled[m] = yp; fa[m] = acc
    rows.append(dict(method=m, acc=np.mean(acc), sd=np.std(acc, ddof=1), bacc=balanced_accuracy_score(y, yp) * 100, rec=recall_score(y, yp) * 100,
                     spec=recall_score(y, yp, pos_label=0) * 100, f1=f1_score(y, yp) * 100, mcc=matthews_corrcoef(y, yp), nf=np.mean(nf), time=np.mean(t), models=mods))
ref = pooled["Adv GA+AutoML"] == y
for r in rows:
    b = pooled[r["method"]] == y; n01 = int((ref & ~b).sum()); n10 = int((~ref & b).sum())
    r["mcnemar_vs_wafoga"] = binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0
piv = pd.DataFrame(fa); fr = friedmanchisquare(*[piv[m] for m in M]); ranks = piv.apply(lambda r: pd.Series(rankdata(-r.values), index=M), axis=1).mean()
for r in rows: r["rank"] = ranks[r["method"]]
json.dump(dict(rows=rows, friedman=dict(chi2=fr.statistic, p=fr.pvalue), folds=len(F)), open(B + "exp2/pd_main.json", "w"), indent=1, default=float)
print(pd.DataFrame(rows).drop(columns="models").round(3).to_string()); print(fr)
for r in rows: print(r["method"], r["models"])
