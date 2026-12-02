import os
import sys, glob, pickle, json, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef
B = os.environ.get("WAFO_ROOT", ".") + "/"; DS = sys.argv[1]
if DS == "heart": y = pd.read_csv(B + "heart_statlog.csv")["Outcome"].values
elif DS == "parkinson": y = pd.read_csv(B + "parkinson_subject_mean.csv")["Outcome"].values
else:
    from sklearn.datasets import load_breast_cancer; y = 1 - load_breast_cancer().target
F = {int(p.split("_")[-1][:-4]): pickle.load(open(p, "rb")) for p in glob.glob(f"{B}exp2/sota_{DS}/fold_*.pkl")}
def pooled(m):
    yp = np.zeros_like(y)
    for f in F: yp[F[f][m]["test_idx"]] = F[f][m]["y_pred"]
    return yp
ref = pooled("WAFO-GA"); rows = []
for m in ["GWO-FS", "WOA-FS", "WAFO-GWO", "WAFO-WOA", "TPOT", "WAFO-GA"]:
    folds = [F[f][m] for f in sorted(F) if m in F[f]]
    if len(folds) < 5: rows.append(dict(method=m, folds=len(folds))); continue
    acc = [accuracy_score(y[r["test_idx"]], r["y_pred"]) * 100 for r in folds]; yp = pooled(m)
    a = ref == y; b = yp == y; n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    rows.append(dict(method=m, folds=5, acc=np.mean(acc), acc_sd=np.std(acc, ddof=1), rec=recall_score(y, yp) * 100, f1=f1_score(y, yp) * 100,
                     mcc=matthews_corrcoef(y, yp), nf=np.mean([r["nf"] for r in folds]), time=np.mean([r["time"] for r in folds]),
                     models=[str(r["model"])[:40] for r in folds], fold_acc=acc,
                     mcnemar_vs_wafoga=(binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0) if m != "WAFO-GA" else None))
json.dump(rows, open(f"{B}exp2/sota_{DS}.json", "w"), indent=1, default=float)
print(pd.DataFrame(rows).drop(columns=["models", "fold_acc"], errors="ignore").round(3).to_string())
