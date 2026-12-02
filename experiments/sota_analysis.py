import os
import glob, pickle, json, numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef
B = os.environ.get("WAFO_ROOT", ".") + "/"
y = pd.read_csv(B + "diabetes.csv")["Outcome"].values
F = {int(p.split("_")[-1][:-4]): pickle.load(open(p, "rb")) for p in glob.glob(B + "exp2/sota/fold_*.pkl")}
O = pickle.load(open(B + "results_official/fold_results.pkl", "rb"))
ref = np.zeros_like(y)
for fr in O.values(): ref[fr["test_idx"]] = fr["results"]["Adv GA+AutoML"]["y_pred"]
rows = []
for m in ["GWO-FS", "WOA-FS", "WAFO-GWO", "WAFO-WOA", "TPOT"]:
    folds = [F[f][m] for f in sorted(F) if m in F[f]]
    if len(folds) < 5: rows.append(dict(method=m, folds=len(folds))); continue
    acc = [accuracy_score(y[r["test_idx"]], r["y_pred"]) * 100 for r in folds]
    yp = np.zeros_like(y)
    for r in folds: yp[r["test_idx"]] = r["y_pred"]
    a = ref == y; b = yp == y; n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    rows.append(dict(method=m, folds=5, acc=np.mean(acc), acc_sd=np.std(acc, ddof=1), rec=recall_score(y, yp) * 100, f1=f1_score(y, yp) * 100,
                     mcc=matthews_corrcoef(y, yp), nf=np.mean([r["nf"] for r in folds]), time=np.mean([r["time"] for r in folds]),
                     models=[str(r["model"])[:40] for r in folds], mcnemar_vs_wafoga=binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0))
json.dump(rows, open(B + "exp2/sota.json", "w"), indent=1, default=float)
print(pd.DataFrame(rows).drop(columns=["models"], errors="ignore").round(3).to_string())
