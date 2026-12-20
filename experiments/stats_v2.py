# Revised statistics (supervisor comments 1-2): no Friedman test; every fold-level comparison uses the
# corrected resampled t-test (Nadeau & Bengio), which accounts for the dependence between overlapping folds;
# significance level 0.05; Holm correction across the six comparisons of each WAFO variant per dataset.
import json, os, sys, numpy as np, pandas as pd
from scipy.stats import t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ni_lib import frame, M, DELTA, RHO
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj
def ct(d):  # corrected resampled t on paired differences d (n folds)
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1 / n + RHO) * d.var(ddof=1)); return d.mean(), se, n
out = {}
for ds in ["pima", "heart", "wdbc", "parkinson"]:
    df = frame(ds)
    acc = df.pivot_table(index=["seed", "fold"], columns="method", values="acc")[M].dropna()
    nf = df.pivot_table(index=["seed", "fold"], columns="method", values="nf")[M]
    tm = df.pivot_table(index=["seed", "fold"], columns="method", values="time")[M]
    R = {"n": len(acc), "acc": {}}
    for w in ("Adv GA+AutoML", "Adv PSO+AutoML"):
        rows = []
        for m in M[:6]:
            mu, se, n = ct(acc[w] - acc[m]); tq = tdist.ppf(0.975, n - 1)
            p_sup = 2 * tdist.sf(abs(mu / se), n - 1); p_ni = tdist.sf((mu + DELTA) / se, n - 1)
            rows.append(dict(vs=m, diff=mu, ci_lo=mu - tq * se, ci_hi=mu + tq * se, p_two_sided=p_sup, p_noninferior=p_ni))
        for k in ("p_two_sided", "p_noninferior"):
            a = holm([r[k] for r in rows]); [r.__setitem__(k + "_holm", float(v)) for r, v in zip(rows, a)]
        R["acc"][w] = rows
    k = nf["Adv GA+AutoML"].values; N = nf["Traditional ML"].values
    mu, se, n = ct(N - k); R["features"] = dict(mean_k=k.mean(), N=N.mean(), reduction_pct=100 * (1 - k.mean() / N.mean()), p=2 * tdist.sf(abs(mu / se), n - 1))
    pt = []
    for m in ("Seq GA+AutoML", "Seq PSO+AutoML"):
        mu, se, n = ct(tm[m] - tm["Adv GA+AutoML"]); pt.append(dict(vs=m, wafo=tm["Adv GA+AutoML"].mean(), other=tm[m].mean(), ratio=tm[m].mean() / tm["Adv GA+AutoML"].mean(), p=2 * tdist.sf(abs(mu / se), n - 1)))
    for r, a in zip(pt, holm([r["p"] for r in pt])): r["p_holm"] = float(a)
    R["time"] = pt
    out[ds] = R
    print("=====", ds, "n =", R["n"])
    print(pd.DataFrame(R["acc"]["Adv GA+AutoML"]).round(4).to_string())
    print("features", {k: round(v, 5) for k, v in R["features"].items()}); print("time", [(r["vs"], round(r["ratio"], 2), round(r["p"], 5), round(r["p_holm"], 5)) for r in pt])
json.dump(out, open(os.path.join(os.environ.get("WAFO_ROOT", "."), "results", "stats_v2.json"), "w"), indent=1, default=float)
