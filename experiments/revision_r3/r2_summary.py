# Summarise the round-3 controlled experiments against the saved main runs (same folds, same seeds).
# Output: r2/stats/r2_summary.json and CSV tables in r2/stats/. Only completed runs (done = true) are used.
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import t as tdist
B = "/home/claude/wafo/"; sys.path.insert(0, B + "exp2"); from ni_lib import RUNS, load
OUT = B + "r2/stats/"; os.makedirs(OUT, exist_ok=True)
RHO = 0.25
P = pd.read_csv(OUT + "metrics_per_fold.csv")          # main runs, per fold (r2_stats.py)
MAIN = {"ga": "Adv GA+AutoML", "pso": "Adv PSO+AutoML"}

def runs():
    R = {}
    for p in glob.glob(B + "r2/out/*.json"):
        d = json.load(open(p))
        if d.get("done"): R[d["tag"]] = d
    return R
R = runs()

def folds(d):
    return pd.DataFrame([dict(seed=d["seed"], fold=int(f), **{k: v[k] for k in ("acc", "bacc", "sens", "spec", "mcc", "auroc", "auprc", "k", "fitness", "inner_q", "t_search", "calls", "n_eval", "n_effective", "learner")}) for f, v in d["folds"].items()])

def ctest(a, b):
    """corrected resampled t-test on paired fold values (a - b); returns mean, CI, p."""
    dlt = np.asarray(a, float) - np.asarray(b, float); n = len(dlt)
    if n < 2: return dict(n=n, diff=float(dlt.mean()) if n else np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    se = np.sqrt((1 / n + RHO) * dlt.var(ddof=1))
    if se == 0: return dict(n=n, diff=float(dlt.mean()), lo=float(dlt.mean()), hi=float(dlt.mean()), p=1.0 if dlt.mean() == 0 else 0.0)
    q = tdist.ppf(0.975, n - 1); m = dlt.mean()
    return dict(n=n, diff=float(m), lo=float(m - q * se), hi=float(m + q * se), p=float(2 * tdist.sf(abs(m / se), n - 1)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); a = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); a[i] = run
    return a

def main_folds(ds, engine, seeds=None):
    M = P[(P.dataset == ds) & (P.method == MAIN[engine])][["seed", "fold", "acc", "bacc", "mcc", "k"]].copy()
    M["acc"] *= 100; M["bacc"] *= 100
    return M if seeds is None else M[M.seed.isin(seeds)]

def compare(tags, ds, engine, label):
    """pool the given tags (one per seed) and compare with the main run of the same engine, fold by fold."""
    F = pd.concat([folds(R[t]) for t in tags if t in R], ignore_index=True) if any(t in R for t in tags) else None
    if F is None: return None
    F["acc"] *= 100; F["bacc"] *= 100
    M = main_folds(ds, engine, F.seed.unique()).merge(F, on=["seed", "fold"], suffixes=("_main", "_new"))
    a, k = ctest(M.acc_new, M.acc_main), ctest(M.k_new, M.k_main)
    return dict(label=label, dataset=ds, engine=engine, seeds=sorted(int(s) for s in M.seed.unique()), n_folds=len(M),
                acc_new=float(M.acc_new.mean()), acc_new_sd=float(M.acc_new.std(ddof=1)) if len(M) > 1 else np.nan,
                acc_main=float(M.acc_main.mean()), d_acc=a["diff"], d_acc_lo=a["lo"], d_acc_hi=a["hi"], p_acc=a["p"],
                bacc_new=float(M.bacc_new.mean()), mcc_new=float(M.mcc_new.mean()),
                k_new=float(M.k_new.mean()), k_main=float(M.k_main.mean()), d_k=k["diff"], p_k=k["p"],
                t_new=float(M.t_search.mean()), n_eval_new=float(M.n_eval.mean()), n_eff_new=float(M.n_effective.mean()),
                learners=M.learner.value_counts().to_dict())
DS = ["pima", "heart", "wdbc", "parkinson"]; SEEDS = [42, 7, 2026]
out = {}
# 1. random search vs WAFO-GA and WAFO-PSO (same budget, same initialisation, same folds)
rs = []
for ds in DS:
    for eng in ("ga", "pso"):
        r = compare([f"rs_{ds}_s{s}" for s in SEEDS], ds, eng, f"RS vs WAFO-{eng.upper()}")
        if r: rs.append(r)
out["random_search"] = rs
# 2. ablation A1-A4 vs full WAFO-GA (A5)
ab = []
for ds in DS:
    for A in ("A1", "A2", "A3", "A4"):
        r = compare([f"abl{A}_{ds}_s{s}" for s in SEEDS], ds, "ga", A)
        if r: ab.append(r)
for ds in DS:   # Holm within dataset over the four ablation comparisons
    idx = [i for i, r in enumerate(ab) if r["dataset"] == ds]
    if idx:
        for i, a in zip(idx, holm([ab[i]["p_acc"] for i in idx])): ab[i]["p_acc_holm"] = float(a)
out["ablation"] = ab
# 3. Parkinson's density chosen inside the training data: per outer fold, the run with the best inner fitness
def pd_fold_runs(seed, eng):
    """{p: {fold: dict(fitness, acc, k)}} from saved main runs and new r2 runs."""
    src = {}
    old = {42: {"0.5": "results_parkinson", "0.05": "results_parkinson_p005", "0.2": "results_parkinson_p020", "0.1": "results_parkinson_sparse"},
           7: {"0.1": "results_parkinson_sparse_seed7"}, 2026: {"0.1": "results_parkinson_sparse_seed2026"}}[seed]
    y = pd.read_csv(B + "parkinson_subject_mean.csv")["Outcome"].values
    for p, d in old.items():
        if not os.path.exists(B + d) : continue
        Fd = load(B + d); src[p] = {}
        for f, fr in Fd.items():
            r = fr["results"][MAIN[eng]]
            src[p][int(f)] = dict(fitness=float(max(r["info"]["curve"])), acc=100 * float(np.mean(np.asarray(r["y_pred"]) == y[fr["test_idx"]])), k=int(np.asarray(r["mask"]).sum()))
    for p in ("0.05", "0.2", "0.5"):
        t = f"pdp{p}_{eng}_s{seed}"
        if t in R: src[p] = {int(f): dict(fitness=v["fitness"], acc=100 * v["acc"], k=v["k"]) for f, v in R[t]["folds"].items()}
    return src
dens = []
for eng in ("ga", "pso"):
    for seed in SEEDS:
        src = pd_fold_runs(seed, eng)
        if len(src) < 4: continue
        for f in range(5):
            best = max(src, key=lambda p: src[p][f]["fitness"])
            dens.append(dict(engine=eng, seed=seed, fold=f, chosen_p=best, acc=src[best][f]["acc"], k=src[best][f]["k"], **{f"acc_p{p}": src[p][f]["acc"] for p in src}))
D = pd.DataFrame(dens)
if len(D): D.to_csv(OUT + "parkinson_density_inner.csv", index=False)
out["density"] = [dict(engine=e, n_folds=int(len(g)), acc=float(g.acc.mean()), acc_sd=float(g.acc.std(ddof=1)), k=float(g.k.mean()), chosen=g.chosen_p.value_counts().to_dict()) for e, g in D.groupby("engine")] if len(D) else []
# 4. learner order: five random orders (seed 42) vs original order
od = []
for ds in ("pima", "heart"):
    for eng in ("ga", "pso"):
        tags = [f"ord{i}_{ds}_{eng}_s42" for i in range(1, 6)]
        rows = [compare([t], ds, eng, t) for t in tags if t in R]
        if rows:
            accs = [r["acc_new"] for r in rows]
            od.append(dict(dataset=ds, engine=eng, n_orders=len(rows), acc_orig=rows[0]["acc_main"], acc_orders=accs,
                           acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else np.nan,
                           acc_min=float(min(accs)), acc_max=float(max(accs)), p_acc=[r["p_acc"] for r in rows], k_orders=[r["k_new"] for r in rows]))
out["orders"] = od
# 5. argmax learner encoding, 6. alternative fitness, 7. canonical cache
out["argmax"] = [r for ds in DS for eng in ("ga", "pso") for r in [compare([f"argmax_{ds}_{eng}_s42"], ds, eng, "argmax")] if r]
out["alt_fitness"] = [r for ds in DS for v in ("lexi", "mcc") for r in [compare([f"{v}_{ds}_ga_s42"], ds, "ga", v)] if r]
can = []
for ds in DS:
    for eng in ("ga", "pso"):
        t = f"canon_{ds}_{eng}_s42"
        if t in R:
            c = compare([t], ds, eng, "canonical cache"); can.append(c)
out["canonical"] = can
# 8. test-fold identity check: every r2 run used the same outer folds as the main run
idchk = []
for t, d in R.items():
    if t.startswith(("check", "budget")): continue
    ds, seed = d["dataset"], d["seed"]
    src = dict(RUNS[ds]).get(seed)
    if src is None or src.startswith("XL:"): continue
    Fm = load(B + src)
    same = all(sorted(Fm[int(f)]["test_idx"]) == sorted(v["test_idx"]) for f, v in d["folds"].items() if int(f) in Fm)
    idchk.append(dict(tag=t, same_folds=bool(same)))
out["fold_identity"] = idchk
json.dump(out, open(OUT + "r2_summary.json", "w"), indent=1, default=float)
for k in ("random_search", "ablation", "argmax", "alt_fitness", "canonical"):
    if out[k]: pd.DataFrame(out[k]).drop(columns=["learners"]).to_csv(OUT + f"r2_{k}.csv", index=False)
print({k: len(v) for k, v in out.items()}, "fold identity:", all(x["same_folds"] for x in idchk))
