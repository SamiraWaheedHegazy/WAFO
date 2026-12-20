# Computational cost of WAFO vs pipeline optimisers on ONE outer fold (fold 0, seed 42):
# wall time, number of inner-CV pipeline evaluations, and peak resident memory of the process.
# Each method runs in its own process so that peak memory (ru_maxrss) belongs to that method alone.
# Usage: COST_DS=pima COST_M=WAFO-GA python cost_exp.py
import os, sys, json, time, resource
ROOT = os.environ.get("WAFO_ROOT", ".")   # folder that holds wafo_framework.py and the data
ds, meth = os.environ["COST_DS"], os.environ["COST_M"]
os.environ.update(WAFO_DATASET=ds, WAFO_OUT=f"/tmp/cost_{ds}")
if ds == "parkinson": os.environ["WAFO_INIT_P"] = "0.1"
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
# count every FLAML trial from its training log (config_history keeps only improvements)
from flaml import AutoML as _AML
def run_flaml_logged(Xtr_, ytr_, budget, seed_):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    imp, sc = SimpleImputer(strategy="median"), StandardScaler(); Xt = sc.fit_transform(imp.fit_transform(Xtr_))
    log = f"/tmp/flaml_{ds}_{meth.replace(' ', '_')}.log"
    if os.path.exists(log): os.remove(log)
    aml = _AML(); aml.fit(Xt, ytr_, task="classification", metric="accuracy", time_budget=budget, eval_method="cv", n_splits=5, seed=seed_, verbose=0, log_file_name=log, log_type="all")
    n = sum(1 for _ in open(log)) if os.path.exists(log) else None
    return Pipeline([("imp", imp), ("sc", sc), ("clf", aml)]), n
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # MB (Linux reports kB)
skf = StratifiedKFold(5, shuffle=True, random_state=42); tr, te = next(iter(skf.split(W.X_all, W.y_all)))
Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
base = rss(); seed = 42; out = dict(dataset=ds, method=meth, rss_after_import_mb=base)
t0 = time.perf_counter()
if meth in ("WAFO-PSO", "WAFO-GA"):
    fn, prm = (W.continuous_pso, W.CFG["adv_pso"]) if meth == "WAFO-PSO" else (W.real_ga, W.CFG["adv_ga"])
    e = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], seed); x, _, _ = fn(e.joint, W.DIM_ADV, prm, np.random.default_rng(seed))
    mask, m, h = W.decode(x); cols = np.flatnonzero(mask); pipe = W.make_pipe(W.CASH_SPACE[m][1](h, seed)).fit(Xtr[:, cols], ytr)
    out.update(n_eval=e.n_eval, acc=accuracy_score(yte, pipe.predict(Xte[:, cols])))
elif meth == "FLAML":
    pipe, ntr = run_flaml_logged(Xtr, ytr, W.CFG["automl_budget"], seed)
    out.update(n_eval=ntr, acc=accuracy_score(yte, pipe.predict(Xte)))
elif meth in ("Seq GA+AutoML", "Seq PSO+AutoML"):
    fn, prm = (W.binary_ga, W.CFG["ga"]) if "GA" in meth else (W.binary_pso, W.CFG["pso"])
    best, n = None, 0
    for cn, clf in W.base_classifiers(seed).items():
        e = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], seed)
        mask, fit, _ = fn(lambda q: e.fs(np.asarray(q), cn, clf), W.N_FEAT, prm, np.random.default_rng(seed)); n += e.n_eval
        if best is None or fit > best[0]: best = (fit, mask)
    cols = np.flatnonzero(best[1]); pipe, nf = run_flaml_logged(Xtr[:, cols], ytr, W.CFG["automl_budget"], seed)
    out.update(n_eval=n + nf, n_eval_fs=n, n_eval_automl=nf, acc=accuracy_score(yte, pipe.predict(Xte[:, cols])))
elif meth == "TPOT":
    from dask.distributed import Client, LocalCluster
    from tpot import TPOTClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp, sc = SimpleImputer(strategy="median"), StandardScaler(); Xt = sc.fit_transform(imp.fit_transform(Xtr))
    cl = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None); client = Client(cl)
    t = TPOTClassifier(max_time_mins=1, max_eval_time_mins=0.5, cv=5, scorers=["accuracy"], scorers_weights=[1], n_jobs=1, random_state=seed, verbose=0, client=client)
    t.fit(Xt, ytr); ev = getattr(t, "evaluated_individuals", None)
    out.update(n_eval=None if ev is None else int(len(ev)), acc=accuracy_score(yte, t.predict(sc.transform(imp.transform(Xte)))))
    client.close(); cl.close()
out.update(time_s=time.perf_counter() - t0, peak_rss_mb=rss(), peak_increase_mb=rss() - base)
print(json.dumps(out), flush=True)
os.makedirs(os.path.join(ROOT, "results", "revision"), exist_ok=True)
json.dump(out, open(f"{ROOT}/results/revision/cost_{ds}_{meth.replace(' ', '_').replace('+', 'p')}.json", "w"), default=str)
