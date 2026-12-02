# Comparison with newer metaheuristics (GWO, WOA) and TPOT on PIMA, same outer folds as the main run (seed 42).
# GWO-FS / WOA-FS: feature selection wrappers for the 6 base classifiers (30 agents x 50 iterations, like PSO-FS).
# WAFO-GWO / WAFO-WOA: the joint WAFO encoding searched by GWO / WOA (15 x 25, like WAFO-PSO/GA).
# TPOT: evolutionary AutoML (pipelines may include feature selectors), 60-s budget per fold.
import os, sys, time, pickle, numpy as np
sys.path.insert(0, os.environ.get("WAFO_ROOT", ".")); os.chdir(os.environ.get("WAFO_ROOT", "."))
os.environ.setdefault("WAFO_OUT", os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "tmp_sota")
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
OUT = os.environ.get("SOTA_OUT", os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "sota"); os.makedirs(OUT, exist_ok=True)

def _init(rng, n, d):
    X = rng.random((n, d))
    if W.INIT_P != 0.5:                       # sparse initialisation of the feature genes (high-dimensional data)
        k = min(d, W.N_FEAT); X[:, :k] = W._sparse_feat(rng, (n, k))
    return X

def gwo(eval_fn, d, p, rng):
    X = _init(rng, p["n"], d); fit = np.array([eval_fn(x)[0] for x in X]); curve = [fit.max()]
    best_x, best_f = X[np.argmax(fit)].copy(), fit.max()
    for t in range(p["T"]):
        a = 2 - 2 * t / max(1, p["T"] - 1); lead = X[np.argsort(-fit)[:3]]
        new = np.zeros_like(X)
        for L in lead:
            A = a * (2 * rng.random(X.shape) - 1); C = 2 * rng.random(X.shape)
            new += L - A * np.abs(C * L - X)
        X = np.clip(new / 3, 0, 1); fit = np.array([eval_fn(x)[0] for x in X])
        if fit.max() > best_f: best_f, best_x = fit.max(), X[np.argmax(fit)].copy()
        curve.append(best_f)
    return best_x, best_f, curve

def woa(eval_fn, d, p, rng):
    X = _init(rng, p["n"], d); fit = np.array([eval_fn(x)[0] for x in X]); curve = [fit.max()]
    best_x, best_f = X[np.argmax(fit)].copy(), fit.max()
    for t in range(p["T"]):
        a = 2 - 2 * t / max(1, p["T"] - 1)
        for i in range(len(X)):
            A = a * (2 * rng.random(d) - 1); C = 2 * rng.random(d)
            if rng.random() < 0.5:
                ref = best_x if np.all(np.abs(A) < 1) else X[rng.integers(len(X))]
                X[i] = ref - A * np.abs(C * ref - X[i])
            else:
                l = rng.uniform(-1, 1); X[i] = np.abs(best_x - X[i]) * np.exp(l) * np.cos(2 * np.pi * l) + best_x
        X = np.clip(X, 0, 1); fit = np.array([eval_fn(x)[0] for x in X])
        if fit.max() > best_f: best_f, best_x = fit.max(), X[np.argmax(fit)].copy()
        curve.append(best_f)
    return best_x, best_f, curve

def to_mask(x):
    m = (np.asarray(x) > 0.5).astype(int)
    if m.sum() == 0: m[int(np.argmax(x))] = 1
    return m

def run_tpot(Xtr, ytr, Xte, seed):
    from tpot import TPOTClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    pre = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]).fit(Xtr)
    from dask.distributed import Client, LocalCluster
    cluster = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None); client = Client(cluster)
    try:
        t = TPOTClassifier(max_time_mins=1, max_eval_time_mins=0.5, cv=5, scorers=["accuracy"], scorers_weights=[1], n_jobs=1, random_state=seed, verbose=0, client=client)
        t.fit(pre.transform(Xtr), ytr)
    finally:
        client.close(); cluster.close()
    return t.predict(pre.transform(Xte)), str(t.fitted_pipeline_)[:300]

if __name__ == "__main__":
    FS = dict(n=30, T=50); ADV = dict(n=15, T=25)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    only = os.environ.get("SOTA_FOLDS"); only = None if not only else {int(i) for i in only.split(",")}
    methods = os.environ.get("SOTA_METHODS", "GWO-FS,WOA-FS,WAFO-GWO,WAFO-WOA,TPOT,WAFO-GA").split(",")
    for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
        if only is not None and f not in only: continue
        ck = f"{OUT}/fold_{f}.pkl"; res = pickle.load(open(ck, "rb")) if os.path.exists(ck) else {}
        Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
        clfs = W.base_classifiers(42)
        for name, fn in [("GWO-FS", gwo), ("WOA-FS", woa)]:
            if name not in methods or name in res: continue
            t0 = time.perf_counter(); best = None
            for cn, clf in clfs.items():
                e = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], 42); rng = np.random.default_rng(42 + f)
                x, fit, _ = fn(lambda v: e.fs(to_mask(v), cn, clf), W.N_FEAT, FS, rng); m = to_mask(x); acc = e.fs(m, cn, clf)[1]
                if best is None or fit > best[0]: best = (fit, cn, m, acc)
            _, cn, m, acc = best; cols = np.flatnonzero(m)
            p = W.make_pipe(clfs[cn]).fit(Xtr[:, cols], ytr); yp = p.predict(Xte[:, cols])
            res[name] = dict(y_pred=yp, test_idx=te, nf=int(m.sum()), model=cn, time=time.perf_counter() - t0, inner=acc)
            pickle.dump(res, open(ck, "wb")); print(f, name, round(accuracy_score(yte, yp), 4), cn, int(m.sum()), round(res[name]["time"]), flush=True)
        for name, fn in [("WAFO-GWO", gwo), ("WAFO-WOA", woa), ("WAFO-GA", None)]:
            if name not in methods or name in res: continue
            t0 = time.perf_counter(); e = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], 42); rng = np.random.default_rng(42 + f)
            x, fit, _ = (fn(e.joint, W.DIM_ADV, ADV, rng) if fn else W.real_ga(e.joint, W.DIM_ADV, W.CFG["adv_ga"], rng)); mask, mi, h = W.decode(x); nm, build, show = W.CASH_SPACE[mi]
            cols = np.flatnonzero(mask); p = W.make_pipe(build(h, 42)).fit(Xtr[:, cols], ytr); yp = p.predict(Xte[:, cols])
            res[name] = dict(y_pred=yp, test_idx=te, nf=int(mask.sum()), model=nm, time=time.perf_counter() - t0, inner=e.joint(x)[1], n_eval=e.n_eval)
            pickle.dump(res, open(ck, "wb")); print(f, name, round(accuracy_score(yte, yp), 4), nm, int(mask.sum()), round(res[name]["time"]), flush=True)
        if "TPOT" in methods and "TPOT" not in res:
            t0 = time.perf_counter()
            try:
                yp, pipe = run_tpot(Xtr, ytr, Xte, 42)
                res["TPOT"] = dict(y_pred=yp, test_idx=te, nf=W.N_FEAT, model=pipe, time=time.perf_counter() - t0)
                pickle.dump(res, open(ck, "wb")); print(f, "TPOT", round(accuracy_score(yte, yp), 4), pipe[:80], round(res["TPOT"]["time"]), flush=True)
            except Exception as ex:
                print(f, "TPOT failed:", repr(ex)[:300], flush=True)
