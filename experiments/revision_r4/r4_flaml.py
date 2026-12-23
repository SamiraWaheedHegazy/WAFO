# Round-4, comment M4: FLAML-based pipelines (M4 AutoML on all features; M5/M6 Seq PSO/GA-FS -> AutoML) rerun with
# fold-local preprocessing. Run alone (one process; FLAML uses both cores, as in the main runs).
#   R4_MODE = fl    : imputer + scaler refitted inside every FLAML fit (flaml_foldlocal.py)
#           = leaky : the original protocol (imputer + scaler fitted on the outer-training set before FLAML), rerun now
#                     under the same machine load as a same-conditions control
# M5/M6 reuse the feature subsets saved by the main runs (chosen by inner CV); where none were saved
# (Statlog Heart and WDBC, seed 42) only M4 is run. Time budget 60 s per FLAML run, seed = outer seed, as in the main runs.
import os as _o, sys as _s; _s.path[:] = [x for x in _s.path if _o.path.abspath(x or ".") != _o.path.dirname(_o.path.abspath(__file__))]   # this folder holds queue.py, which must not shadow the standard-library module
import os, sys, json, time, pickle, glob
ds, seed, mode, tag = os.environ["R2_DS"], int(os.environ["R2_SEED"]), os.environ["R4_MODE"], os.environ["R2_TAG"]
os.environ.update(WAFO_DATASET=ds, WAFO_SEED=str(seed), WAFO_OUT=f"/tmp/r4f_{tag}")
if ds == "parkinson": os.environ["WAFO_INIT_P"] = "0.1"
ROOT = "/home/claude/wafo"; os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/r4/lib")
import numpy as np, warnings; warnings.filterwarnings("ignore")
import wafo_framework as W, flaml_foldlocal as FL
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, recall_score, roc_auc_score

DIRS = dict(pima={42: "results_official", 7: "results_x_pima_seed7", 2026: "results_x_pima_seed2026"},
            heart={7: "results_x_heart_seed7", 2026: "results_x_heart_seed2026"},
            wdbc={7: "results_x_wdbc_seed7", 2026: "results_x_wdbc_seed2026"},
            parkinson={42: "results_parkinson_sparse", 7: "results_parkinson_sparse_seed7", 2026: "results_parkinson_sparse_seed2026"})
def load(d):
    p = f"{ROOT}/{d}/fold_results.pkl"
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    return {int(os.path.basename(x)[5:-4]): pickle.load(open(x, "rb")) for x in sorted(glob.glob(f"{ROOT}/{d}/fold_*.pkl"))}
saved = load(DIRS[ds][seed]) if seed in DIRS[ds] else None
BUDGET = W.CFG["automl_budget"]
OUT = f"{ROOT}/r4/out"; path = f"{OUT}/{tag}.json"
res = json.load(open(path)) if os.path.exists(path) else dict(tag=tag, dataset=ds, seed=seed, mode=mode, budget=BUDGET, folds={})

def run(Xtr, ytr, Xte):
    t0 = time.perf_counter(); FL.FIT_LOG.clear()
    if mode == "fl":
        a, el = FL.fold_local_automl()
        a.fit(Xtr, ytr, task="classification", metric="accuracy", time_budget=BUDGET, eval_method="cv", n_splits=5,
              seed=seed, verbose=0, estimator_list=el)
        yp, pr = a.predict(Xte), a.predict_proba(Xte)[:, 1]
        best, conf, inner = a.best_estimator, a.best_config, 1 - a.best_loss
        fits = len(FL.FIT_LOG); rows = sorted(set(FL.FIT_LOG))
    else:
        pipe, best, conf, inner = W.run_flaml(Xtr, ytr, BUDGET, seed)
        yp, pr = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]; fits, rows = None, None
    return dict(learner=best, config={k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in conf.items()},
                inner=float(inner), time=time.perf_counter() - t0, fits=fits, fit_rows=rows), yp, pr

skf = StratifiedKFold(5, shuffle=True, random_state=seed)
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    if str(f) in res["folds"]: continue
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    rec = {}
    methods = [("AutoML", np.ones(W.N_FEAT, int))]
    if saved is not None:
        assert list(np.asarray(saved[f]["test_idx"])) == list(te), "outer split differs from the saved run"
        for algo in ("PSO", "GA"):
            methods.append((f"Seq {algo}+AutoML", np.asarray(saved[f]["results"][f"Seq {algo}+AutoML"]["mask"], int)))
    for name, mask in methods:
        cols = np.flatnonzero(mask)
        info, yp, pr = run(Xtr[:, cols], ytr, Xte[:, cols])
        r = dict(k=int(mask.sum()), acc=accuracy_score(yte, yp), bacc=balanced_accuracy_score(yte, yp), mcc=matthews_corrcoef(yte, yp),
                 sens=recall_score(yte, yp), spec=recall_score(yte, yp, pos_label=0), auroc=roc_auc_score(yte, pr),
                 y_pred=[int(v) for v in yp], **info)
        if saved is not None:
            o = saved[f]["results"][name]; r["orig_acc"] = accuracy_score(yte, o["y_pred"]); r["orig_inner"] = float(o["inner_cv"])
            r["orig_learner"] = str(o["info"].get("estimator"))
        rec[name] = r
        print(tag, f, name, f"acc={r['acc']:.3f}", r["learner"], f"t={r['time']:.0f}s", flush=True)
    rec["test_idx"] = te.tolist(); res["folds"][str(f)] = rec
    json.dump(res, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)
res["done"] = True; json.dump(res, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)
print("done", tag, flush=True)
