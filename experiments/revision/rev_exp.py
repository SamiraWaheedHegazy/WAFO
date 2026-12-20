# Revision experiments for the external paper (supervisor edits 4, 10, 3-bias, 11).
# Runs ONLY the joint WAFO search (WAFO-PSO, WAFO-GA) under the same nested 5x5 CV,
# fold split and per-fold RNG seeds as the main framework, for a given alpha and learner order.
# Usage: REV_DS=pima REV_ALPHA=0.95 [REV_PERM=6,5,4,3,2,1,0] python rev_exp.py
import os, sys, json, time
ROOT = os.environ.get("WAFO_ROOT", ".")   # folder that holds wafo_framework.py and the data
ds = os.environ["REV_DS"]; alpha = float(os.environ["REV_ALPHA"]); perm = os.environ.get("REV_PERM", "")
seed = os.environ.get("REV_SEED", "42"); data = os.environ.get("REV_DATA", "")
tag = f"{ds}_a{alpha}" + (f"_perm{perm.replace(',', '')}" if perm else "") + (f"_{os.environ['REV_TAG']}" if os.environ.get("REV_TAG") else "") + (f"_s{seed}" if seed != "42" else "")
OUT = os.path.join(ROOT, "results", "revision"); os.makedirs(OUT, exist_ok=True)
LOCK = f"{OUT}/{tag}.lock"
if os.path.exists(LOCK): print("skip (running or done elsewhere)", tag); sys.exit(0)
open(LOCK, "w").write(str(os.getpid()))
os.environ.update(WAFO_DATASET=ds, WAFO_ALPHA=str(alpha), WAFO_OUT=f"/tmp/rev_{tag}", WAFO_SEED=seed)
if data: os.environ["WAFO_DATA"] = data
if ds == "parkinson": os.environ["WAFO_INIT_P"] = "0.1"
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, matthews_corrcoef, recall_score

if perm:
    order = [int(i) for i in perm.split(",")]
    W.CASH_SPACE[:] = [W.CASH_SPACE[i] for i in order]

ACTIVE = dict(LR=["C"], SVM=["C", "gamma"], KNN=["n_neighbors", "weights"], DT=["max_depth", "min_samples_leaf"],
              RF=["n_estimators", "max_depth", "min_samples_leaf"], ET=["n_estimators", "max_depth", "min_samples_leaf"],
              HGB=["learning_rate", "max_depth", "max_iter"])

class CountingEvaluator(W.Evaluator):
    """Same fitness and cache as the framework; additionally counts calls and unique *effective* pipelines."""
    def __init__(self, *a):
        super().__init__(*a); self.calls = 0; self.canon = set(); self.learner_hits = {}
    def joint(self, x):
        self.calls += 1
        mask, m, h = W.decode(x)
        name, build, _ = W.CASH_SPACE[m]
        prm = build(h, self.seed).get_params()
        self.canon.add((tuple(mask), name, tuple(prm[k] for k in ACTIVE[name])))
        self.learner_hits[name] = self.learner_hits.get(name, 0) + 1
        return super().joint(x)

skf = StratifiedKFold(5, shuffle=True, random_state=W.CFG["seed"])
res = {"dataset": ds, "alpha": alpha, "perm": perm, "init_p": W.INIT_P, "n_feat": W.N_FEAT,
       "budget": dict(pso=W.CFG["adv_pso"], ga=W.CFG["adv_ga"]), "folds": {}}
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    r = {}
    for algo, fn, prm in [("WAFO-PSO", W.continuous_pso, W.CFG["adv_pso"]), ("WAFO-GA", W.real_ga, W.CFG["adv_ga"])]:
        e = CountingEvaluator(Xtr, ytr, 5, alpha, W.CFG["seed"]); rng = np.random.default_rng(W.CFG["seed"] + f)
        t0 = time.perf_counter(); x, fit, curve = fn(e.joint, W.DIM_ADV, prm, rng); t = time.perf_counter() - t0
        mask, m, h = W.decode(x); name, build, show = W.CASH_SPACE[m]; cols = np.flatnonzero(mask)
        pipe = W.make_pipe(build(h, W.CFG["seed"])).fit(Xtr[:, cols], ytr); yp = pipe.predict(Xte[:, cols])
        r[algo] = dict(acc=accuracy_score(yte, yp), mcc=matthews_corrcoef(yte, yp), recall=recall_score(yte, yp),
                       k=int(mask.sum()), learner=name, config=show(h), inner_acc=e.joint(x)[1], fitness=float(fit),
                       t_search=t, calls=e.calls - 1, n_eval=e.n_eval, n_effective=len(e.canon),
                       learner_hits=e.learner_hits, curve=[float(c) for c in curve], mask=cols.tolist())
        print(tag, f, algo, f"acc={r[algo]['acc']:.3f} k={r[algo]['k']} {name} t={t:.0f}s calls={e.calls-1} "
              f"uniq={e.n_eval} eff={len(e.canon)}", flush=True)
    res["folds"][f] = r
    json.dump(res, open(f"{OUT}/{tag}.json", "w"), indent=1, default=str)
print("done", tag)
