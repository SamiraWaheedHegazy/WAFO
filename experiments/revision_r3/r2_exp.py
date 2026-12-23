# Round-2 revision experiments (independent review, Dec 2026). One run = one configuration on the 5 outer folds
# of one seed, with exactly the main protocol: same StratifiedKFold split, same per-fold RNG seed (seed + fold),
# same inner 5-fold CV, same budget P(T+1). Results are saved after every fold; a rerun resumes.
#
# Environment:
#   R2_DS       pima | heart | wdbc | parkinson
#   R2_SEED     42 | 7 | 2026
#   R2_ENGINE   pso | ga | rs              (rs = random search with the same budget and initialisation)
#   R2_VARIANT  full | A1 | A2 | A3 | A4 | argmax | lexi | mcc
#       full   : the WAFO vector (features + learner + 3 shared hyperparameter genes)
#       A1     : feature selection only; fixed learner = Random Forest with default settings
#       A2     : feature selection + learner selection; every learner with default settings
#       A3     : feature selection + tuning of the fixed Random Forest (its three genes)
#       A4     : learner selection + tuning on ALL features (feature genes ignored)
#       argmax : order-free learner encoding: 7 learner genes, learner = argmax (D = N + 10)
#       lexi   : lexicographic fitness: accuracy first, then fewer features (alpha = 1 - 1e-6)
#       mcc    : fitness quality Q = (MCC + 1)/2 instead of accuracy, alpha = 0.99
#   R2_INIT_P   initial feature density (default 0.5; Parkinson's main setting 0.1)
#   R2_PERM     learner order, e.g. "3,0,6,2,5,1,4" (indices into the original order)
#   R2_CANON    1 = cache keyed on the decoded pipeline (feature subset, learner, active hyperparameters)
#   R2_TAG      name of the run (output file out/<tag>.json)
import os, sys, json, time, resource
ROOT = os.environ.get("WAFO_ROOT", "/home/claude/wafo")
ds, seed = os.environ["R2_DS"], int(os.environ.get("R2_SEED", "42"))
engine, variant = os.environ.get("R2_ENGINE", "ga"), os.environ.get("R2_VARIANT", "full")
init_p = float(os.environ.get("R2_INIT_P", "0.1" if ds == "parkinson" else "0.5"))
perm, canon = os.environ.get("R2_PERM", ""), os.environ.get("R2_CANON", "0") == "1"
tag = os.environ["R2_TAG"]
OUT = os.path.join(ROOT, "r2", "out"); os.makedirs(OUT, exist_ok=True)
os.environ.update(WAFO_DATASET=ds, WAFO_SEED=str(seed), WAFO_INIT_P=str(init_p), WAFO_OUT=f"/tmp/r2_{tag}")
os.chdir(ROOT); sys.path.insert(0, ROOT)
import numpy as np
import wafo_framework as W
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score)

if perm:
    order = [int(i) for i in perm.split(",")]
    W.CASH_SPACE[:] = [W.CASH_SPACE[i] for i in order]
NL = len(W.CASH_SPACE)
ACTIVE = dict(LR=["C"], SVM=["C", "gamma"], KNN=["n_neighbors", "weights"], DT=["max_depth", "min_samples_leaf"],
              RF=["n_estimators", "max_depth", "min_samples_leaf"], ET=["n_estimators", "max_depth", "min_samples_leaf"],
              HGB=["learning_rate", "max_depth", "max_iter"])
DEFAULT = dict(LR=lambda s: LogisticRegression(max_iter=2000, random_state=s), SVM=lambda s: SVC(probability=True, random_state=s),
               KNN=lambda s: KNeighborsClassifier(), DT=lambda s: DecisionTreeClassifier(random_state=s),
               RF=lambda s: RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1),
               ET=lambda s: ExtraTreesClassifier(n_estimators=100, random_state=s, n_jobs=1),
               HGB=lambda s: HistGradientBoostingClassifier(random_state=s))
RF_IDX = [n for n, _, _ in W.CASH_SPACE].index("RF")
N = W.N_FEAT
D = N + NL + W.N_HP if variant == "argmax" else W.DIM_ADV
alpha = 1 - 1e-6 if variant == "lexi" else W.CFG["alpha"]

def decode(x):
    """Returns (mask, learner name, model builder for a given seed, active-parameter key)."""
    x = np.clip(np.asarray(x, float), 0, 1)
    mask = (x[:N] > 0.5).astype(int)
    if mask.sum() == 0: mask[int(np.argmax(x[:N]))] = 1
    if variant == "A4": mask = np.ones(N, int)
    if variant == "argmax":
        m = int(np.argmax(x[N:N + NL])); h = np.round(x[N + NL:], 2)
    else:
        m = min(int(x[N] * NL), NL - 1); h = np.round(x[N + 1:], 2)
    if variant in ("A1", "A3"): m = RF_IDX
    name, build, show = W.CASH_SPACE[m]
    if variant in ("A1", "A2"):
        mk, cfg = (lambda s: DEFAULT[name](s)), dict(default=True)
    else:
        mk, cfg = (lambda s: build(h, s)), show(h)
    return mask, name, mk, cfg, h

class Eval:
    def __init__(self, X, y):
        self.X, self.y = X, y
        self.cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        self.cache, self.n_eval, self.calls, self.eff, self.hits = {}, 0, 0, set(), {}
    def key(self, mask, name, mk, h):
        if canon:
            p = mk(seed).get_params(); act = tuple(p[k] for k in ACTIVE[name]) if variant not in ("A1", "A2") else ()
            return (tuple(mask), name, act)
        return (tuple(mask), name, tuple(h))
    def __call__(self, x):
        self.calls += 1
        mask, name, mk, cfg, h = decode(x)
        model = mk(seed)
        p = model.get_params()
        self.eff.add((tuple(mask), name, tuple(p[k] for k in ACTIVE[name]) if variant not in ("A1", "A2") else ()))
        self.hits[name] = self.hits.get(name, 0) + 1
        k = self.key(mask, name, mk, h)
        if k not in self.cache:
            self.n_eval += 1
            if isinstance(model, SVC): model = clone(model).set_params(probability=False)
            cols = np.flatnonzero(mask)
            if variant == "mcc":
                q = (cross_val_score(W.make_pipe(model), self.X[:, cols], self.y, cv=self.cv, scoring="matthews_corrcoef").mean() + 1) / 2
            else:
                q = cross_val_score(W.make_pipe(model), self.X[:, cols], self.y, cv=self.cv, scoring="accuracy").mean()
            self.cache[k] = (alpha * q + (1 - alpha) * (1 - mask.sum() / N), q)
        return self.cache[k]

def _sparse(rng, shape):
    u = rng.random(shape); on = rng.random(shape) < init_p
    return np.where(on, 0.5 + 0.5 * u, 0.5 * u)

def random_search(ev, d, budget_pop, budget_iter, rng):
    """Same initialisation as the engines (uniform genes; sparse feature genes when init_p != 0.5), same number of calls."""
    n = budget_pop * (budget_iter + 1)
    X = rng.random((n, d))
    if init_p != 0.5: X[:, :N] = _sparse(rng, (n, N))
    best, bf, curve = None, -1, []
    for i, x in enumerate(X):
        f = ev(x)[0]
        if f > bf: best, bf = x.copy(), f
        if (i + 1) % budget_pop == 0: curve.append(bf)
    return best, bf, curve

def run_engine(ev, rng):
    W.INIT_P = init_p
    if engine == "pso": return W.continuous_pso(ev, D, W.CFG["adv_pso"], rng)
    if engine == "ga": return W.real_ga(ev, D, W.CFG["adv_ga"], rng)
    p = W.CFG["adv_ga"]; return random_search(ev, D, p["pop_size"], p["n_gen"], rng)

path = f"{OUT}/{tag}.json"
res = json.load(open(path)) if os.path.exists(path) else dict(tag=tag, dataset=ds, seed=seed, engine=engine, variant=variant,
      init_p=init_p, perm=perm, canon=canon, alpha=alpha, n_feat=N, dim=D, folds={})
skf = StratifiedKFold(5, shuffle=True, random_state=seed)
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    if f >= int(os.environ.get("R2_NFOLDS", "5")): break
    if str(f) in res["folds"]: continue
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    ev = Eval(Xtr, ytr); rng = np.random.default_rng(seed + f)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.perf_counter(); x, fit, curve = run_engine(ev, rng); t = time.perf_counter() - t0
    mask, name, mk, cfg, h = decode(x); cols = np.flatnonzero(mask)
    pipe = W.make_pipe(mk(seed)).fit(Xtr[:, cols], ytr)
    yp = pipe.predict(Xte[:, cols]); pr = pipe.predict_proba(Xte[:, cols])[:, 1]
    res["folds"][str(f)] = dict(
        acc=accuracy_score(yte, yp), bacc=balanced_accuracy_score(yte, yp), sens=recall_score(yte, yp),
        spec=recall_score(yte, yp, pos_label=0), prec=precision_score(yte, yp, zero_division=0), f1=f1_score(yte, yp),
        mcc=matthews_corrcoef(yte, yp), auroc=roc_auc_score(yte, pr), auprc=average_precision_score(yte, pr),
        k=int(mask.sum()), learner=name, config={k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in cfg.items()},
        fitness=float(fit), inner_q=float(ev(x)[1]), t_search=t, calls=ev.calls - 1, n_eval=ev.n_eval, n_effective=len(ev.eff),
        learner_hits=ev.hits, curve=[float(c) for c in curve], mask=cols.tolist(), test_idx=te.tolist(),
        y_pred=yp.tolist(), proba=[float(v) for v in pr], peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    q = res["folds"][str(f)]
    print(f"{tag} fold {f}: acc={q['acc']:.3f} k={q['k']} {name} t={t:.0f}s calls={q['calls']} eval={q['n_eval']} eff={q['n_effective']}", flush=True)
res["done"] = True; json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
print("done", tag, flush=True)
