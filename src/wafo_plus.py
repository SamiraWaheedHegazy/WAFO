# %% [markdown]
# # WAFO+ — extending the advanced joint wrapper with imbalance handling and decision threshold
#
# Motivation (from the main experiment and the replication study): every method reached only
# ~53-58% recall on PIMA (35% positives), while SMOTE-ENN *inside the training folds* raised recall
# to ~80% in the leakage-free replication of Karuppasamy et al.  WAFO+ lets the metaheuristic decide
# these choices jointly with features, algorithm and hyper-parameters.
#
# Solution vector (dimension 8 + 1 + 3 + 1 + 1 = 14):
#   [feature genes | algorithm gene | 3 hyper-parameter genes | resampling gene | threshold gene]
#   resampling gene -> {None, RandomOverSampler, SMOTE, SMOTE-ENN}   (applied to training folds only)
#   threshold gene  -> decision threshold t in [0.25, 0.75] on the positive-class score
#
# Ablation (all inside the SAME nested 5-fold CV and the same outer splits as the main experiment):
#   A0  Adv WAFO (from main run)          fitness = accuracy
#   A1  + resampling gene                 fitness = accuracy, t fixed at 0.5
#   A2  + resampling + threshold genes    fitness = accuracy
#   A3  WAFO+ (full)                      fitness = MCC  (balanced objective, Chicco & Jurman 2020)
# Every variant is run with PSO and with GA.

# %%
import os, time, pickle, glob
import numpy as np, pandas as pd
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, matthews_corrcoef
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.combine import SMOTEENN

OUT = os.environ.get("WAFO_PLUS_OUT", "results_plus"); os.makedirs(OUT, exist_ok=True)
N = W.N_FEAT
SAMPLERS = [("None", None), ("ROS", RandomOverSampler), ("SMOTE", SMOTE), ("SMOTE-ENN", SMOTEENN)]
DIM_PLUS = N + 1 + W.N_HP + 2
ALL_VARIANTS = {"A3": dict(threshold=True, objective="mcc"),      # full WAFO+ first
                "A1": dict(threshold=False, objective="acc"),
                "A2": dict(threshold=True, objective="acc")}
_sel = os.environ.get("WAFO_VARIANTS")
VARIANTS = {k: v for k, v in ALL_VARIANTS.items() if not _sel or k in _sel.split(",")}

RES = float(os.environ.get("WAFO_PLUS_RES", 0.05))   # hyper-parameter gene resolution (20 levels)

def decode_plus(x):
    mask, m, h = W.decode(x[:N + 1 + W.N_HP])
    x = np.clip(np.asarray(x, float), 0, 1)
    h = np.round(np.round(np.asarray(h) / RES) * RES, 2)
    s = min(int(x[N + 1 + W.N_HP] * len(SAMPLERS)), len(SAMPLERS) - 1)
    t = round(0.25 + 0.5 * float(x[N + 2 + W.N_HP]), 2)
    return mask, m, h, s, t

def build(m, h, s, seed):
    est = W.CASH_SPACE[m][1](h, seed)
    if isinstance(est, SVC): est.set_params(probability=False)      # scores via sigmoid(decision)
    steps = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    if SAMPLERS[s][1] is not None: steps.append(("rs", SAMPLERS[s][1](random_state=seed)))
    return ImbPipeline(steps + [("clf", est)])

def scores(pipe, X):
    if hasattr(pipe, "predict_proba") and not isinstance(pipe.steps[-1][1], SVC):
        return pipe.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-pipe.decision_function(X)))

class PlusEvaluator:
    """Inner-CV fitness. Out-of-fold scores are cached per (S, A, lambda, sampler);
    the threshold is applied afterwards, so tuning t costs no extra model fits."""
    def __init__(self, X, y, seed, threshold, objective, alpha=W.CFG["alpha"]):
        self.X, self.y, self.seed, self.thr, self.obj, self.alpha = X, y, seed, threshold, objective, alpha
        self.cv = list(StratifiedKFold(W.CFG["inner_folds"], shuffle=True, random_state=seed).split(X, y))
        self.cache, self.n_fit = {}, 0

    def oof(self, mask, m, h, s):
        key = (tuple(mask), m, tuple(h), s)
        if key not in self.cache:
            self.n_fit += 1; cols = np.flatnonzero(mask); sc = np.zeros(len(self.y))
            for tr, va in self.cv:
                p = build(m, h, s, self.seed).fit(self.X[tr][:, cols], self.y[tr])
                sc[va] = scores(p, self.X[va][:, cols])
            self.cache[key] = sc
        return self.cache[key]

    def __call__(self, x):
        mask, m, h, s, t = decode_plus(x)
        if not self.thr: t = 0.5
        yp = (self.oof(mask, m, h, s) >= t).astype(int)
        acc = accuracy_score(self.y, yp)
        q = acc if self.obj == "acc" else (matthews_corrcoef(self.y, yp) + 1) / 2
        return self.alpha * q + (1 - self.alpha) * (1 - mask.sum() / N), acc

def run_one(f, tr, te, v, algo, log):
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    seed, cfg = W.CFG["seed"], ALL_VARIANTS[v]
    fn, params = (W.continuous_pso, W.CFG["adv_pso"]) if algo == "PSO" else (W.real_ga, W.CFG["adv_ga"])
    ev = PlusEvaluator(Xtr, ytr, seed, **cfg)
    t0 = time.perf_counter()
    xb, fit, curve = fn(ev, DIM_PLUS, params, np.random.default_rng(seed + f))
    mask, m, h, s, t = decode_plus(xb)
    if not cfg["threshold"]: t = 0.5
    cols = np.flatnonzero(mask)
    pipe = build(m, h, s, seed).fit(Xtr[:, cols], ytr)
    t_all = time.perf_counter() - t0
    sc = scores(pipe, Xte[:, cols]); yp = (sc >= t).astype(int)
    log(f"  [{f}] {v} {algo:<4s} acc={accuracy_score(yte, yp):.3f} rec={yp[yte == 1].mean():.3f} "
        f"k={mask.sum()} {W.CASH_SPACE[m][0]}/{SAMPLERS[s][0]}/t={t} evals={ev.n_fit} time={t_all:.0f}s")
    return dict(y_pred=yp, proba=sc, mask=mask, time=t_all, inner_cv=ev(xb)[1],
                info=dict(curve=curve, n_eval=ev.n_fit, estimator=W.CASH_SPACE[m][0],
                          config=W.CASH_SPACE[m][2](h), sampler=SAMPLERS[s][0], threshold=t))

def run_all_plus():
    """One checkpoint file per (fold, variant, algorithm): safe to interrupt and resume."""
    skf = StratifiedKFold(W.CFG["outer_folds"], shuffle=True, random_state=W.CFG["seed"])
    only = os.environ.get("WAFO_FOLDS"); only = None if not only else {int(i) for i in only.split(",")}
    logf = open(os.path.join(OUT, "run_log.txt"), "a")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    splits = list(skf.split(W.X_all, W.y_all))
    for v in VARIANTS:
        for f, (tr, te) in enumerate(splits):
            if only is not None and f not in only: continue
            for algo in ["PSO", "GA"]:
                ck = os.path.join(OUT, f"run_{f}_{v}_{algo}.pkl")
                if os.path.exists(ck): continue
                pickle.dump(dict(test_idx=te, result=run_one(f, tr, te, v, algo, log)), open(ck, "wb"))

def load_plus(out=OUT):
    """Returns {fold: {"test_idx":..., "results": {"A3 PSO": ..., ...}}} from per-run checkpoints."""
    folds = {}
    for p in sorted(glob.glob(os.path.join(out, "run_*.pkl"))):
        _, f, v, algo = os.path.basename(p)[:-4].split("_"); d = pickle.load(open(p, "rb"))
        folds.setdefault(int(f), dict(test_idx=d["test_idx"], results={}))["results"][f"{v} {algo}"] = d["result"]
    return folds

if __name__ == "__main__" or "get_ipython" in globals():
    T0 = time.perf_counter(); run_all_plus(); print(f"WAFO+ wall time: {(time.perf_counter() - T0) / 60:.1f} min")
