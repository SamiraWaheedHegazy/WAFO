# %% [markdown]
# # Wrapper-based AutoML Optimization Framework (WAFO) — PIMA Indians Diabetes
#
# Eight pipelines are compared under ONE leakage-free protocol (nested 5-fold CV):
#
# | # | Method | What is optimised |
# |---|--------|-------------------|
# | M1 | Traditional ML | 6 classifiers on all 8 features |
# | M2 | PSO-FS | Binary PSO feature selection (wrapper) + each classifier |
# | M3 | GA-FS | Binary GA feature selection (wrapper) + each classifier |
# | M4 | AutoML | FLAML (model selection + HPO) on all features |
# | M5 | Seq PSO→AutoML | PSO selects features, then AutoML on the subset |
# | M6 | Seq GA→AutoML | GA selects features, then AutoML on the subset |
# | M7 | Adv PSO-AutoML | PSO jointly optimises {features, algorithm, hyperparameters} |
# | M8 | Adv GA-AutoML | GA jointly optimises {features, algorithm, hyperparameters} |
#
# Protocol (applies to every method):
# * Outer loop: stratified 5-fold CV (each fold = 80% train / 20% test). Every patient is
#   tested exactly once -> pooled confusion matrix over all 768 records.
# * Everything that "learns" (zero-imputation medians, scaling, feature selection, model
#   choice, hyper-parameters) sees ONLY the outer-train part. Inner 5-fold CV is used as the
#   fitness / selection signal.
# * Physiologically impossible zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI)
#   are treated as missing and imputed with the TRAIN median inside the pipeline.
# * Fitness (all metaheuristics): F = alpha * CV_accuracy + (1-alpha) * (1 - |S|/N), alpha=0.99

# %%
import os, time, json, math, pickle, warnings, itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score)
warnings.filterwarnings("ignore")

# ----------------------------- configuration ---------------------------------
CFG = dict(
    data_path=os.environ.get("WAFO_DATA", "diabetes.csv"),
    out_dir=os.environ.get("WAFO_OUT", "results"),
    seed=int(os.environ.get("WAFO_SEED", 42)),
    outer_folds=5,
    inner_folds=5,
    alpha=float(os.environ.get("WAFO_ALPHA", 0.99)),
    # Binary PSO (feature selection only)
    pso=dict(n_particles=30, n_iter=50, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, v_max=6.0),
    # Binary GA — parameters follow Kangra & Singh (2024), Table 2
    ga=dict(pop_size=100, n_gen=50, p_cross=0.6, p_mut=0.3, tournament=3, elite=2),
    # Joint (advanced) search — same evaluation budget for PSO and GA
    adv_pso=dict(n_particles=15, n_iter=25, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5, v_max=0.3),
    adv_ga=dict(pop_size=15, n_gen=25, p_cross=0.8, p_mut_gene=0.2, sigma=0.15, tournament=3, elite=2),
    automl_budget=float(os.environ.get("WAFO_AUTOML_BUDGET", 60)),  # seconds per FLAML run
)
QUICK = os.environ.get("WAFO_QUICK", "0") == "1"   # fast smoke-test mode
if QUICK:
    CFG.update(outer_folds=2, inner_folds=3, automl_budget=10)
    CFG["pso"].update(n_particles=8, n_iter=5); CFG["ga"].update(pop_size=10, n_gen=5)
    CFG["adv_pso"].update(n_particles=6, n_iter=4); CFG["adv_ga"].update(pop_size=6, n_gen=4)
if os.environ.get("WAFO_DATASET", "pima").lower() in ("wdbc", "parkinson") and not QUICK:
    # 2^30 subsets: equal evaluation budget (600 candidates) for PSO and GA wrappers
    CFG["pso"].update(n_particles=20, n_iter=30); CFG["ga"].update(pop_size=20, n_gen=30)
    CFG["adv_pso"].update(n_particles=20, n_iter=30); CFG["adv_ga"].update(pop_size=20, n_gen=30)
os.makedirs(CFG["out_dir"], exist_ok=True)

# %% [markdown]
# ## 1. Data

# %%
DATASET = os.environ.get("WAFO_DATASET", "pima").lower()
if DATASET == "heart":
    # Statlog (Heart), UCI: 270 x 13, positive class = presence of heart disease
    df = pd.read_csv(os.environ.get("WAFO_DATA", "heart_statlog.csv"))
    FEATURES = [c for c in df.columns if c != "Outcome"]
    X_raw = df[FEATURES].copy().astype(float)
elif DATASET == "parkinson":
    # Parkinson's Disease Classification (Sakar et al., 2019), UCI: 252 subjects x 753 speech features,
    # three recordings per subject averaged per subject so that no patient appears in both training and test folds
    df = pd.read_csv(os.environ.get("WAFO_DATA", "parkinson_subject_mean.csv"))
    FEATURES = [c for c in df.columns if c != "Outcome"]
    X_raw = df[FEATURES].copy().astype(float)
elif DATASET == "wdbc":
    # Breast Cancer Wisconsin (Diagnostic): 569 x 30, positive class = malignant
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer(as_frame=True)
    df = bc.frame.rename(columns={"target": "Outcome"})
    df["Outcome"] = 1 - df["Outcome"]                 # sklearn: 0 = malignant -> recode to 1
    FEATURES = [c for c in df.columns if c != "Outcome"]
    X_raw = df[FEATURES].copy().astype(float)
else:
    df = pd.read_csv(CFG["data_path"])
    FEATURES = [c for c in df.columns if c != "Outcome"]
    ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    X_raw = df[FEATURES].copy().astype(float)
    for c in ZERO_AS_MISSING:
        X_raw.loc[X_raw[c] == 0, c] = np.nan          # imputation itself happens inside the pipeline
df[FEATURES + ["Outcome"]].to_csv(os.path.join(CFG["out_dir"], "dataset_used.csv"), index=False)
X_all = X_raw.values
y_all = df["Outcome"].values
N_FEAT = len(FEATURES)
print(df.shape, "positives:", y_all.sum(), f"({y_all.mean():.1%})")
print("missing (zeros) per column:\n", X_raw.isna().sum())

# %% [markdown]
# ## 2. Classifiers and the AutoML (CASH) search space

# %%
def base_classifiers(seed):
    """The six classical classifiers used by Kangra & Singh (2024)."""
    return {
        "NB": GaussianNB(),
        "SVM": SVC(probability=True, random_state=seed),
        "DT": DecisionTreeClassifier(random_state=seed),
        "KNN": KNeighborsClassifier(),
        "LR": LogisticRegression(max_iter=1000, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
    }

def make_pipe(model):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("clf", model)])

# Joint search space used by the ADVANCED frameworks: algorithm + its hyper-parameters.
# Each hyper-parameter gene g in [0,1] is decoded on a (log-)scale.
def _lin(g, lo, hi): return lo + g * (hi - lo)
def _log(g, lo, hi): return float(10 ** (_lin(g, math.log10(lo), math.log10(hi))))
def _int(g, lo, hi): return int(round(_lin(g, lo, hi)))

CASH_SPACE = [
    ("LR",  lambda h, s: LogisticRegression(C=_log(h[0], 1e-3, 1e2), max_iter=2000, random_state=s),
            lambda h: dict(C=round(_log(h[0], 1e-3, 1e2), 4))),
    ("SVM", lambda h, s: SVC(C=_log(h[0], 1e-2, 1e2), gamma=_log(h[1], 1e-3, 1e0), probability=True, random_state=s),
            lambda h: dict(C=round(_log(h[0], 1e-2, 1e2), 4), gamma=round(_log(h[1], 1e-3, 1e0), 5))),
    ("KNN", lambda h, s: KNeighborsClassifier(n_neighbors=_int(h[0], 3, 51), weights=["uniform", "distance"][int(h[1] > .5)]),
            lambda h: dict(k=_int(h[0], 3, 51), weights=["uniform", "distance"][int(h[1] > .5)])),
    ("DT",  lambda h, s: DecisionTreeClassifier(max_depth=_int(h[0], 2, 12), min_samples_leaf=_int(h[1], 1, 30), random_state=s),
            lambda h: dict(max_depth=_int(h[0], 2, 12), min_samples_leaf=_int(h[1], 1, 30))),
    ("RF",  lambda h, s: RandomForestClassifier(n_estimators=_int(h[0], 50, 200), max_depth=_int(h[1], 3, 15),
                                                min_samples_leaf=_int(h[2], 1, 10), random_state=s, n_jobs=1),
            lambda h: dict(n_estimators=_int(h[0], 50, 200), max_depth=_int(h[1], 3, 15), min_samples_leaf=_int(h[2], 1, 10))),
    ("ET",  lambda h, s: ExtraTreesClassifier(n_estimators=_int(h[0], 50, 200), max_depth=_int(h[1], 3, 15),
                                              min_samples_leaf=_int(h[2], 1, 10), random_state=s, n_jobs=1),
            lambda h: dict(n_estimators=_int(h[0], 50, 200), max_depth=_int(h[1], 3, 15), min_samples_leaf=_int(h[2], 1, 10))),
    ("HGB", lambda h, s: HistGradientBoostingClassifier(learning_rate=_log(h[0], 1e-2, 3e-1), max_depth=_int(h[1], 2, 8),
                                                        max_iter=_int(h[2], 50, 300), random_state=s),
            lambda h: dict(learning_rate=round(_log(h[0], 1e-2, 3e-1), 4), max_depth=_int(h[1], 2, 8), max_iter=_int(h[2], 50, 300))),
]
if os.environ.get("WAFO_EXTRA_LEARNERS", "0") == "1":   # extended learner set (adds Gaussian Naive Bayes)
    CASH_SPACE.append(("NB", lambda h, s: GaussianNB(var_smoothing=_log(h[0], 1e-12, 1e-1)),
                             lambda h: dict(var_smoothing=float(f"{_log(h[0], 1e-12, 1e-1):.2e}"))))
N_HP = 3
# Optional sparse initialisation for high-dimensional data: each feature starts selected with probability INIT_P
INIT_P = float(os.environ.get("WAFO_INIT_P", "0.5"))
def _sparse_feat(rng, shape):
    """Continuous feature genes in [0,1] with P(gene > 0.5) = INIT_P."""
    u = rng.random(shape); on = rng.random(shape) < INIT_P
    return np.where(on, 0.5 + 0.5 * u, 0.5 * u)
DIM_ADV = N_FEAT + 1 + N_HP   # [feature genes | algorithm gene | hyper-parameter genes]

def decode(x):
    x = np.clip(np.asarray(x, float), 0, 1)
    mask = (x[:N_FEAT] > 0.5).astype(int)
    if mask.sum() == 0:
        mask[int(np.argmax(x[:N_FEAT]))] = 1
    m = min(int(x[N_FEAT] * len(CASH_SPACE)), len(CASH_SPACE) - 1)
    h = np.round(x[N_FEAT + 1:], 2)          # 0.01 resolution -> enables caching
    return mask, m, h

# %% [markdown]
# ## 3. Fitness function (shared by all wrappers)

# %%
class Evaluator:
    """Inner-CV fitness with a cache. Counts unique evaluations for fair cost reporting."""
    def __init__(self, X, y, inner_folds, alpha, seed):
        self.X, self.y, self.alpha, self.seed = X, y, alpha, seed
        self.cv = StratifiedKFold(inner_folds, shuffle=True, random_state=seed)
        self.cache, self.n_eval = {}, 0

    def _score(self, model, mask):
        cols = np.flatnonzero(mask)
        if isinstance(model, SVC):
            model = clone(model).set_params(probability=False)
        return cross_val_score(make_pipe(model), self.X[:, cols], self.y, cv=self.cv,
                               scoring="accuracy", n_jobs=1).mean()

    def fitness(self, acc, mask):
        return self.alpha * acc + (1 - self.alpha) * (1 - mask.sum() / len(mask))

    def fs(self, mask, model_name, model):            # feature-selection fitness
        key = ("fs", model_name, tuple(mask))
        if key not in self.cache:
            self.n_eval += 1
            acc = self._score(model, mask)
            self.cache[key] = (self.fitness(acc, mask), acc)
        return self.cache[key]

    def joint(self, x):                                 # advanced (joint) fitness
        mask, m, h = decode(x)
        key = ("joint", tuple(mask), m, tuple(h))
        if key not in self.cache:
            self.n_eval += 1
            acc = self._score(CASH_SPACE[m][1](h, self.seed), mask)
            self.cache[key] = (self.fitness(acc, mask), acc)
        return self.cache[key]

# %% [markdown]
# ## 4. Metaheuristics
# ### 4.1 Binary PSO and Binary GA (feature selection)

# %%
def binary_pso(eval_fn, n, p, rng):
    """Kennedy & Eberhart (1997) binary PSO with sigmoid transfer and linearly decreasing inertia."""
    V = rng.uniform(-1, 1, (p["n_particles"], n))
    X = (rng.random((p["n_particles"], n)) < 0.5).astype(int)
    if INIT_P != 0.5:
        V = V + np.log(INIT_P / (1 - INIT_P)); X = (rng.random(X.shape) < INIT_P).astype(int)
    X[X.sum(1) == 0, 0] = 1
    fit = np.array([eval_fn(x)[0] for x in X])
    pbest, pfit = X.copy(), fit.copy()
    g = int(np.argmax(pfit)); gbest, gfit = pbest[g].copy(), pfit[g]
    curve = [gfit]
    for t in range(p["n_iter"]):
        w = p["w_max"] - (p["w_max"] - p["w_min"]) * t / max(1, p["n_iter"] - 1)
        r1, r2 = rng.random(V.shape), rng.random(V.shape)
        V = w * V + p["c1"] * r1 * (pbest - X) + p["c2"] * r2 * (gbest - X)
        V = np.clip(V, -p["v_max"], p["v_max"])
        X = (rng.random(V.shape) < 1 / (1 + np.exp(-V))).astype(int)
        X[X.sum(1) == 0, rng.integers(0, n)] = 1
        fit = np.array([eval_fn(x)[0] for x in X])
        imp = fit > pfit
        pbest[imp], pfit[imp] = X[imp], fit[imp]
        g = int(np.argmax(pfit))
        if pfit[g] > gfit: gbest, gfit = pbest[g].copy(), pfit[g]
        curve.append(gfit)
    return gbest, gfit, curve

def _tournament(fit, k, rng):
    idx = rng.choice(len(fit), k, replace=False)
    return idx[np.argmax(fit[idx])]

def binary_ga(eval_fn, n, p, rng):
    """Binary GA: tournament selection, uniform crossover, bit-flip mutation, elitism."""
    P = (rng.random((p["pop_size"], n)) < 0.5).astype(int)
    if INIT_P != 0.5: P = (rng.random(P.shape) < INIT_P).astype(int)
    P[P.sum(1) == 0, 0] = 1
    fit = np.array([eval_fn(x)[0] for x in P])
    curve = [fit.max()]
    for _ in range(p["n_gen"]):
        order = np.argsort(-fit)
        new = [P[i].copy() for i in order[:p["elite"]]]
        while len(new) < p["pop_size"]:
            a, b = P[_tournament(fit, p["tournament"], rng)], P[_tournament(fit, p["tournament"], rng)]
            if rng.random() < p["p_cross"]:
                m = rng.random(n) < 0.5
                c1, c2 = np.where(m, a, b), np.where(m, b, a)
            else:
                c1, c2 = a.copy(), b.copy()
            for c in (c1, c2):
                if rng.random() < p["p_mut"]:
                    flip = rng.random(n) < 1.0 / n
                    if not flip.any(): flip[rng.integers(0, n)] = True
                    c[flip] = 1 - c[flip]
                if c.sum() == 0: c[rng.integers(0, n)] = 1
                new.append(c)
        P = np.array(new[:p["pop_size"]])
        fit = np.array([eval_fn(x)[0] for x in P])
        curve.append(max(curve[-1], fit.max()))
    b = int(np.argmax(fit))
    return P[b], fit[b], curve

# %% [markdown]
# ### 4.2 Continuous PSO and real-coded GA (advanced joint search)

# %%
def continuous_pso(eval_fn, d, p, rng):
    X = rng.random((p["n_particles"], d)); V = rng.uniform(-0.1, 0.1, X.shape)
    if INIT_P != 0.5: X[:, :N_FEAT] = _sparse_feat(rng, (len(X), N_FEAT))
    fit = np.array([eval_fn(x)[0] for x in X])
    pbest, pfit = X.copy(), fit.copy()
    g = int(np.argmax(pfit)); gbest, gfit = pbest[g].copy(), pfit[g]
    curve = [gfit]
    for t in range(p["n_iter"]):
        w = p["w_max"] - (p["w_max"] - p["w_min"]) * t / max(1, p["n_iter"] - 1)
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(w * V + p["c1"] * r1 * (pbest - X) + p["c2"] * r2 * (gbest - X), -p["v_max"], p["v_max"])
        X = np.clip(X + V, 0, 1)
        fit = np.array([eval_fn(x)[0] for x in X])
        imp = fit > pfit
        pbest[imp], pfit[imp] = X[imp], fit[imp]
        g = int(np.argmax(pfit))
        if pfit[g] > gfit: gbest, gfit = pbest[g].copy(), pfit[g]
        curve.append(gfit)
    return gbest, gfit, curve

def real_ga(eval_fn, d, p, rng):
    P = rng.random((p["pop_size"], d))
    if INIT_P != 0.5: P[:, :N_FEAT] = _sparse_feat(rng, (len(P), N_FEAT))
    fit = np.array([eval_fn(x)[0] for x in P])
    curve = [fit.max()]
    for _ in range(p["n_gen"]):
        order = np.argsort(-fit)
        new = [P[i].copy() for i in order[:p["elite"]]]
        while len(new) < p["pop_size"]:
            a, b = P[_tournament(fit, p["tournament"], rng)], P[_tournament(fit, p["tournament"], rng)]
            if rng.random() < p["p_cross"]:
                m = rng.random(d) < 0.5
                c1, c2 = np.where(m, a, b), np.where(m, b, a)
            else:
                c1, c2 = a.copy(), b.copy()
            for c in (c1, c2):
                mut = rng.random(d) < p["p_mut_gene"]
                c[mut] += rng.normal(0, p["sigma"], mut.sum())
                new.append(np.clip(c, 0, 1))
        P = np.array(new[:p["pop_size"]])
        fit = np.array([eval_fn(x)[0] for x in P])
        curve.append(max(curve[-1], fit.max()))
    b = int(np.argmax(fit))
    return P[b], fit[b], curve

# %% [markdown]
# ## 5. AutoML engine (FLAML)

# %%
from flaml import AutoML

def run_flaml(Xtr, ytr, budget, seed):
    """Impute/scale on TRAIN only, then FLAML (model selection + HPO, internal 5-fold CV)."""
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    Xt = sc.fit_transform(imp.fit_transform(Xtr))
    aml = AutoML()
    aml.fit(Xt, ytr, task="classification", metric="accuracy", time_budget=budget,
            eval_method="cv", n_splits=5, seed=seed, verbose=0)
    pipe = Pipeline([("imp", imp), ("sc", sc), ("clf", aml)])
    return pipe, aml.best_estimator, aml.best_config, 1 - aml.best_loss

# %% [markdown]
# ## 6. Metrics

# %%
def metrics(y, yp, proba):
    return dict(Accuracy=accuracy_score(y, yp), Precision=precision_score(y, yp, zero_division=0),
                Recall=recall_score(y, yp), F1=f1_score(y, yp),
                Specificity=recall_score(y, yp, pos_label=0), AUC=roc_auc_score(y, proba),
                MCC=matthews_corrcoef(y, yp), Kappa=cohen_kappa_score(y, yp))

def test_eval(pipe, cols, Xte, yte):
    t0 = time.perf_counter()
    yp = pipe.predict(Xte[:, cols]); proba = pipe.predict_proba(Xte[:, cols])[:, 1]
    return yp, proba, time.perf_counter() - t0

# %% [markdown]
# ## 7. The eight methods (one outer fold)

# %%
def run_fold(fold, Xtr, ytr, Xte, yte, seed, log=print):
    part = os.path.join(CFG["out_dir"], f"partial_{fold}.pkl")      # method-level checkpoint
    out = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
    clfs = base_classifiers(seed)
    ev = Evaluator(Xtr, ytr, CFG["inner_folds"], CFG["alpha"], seed)
    full = np.ones(N_FEAT, int)

    def finish(name, model, mask, t_search, info, inner):
        cols = np.flatnonzero(mask)
        t0 = time.perf_counter()
        pipe = model if isinstance(model, Pipeline) else make_pipe(clone(model))
        if not getattr(pipe, "_already_fit", False):
            pipe.fit(Xtr[:, cols], ytr)
        t_fit = time.perf_counter() - t0
        yp, proba, t_pred = test_eval(pipe, cols, Xte, yte)
        out[name] = dict(y_pred=yp, proba=proba, mask=mask.copy(), time=t_search + t_fit,
                         t_search=t_search, t_fit=t_fit, t_pred=t_pred, info=info, inner_cv=inner)
        pickle.dump(out, open(part, "wb"))
        log(f"  [{fold}] {name:<28s} test_acc={accuracy_score(yte, yp):.3f}  k={mask.sum()}  t={t_search + t_fit:.1f}s")

    # ---- M1 Traditional (all features) -------------------------------------
    for cn, clf in clfs.items():
        if f"Traditional|{cn}" in out: continue
        t0 = time.perf_counter(); _, acc = ev.fs(full, cn, clf)
        finish(f"Traditional|{cn}", clf, full, time.perf_counter() - t0, {}, acc)

    # ---- M2 / M3  PSO-FS and GA-FS with every classifier -------------------
    fs_best = {}
    for algo, fn, params in [("PSO", binary_pso, CFG["pso"]), ("GA", binary_ga, CFG["ga"])]:
        best = None
        for cn, clf in clfs.items():
            k = f"{algo}|{cn}"
            if k in out:                                   # resume: rebuild fitness from checkpoint
                r_ = out[k]; fit = CFG["alpha"] * r_["inner_cv"] + (1 - CFG["alpha"]) * (1 - r_["mask"].sum() / N_FEAT)
                if best is None or fit > best[1]: best = (cn, fit, r_["mask"], r_["t_search"])
                continue
            e = Evaluator(Xtr, ytr, CFG["inner_folds"], CFG["alpha"], seed)   # fresh cache = honest timing
            rng = np.random.default_rng(seed + fold)
            t0 = time.perf_counter()
            mask, fit, curve = fn(lambda m: e.fs(np.asarray(m), cn, clf), N_FEAT, params, rng)
            t = time.perf_counter() - t0
            acc = e.fs(mask, cn, clf)[1]
            finish(f"{algo}|{cn}", clf, mask, t, dict(curve=curve, n_eval=e.n_eval), acc)
            if best is None or fit > best[1]:
                best = (cn, fit, mask, t)
        fs_best[algo] = best   # subset chosen by INNER CV (never by test score)

    # ---- M4 AutoML (all features) ------------------------------------------
    if "AutoML" not in out:
      t0 = time.perf_counter()
      pipe, est, conf, cv = run_flaml(Xtr, ytr, CFG["automl_budget"], seed)
      pipe._already_fit = True
      finish("AutoML", pipe, full, time.perf_counter() - t0, dict(estimator=est, config=conf), cv)

    # ---- M5 / M6 Sequential: metaheuristic FS -> AutoML ---------------------
    for algo in ["PSO", "GA"]:
        if f"Seq {algo}+AutoML" in out: continue
        cn, _, mask, t_fs = fs_best[algo]
        cols = np.flatnonzero(mask)
        t0 = time.perf_counter()
        pipe, est, conf, cv = run_flaml(Xtr[:, cols], ytr, CFG["automl_budget"], seed)
        pipe._already_fit = True
        finish(f"Seq {algo}+AutoML", pipe, mask, t_fs + (time.perf_counter() - t0),
               dict(fs_wrapper=cn, estimator=est, config=conf, t_fs=t_fs), cv)

    # ---- M7 / M8 Advanced: joint {features, algorithm, hyper-params} -------
    for algo, fn, params in [("PSO", continuous_pso, CFG["adv_pso"]), ("GA", real_ga, CFG["adv_ga"])]:
        if f"Adv {algo}+AutoML" in out: continue
        e = Evaluator(Xtr, ytr, CFG["inner_folds"], CFG["alpha"], seed)
        rng = np.random.default_rng(seed + fold)
        t0 = time.perf_counter()
        xbest, fit, curve = fn(e.joint, DIM_ADV, params, rng)
        t = time.perf_counter() - t0
        mask, m, h = decode(xbest)
        name, build, show = CASH_SPACE[m]
        finish(f"Adv {algo}+AutoML", build(h, seed), mask, t,
               dict(curve=curve, n_eval=e.n_eval, estimator=name, config=show(h)), e.joint(xbest)[1])
    return out

# %% [markdown]
# ## 8. Outer loop (nested CV)

# %%
def run_all():
    skf = StratifiedKFold(CFG["outer_folds"], shuffle=True, random_state=CFG["seed"])
    only = os.environ.get("WAFO_FOLDS")                 # e.g. "0,2,4" to split work across processes
    only = None if not only else {int(i) for i in only.split(",")}
    logf = open(os.path.join(CFG["out_dir"], "run_log.txt"), "a")
    def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
    for f, (tr, te) in enumerate(skf.split(X_all, y_all)):
        ck = os.path.join(CFG["out_dir"], f"fold_{f}.pkl")
        if (only is not None and f not in only) or os.path.exists(ck): continue
        log(f"=== Outer fold {f + 1}/{CFG['outer_folds']} (train={len(tr)}, test={len(te)}) ===")
        res = run_fold(f, X_all[tr], y_all[tr], X_all[te], y_all[te], CFG["seed"], log)
        pickle.dump(dict(test_idx=te, results=res), open(ck, "wb"))
    return load_folds(CFG["out_dir"])

def load_folds(out_dir):
    import glob
    old = os.path.join(out_dir, "fold_results.pkl")
    if os.path.exists(old): return pickle.load(open(old, "rb"))
    return {int(os.path.basename(p)[5:-4]): pickle.load(open(p, "rb"))
            for p in sorted(glob.glob(os.path.join(out_dir, "fold_*.pkl")))}

if __name__ == "__main__" or "get_ipython" in globals():
    T0 = time.perf_counter()
    FOLDS = run_all()
    print(f"Total wall time: {(time.perf_counter() - T0) / 60:.1f} min")
