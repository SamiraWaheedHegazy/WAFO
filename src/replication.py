# %% [markdown]
# # Replication study: the two reference papers under THEIR protocol vs. a leakage-free protocol
#
# * **Kangra & Singh (2024)** — GA feature selection + 6 classifiers on PIMA.
#   Reported protocol: zeros replaced by the column MEAN (whole dataset), 70/30 split,
#   GA (pop 100, 50 generations, crossover 0.6, mutation 0.3, tournament), fitness = accuracy.
#   The paper does not say on which data the GA fitness is computed, so two variants are run:
#   (a) fitness = accuracy on the 30% test split, (b) fitness = 5-fold CV accuracy on the training split.
# * **Karuppasamy et al. (2025), "PGS"** — PSO feature selection + Grid Search + Stacking (LR meta) on PIMA.
#   Reported protocol: z-score normalisation, SMOTE+ENN resampling, then 80/20 split.
#   Resampling BEFORE the split lets synthetic copies of test patients enter training and lets ENN
#   delete "hard" borderline patients from the test set.
# * **WAFO (Adv PSO/GA + AutoML)** is run under each paper's conditions, so the comparison is
#   like-for-like, and under the leakage-free protocol.
#
# Each protocol is repeated over 5 random splits (seeds 0-4); mean ± SD is reported.

# %%
import os, time, warnings
os.environ.setdefault("WAFO_OUT", "results_replication")
import numpy as np, pandas as pd
import wafo_framework as W
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
warnings.filterwarnings("ignore")

OUT = os.environ["WAFO_OUT"]; FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4] if os.environ.get("WAFO_QUICK", "0") != "1" else [0]
raw = pd.read_csv(W.CFG["data_path"])
FEAT = [c for c in raw.columns if c != "Outcome"]
Xraw, y = raw[FEAT].values.astype(float), raw["Outcome"].values
ZCOLS = [FEAT.index(c) for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]]
rows = []
PART = os.environ.get("REPL_PART", "all")            # kangra | karuppasamy | all
def done_seeds(part):
    p = os.path.join(OUT, f"replication_{part}.csv")
    return set(pd.read_csv(p)["Seed"]) if os.path.exists(p) else set()
def flush(part):
    """Append this seed's rows to the part file (checkpoint), then clear the buffer."""
    p = os.path.join(OUT, f"replication_{part}.csv")
    pd.DataFrame(rows).to_csv(p, mode="a", header=not os.path.exists(p), index=False); rows.clear()

def record(paper, protocol, method, seed, yte, yp, proba, mask, t):
    d = W.metrics(yte, yp, proba)
    d.update(Paper=paper, Protocol=protocol, Method=method, Seed=seed, n_test=len(yte),
             n_features=int(np.sum(mask)), Time_s=t)
    rows.append(d)
    print(f"{paper:<11s} {protocol:<28s} {method:<22s} seed={seed} acc={d['Accuracy']:.3f} k={int(np.sum(mask))}", flush=True)

def fit_eval(model, Xtr, ytr, Xte, mask):
    cols = np.flatnonzero(mask); m = clone(model).fit(Xtr[:, cols], ytr)
    return m.predict(Xte[:, cols]), m.predict_proba(Xte[:, cols])[:, 1]

def run_adv(paper, protocol, Xtr, ytr, Xte, yte, seed):
    """WAFO advanced joint search, inner 5-fold CV on the training split only."""
    for algo, fn, params in [("PSO", W.continuous_pso, W.CFG["adv_pso"]), ("GA", W.real_ga, W.CFG["adv_ga"])]:
        ev = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], seed)
        t0 = time.perf_counter()
        xb, _, _ = fn(ev.joint, W.DIM_ADV, params, np.random.default_rng(seed))
        mask, m, h = W.decode(xb)
        pipe = W.make_pipe(W.CASH_SPACE[m][1](h, seed))
        cols = np.flatnonzero(mask); pipe.fit(Xtr[:, cols], ytr)
        record(paper, protocol, f"WAFO Adv {algo}+AutoML", seed, yte, pipe.predict(Xte[:, cols]),
               pipe.predict_proba(Xte[:, cols])[:, 1], mask, time.perf_counter() - t0)

# %% [markdown]
# ## A. Kangra & Singh (2024) protocol

# %%
for seed in (SEEDS if PART in ("kangra", "all") else []):
    if seed in done_seeds("kangra"): continue
    X = Xraw.copy()
    for c in ZCOLS:                                   # mean of the WHOLE column (as in the paper)
        col = X[:, c]; col[col == 0] = col[col != 0].mean()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    full = np.ones(len(FEAT), int)
    for cn, clf in W.base_classifiers(seed).items():
        t0 = time.perf_counter(); yp, pr = fit_eval(clf, Xtr, ytr, Xte, full)
        record("Kangra", "As reported (70/30)", f"{cn} (all features)", seed, yte, yp, pr, full, time.perf_counter() - t0)
        for variant in ["test", "cv"]:
            cache = {}
            def fit_fn(mask, clf=clf, variant=variant):
                k = tuple(mask)
                if k not in cache:
                    if variant == "test":           # selection peeks at the test split
                        acc = W.accuracy_score(yte, fit_eval(clf, Xtr, ytr, Xte, np.asarray(mask))[0])
                    else:
                        acc = cross_val_score(clone(clf), Xtr[:, np.flatnonzero(mask)], ytr,
                                              cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()
                    cache[k] = (acc, acc)
                return cache[k]
            t0 = time.perf_counter()
            mask, _, _ = W.binary_ga(fit_fn, len(FEAT), W.CFG["ga"], np.random.default_rng(seed))
            yp, pr = fit_eval(clf, Xtr, ytr, Xte, mask)
            proto = "As reported, GA fitness on test" if variant == "test" else "As reported, GA fitness on train-CV"
            record("Kangra", proto, f"GA + {cn}", seed, yte, yp, pr, mask, time.perf_counter() - t0)
    run_adv("Kangra", "As reported (70/30)", Xtr, ytr, Xte, yte, seed)
    flush("kangra")

# %% [markdown]
# ## B. Karuppasamy et al. (2025) PGS protocol

# %%
BASE = {"SVM": (SVC(probability=True), {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]}),
        "LR": (LogisticRegression(max_iter=2000), {"C": [0.01, 0.1, 1, 10, 100]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 9, 11, 15], "weights": ["uniform", "distance"]}),
        "DT": (DecisionTreeClassifier(), {"max_depth": [3, 5, 7, 10, None], "min_samples_leaf": [1, 2, 5, 10]})}

def pgs(Xtr, ytr, Xte, yte, seed, protocol, resample_inside):
    """PSO-FS (LR wrapper) -> GridSearch per base learner -> Stacking (LR meta)."""
    pre = [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    smp = [("smoteenn", SMOTEENN(random_state=seed))] if resample_inside else []
    def pipe(est): return ImbPipeline(pre + smp + [("clf", est)])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed); cache = {}
    def fit_fn(mask):
        k = tuple(mask)
        if k not in cache:
            acc = cross_val_score(pipe(LogisticRegression(max_iter=2000)), Xtr[:, np.flatnonzero(mask)], ytr, cv=cv).mean()
            cache[k] = (W.CFG["alpha"] * acc + (1 - W.CFG["alpha"]) * (1 - sum(mask) / len(mask)), acc)
        return cache[k]
    t0 = time.perf_counter()
    mask, _, _ = W.binary_pso(fit_fn, len(FEAT), W.CFG["pso"], np.random.default_rng(seed))
    cols = np.flatnonzero(mask); tuned = []
    for name, (est, grid) in BASE.items():
        gs = GridSearchCV(pipe(est), {f"clf__{k}": v for k, v in grid.items()}, cv=cv, n_jobs=1).fit(Xtr[:, cols], ytr)
        best = clone(est).set_params(**{k.replace("clf__", ""): v for k, v in gs.best_params_.items()})
        tuned.append((name, best))
        record("Karuppasamy", protocol, f"PSO + GS + {name}", seed, yte, gs.predict(Xte[:, cols]),
               gs.predict_proba(Xte[:, cols])[:, 1], mask, time.perf_counter() - t0)
    st = pipe(StackingClassifier(tuned, final_estimator=LogisticRegression(max_iter=2000), cv=5)).fit(Xtr[:, cols], ytr)
    record("Karuppasamy", protocol, "PGS Stacking (proposed)", seed, yte, st.predict(Xte[:, cols]),
           st.predict_proba(Xte[:, cols])[:, 1], mask, time.perf_counter() - t0)

for seed in (SEEDS if PART in ("karuppasamy", "all") else []):
    if seed in done_seeds("karuppasamy"): continue
    # (1) as reported: z-score + SMOTE+ENN on the WHOLE dataset, then 80/20 split
    Xz = StandardScaler().fit_transform(Xraw)
    Xr, yr = SMOTEENN(random_state=seed).fit_resample(Xz, y)
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.20, stratify=yr, random_state=seed)
    pgs(Xtr, ytr, Xte, yte, seed, "As reported (resample->split)", resample_inside=False)
    run_adv("Karuppasamy", "As reported (resample->split)", Xtr, ytr, Xte, yte, seed)
    # (2) leakage-free: split first; imputation, scaling and SMOTE+ENN inside training folds only
    X = Xraw.copy(); X[:, ZCOLS] = np.where(X[:, ZCOLS] == 0, np.nan, X[:, ZCOLS])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    pgs(Xtr, ytr, Xte, yte, seed, "Leakage-free (split->resample)", resample_inside=True)
    run_adv("Karuppasamy", "Leakage-free (split->resample)", Xtr, ytr, Xte, yte, seed)
    flush("karuppasamy")

parts = [os.path.join(OUT, f"replication_{p}.csv") for p in ("kangra", "karuppasamy")]
if all(os.path.exists(p) for p in parts):
    res = pd.concat([pd.read_csv(p) for p in parts])
    res.to_csv(os.path.join(OUT, "replication_raw.csv"), index=False)
    print("rows:", len(res))
