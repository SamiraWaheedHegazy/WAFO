# Controlled-budget comparisons on the seed-42 outer folds (run alone, one process, OMP_NUM_THREADS=1):
#   M1-7      : the seven WAFO learners with default settings on all features; best by inner 5-fold CV (equivalent learner pool)
#   FLAML-eqT : FLAML with the wall-clock time of WAFO-GA on the same fold (default learner list)
#   FLAML-eqT-R: FLAML with the same time and a learner list comparable to WAFO's (lrl2, kneighbor, rf, extra_tree, histgb)
#   TPOT-eqT  : TPOT with the same time (rounded up to whole minutes, minimum 1 min; TPOT's time limit is in minutes)
# The WAFO-GA time per fold is read from the single-process timing run out/gene_<ds>_ga_s42.json.
# Imputation and scaling for FLAML/TPOT are fitted on the outer training set (as in the main runs).
import os, sys, json, time, math, resource
ds, tag = os.environ["R2_DS"], os.environ["R2_TAG"]
os.environ.update(WAFO_DATASET=ds, WAFO_OUT=f"/tmp/r2b_{ds}", WAFO_SEED="42")
if ds == "parkinson": os.environ["WAFO_INIT_P"] = "0.1"
os.chdir("/home/claude/wafo"); sys.path.insert(0, "/home/claude/wafo")
import numpy as np, warnings; warnings.filterwarnings("ignore")
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
OUT = "/home/claude/wafo/r2/out"; path = f"{OUT}/{tag}.json"
timing = json.load(open(f"{OUT}/gene_{ds}_ga_s42.json"))["folds"]
res = json.load(open(path)) if os.path.exists(path) else dict(tag=tag, dataset=ds, seed=42, folds={})
skf = StratifiedKFold(5, shuffle=True, random_state=42)
def score(yt, yp): return dict(acc=accuracy_score(yt, yp), bacc=balanced_accuracy_score(yt, yp), mcc=matthews_corrcoef(yt, yp))
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    if f >= int(os.environ.get("R2_NFOLDS", "5")): break
    if str(f) in res["folds"]: continue
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    budget = float(timing[str(f)]["t_search"]); rec = dict(budget_s=budget)
    # M1-7: default settings of the seven WAFO learners (h = 0.5 decodes to mid-range; use library defaults instead)
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    L7 = dict(LR=LogisticRegression(max_iter=2000), SVM=SVC(probability=True, random_state=42), KNN=KNeighborsClassifier(),
              DT=DecisionTreeClassifier(random_state=42), RF=RandomForestClassifier(random_state=42),
              ET=ExtraTreesClassifier(random_state=42), HGB=HistGradientBoostingClassifier(random_state=42))
    t0 = time.perf_counter(); cv = StratifiedKFold(5, shuffle=True, random_state=42)
    sc_ = {n: cross_val_score(W.make_pipe(clone(m)), Xtr, ytr, cv=cv).mean() for n, m in L7.items()}
    bn = max(sc_, key=sc_.get); pipe = W.make_pipe(clone(L7[bn])).fit(Xtr, ytr)
    rec["M1-7"] = dict(learner=bn, inner=sc_, time=time.perf_counter() - t0, **score(yte, pipe.predict(Xte)))
    imp, scl = SimpleImputer(strategy="median"), StandardScaler(); Xt = scl.fit_transform(imp.fit_transform(Xtr)); Xv = scl.transform(imp.transform(Xte))
    from flaml import AutoML
    for name, el in (("FLAML-eqT", None), ("FLAML-eqT-R", ["lrl2", "kneighbor", "rf", "extra_tree", "histgb"])):
        log = f"/tmp/r2b_{ds}_{name}_{f}.log"
        if os.path.exists(log): os.remove(log)
        kw = dict(task="classification", metric="accuracy", time_budget=max(1.0, budget), eval_method="cv", n_splits=5, seed=42, verbose=0, log_file_name=log, log_type="all")
        if el: kw["estimator_list"] = el
        t0 = time.perf_counter(); a = AutoML(); a.fit(Xt, ytr, **kw)
        n = sum(1 for _ in open(log)) if os.path.exists(log) else None
        rec[name] = dict(learner=a.best_estimator, trials=n, time=time.perf_counter() - t0, **score(yte, a.predict(Xv)))
    try:
        from dask.distributed import Client, LocalCluster
        from tpot import TPOTClassifier
        cl = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None); client = Client(cl)
        mins = max(1, math.ceil(budget / 60))
        t0 = time.perf_counter()
        tp = TPOTClassifier(max_time_mins=mins, max_eval_time_mins=max(0.5, mins / 2), cv=5, scorers=["accuracy"], scorers_weights=[1], n_jobs=1, random_state=42, verbose=0, client=client)
        tp.fit(Xt, ytr); ev = getattr(tp, "evaluated_individuals", None)
        rec["TPOT-eqT"] = dict(max_time_mins=mins, evaluated=None if ev is None else int(len(ev)), time=time.perf_counter() - t0, **score(yte, tp.predict(Xv)))
        client.close(); cl.close()
    except Exception as ex:
        rec["TPOT-eqT"] = dict(error=repr(ex)[:300])
    rec["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["folds"][str(f)] = rec
    json.dump(res, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)
    print(tag, f, {k: round(v["acc"], 3) for k, v in rec.items() if isinstance(v, dict) and "acc" in v}, round(budget), flush=True)
res["done"] = True; json.dump(res, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)
