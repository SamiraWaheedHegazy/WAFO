# Heart: one-hot encoding of nominal attributes; same outer folds/seed as the main run.
# Runs Traditional (6 clfs, best by inner CV), AutoML, WAFO-GA, WAFO-PSO.
import os, sys, pickle, time, numpy as np, pandas as pd
sys.path.insert(0, os.environ.get("WAFO_ROOT", "."))
src = pd.read_csv(os.environ.get("WAFO_ROOT", ".") + "/heart_statlog.csv")
NOM = ["chest", "resting_electrocardiographic_results", "slope", "thal"]
oh = pd.get_dummies(src, columns=NOM, prefix=NOM, dtype=float)
oh = oh[[c for c in oh.columns if c != "Outcome"] + ["Outcome"]]
oh.to_csv(os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "heart_onehot.csv", index=False)
os.environ.update(WAFO_DATASET="heart", WAFO_DATA=os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "heart_onehot.csv", WAFO_OUT=os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "out_heart_onehot")
import wafo_framework as W
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
skf = StratifiedKFold(5, shuffle=True, random_state=W.CFG["seed"])
res = {}
for f, (tr, te) in enumerate(skf.split(W.X_all, W.y_all)):
    Xtr, ytr, Xte, yte = W.X_all[tr], W.y_all[tr], W.X_all[te], W.y_all[te]
    ev = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], W.CFG["seed"]); full = np.ones(W.N_FEAT, int)
    clfs = W.base_classifiers(W.CFG["seed"]); best = max(clfs, key=lambda c: ev.fs(full, c, clfs[c])[1])
    p = W.make_pipe(clfs[best]).fit(Xtr, ytr); r = {"Traditional": (accuracy_score(yte, p.predict(Xte)), W.N_FEAT, best)}
    pipe, est, conf, cv = W.run_flaml(Xtr, ytr, W.CFG["automl_budget"], W.CFG["seed"]); r["AutoML"] = (accuracy_score(yte, pipe.predict(Xte)), W.N_FEAT, est)
    for algo, fn, prm in [("WAFO-GA", W.real_ga, W.CFG["adv_ga"]), ("WAFO-PSO", W.continuous_pso, W.CFG["adv_pso"])]:
        e = W.Evaluator(Xtr, ytr, 5, W.CFG["alpha"], W.CFG["seed"]); rng = np.random.default_rng(W.CFG["seed"] + f)
        x, _, _ = fn(e.joint, W.DIM_ADV, prm, rng); mask, m, h = W.decode(x); name, build, _ = W.CASH_SPACE[m]
        cols = np.flatnonzero(mask); pp = W.make_pipe(build(h, W.CFG["seed"])).fit(Xtr[:, cols], ytr)
        r[algo] = (accuracy_score(yte, pp.predict(Xte[:, cols])), int(mask.sum()), name)
    res[f] = r; print(f, r, flush=True)
pickle.dump(dict(res=res, cols=W.FEATURES), open(os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "heart_onehot.pkl", "wb"))
for k in ["Traditional", "AutoML", "WAFO-GA", "WAFO-PSO"]:
    a = [res[f][k][0] for f in res]; print(k, round(np.mean(a) * 100, 2), round(np.std(a, ddof=1) * 100, 2), np.mean([res[f][k][1] for f in res]))
