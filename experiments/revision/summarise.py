# Summarise the revision experiments into rev/summary.json (read by the manuscript builder).
import json, glob, os, numpy as np
ROOT = os.environ.get("WAFO_ROOT", ".")   # folder that holds wafo_framework.py and the data
from scipy.stats import wilcoxon
D = os.path.join(ROOT, "results", "revision")
def load(tag):
    p = f"{D}/{tag}.json"
    return json.load(open(p)) if os.path.exists(p) else None
S = {"alpha": {}, "perm": {}, "onehot": {}, "cost": {}, "search": {}}
for ds in ["pima", "heart", "wdbc", "parkinson"]:
    S["alpha"][ds] = {}
    for a in ["0.9", "0.95", "0.99", "1.0"]:
        r = load(f"{ds}_a{a}")
        if not r or len(r["folds"]) < 5: continue
        row = {}
        for m in ["WAFO-PSO", "WAFO-GA"]:
            F = [r["folds"][str(f)][m] for f in range(5)]
            row[m] = dict(acc=100 * np.mean([q["acc"] for q in F]), sd=100 * np.std([q["acc"] for q in F], ddof=1),
                          mcc=np.mean([q["mcc"] for q in F]), k=np.mean([q["k"] for q in F]), ks=[q["k"] for q in F],
                          accs=[q["acc"] for q in F], inner=100 * np.mean([q["inner_acc"] for q in F]),
                          t=np.mean([q["t_search"] for q in F]), calls=np.mean([q["calls"] for q in F]),
                          uniq=np.mean([q["n_eval"] for q in F]), eff=np.mean([q["n_effective"] for q in F]),
                          learners=[q["learner"] for q in F])
        S["alpha"][ds][a] = row
    if ds == "parkinson" and "0.99" not in S["alpha"][ds]:
        # alpha = 0.99 for Parkinson's is the main run itself (same folds, seeds, init p = 0.1): read it instead of re-running
        import pickle, pandas as pd
        yp_ = pd.read_csv(ROOT + "/parkinson_subject_mean.csv")["Outcome"].values; row = {}
        for m, nm in [("WAFO-PSO", "Adv PSO+AutoML"), ("WAFO-GA", "Adv GA+AutoML")]:
            F = [pickle.load(open(f"{ROOT}/results_parkinson_sparse/fold_{f}.pkl", "rb")) for f in range(5)]
            from sklearn.metrics import matthews_corrcoef
            accs = [float(np.mean(q["results"][nm]["y_pred"] == yp_[q["test_idx"]])) for q in F]
            ks = [int(q["results"][nm]["mask"].sum()) for q in F]
            row[m] = dict(acc=100 * np.mean(accs), sd=100 * np.std(accs, ddof=1), k=np.mean(ks), ks=ks, accs=accs,
                              mcc=np.mean([matthews_corrcoef(yp_[q["test_idx"]], q["results"][nm]["y_pred"]) for q in F]),
                              t=np.mean([q["results"][nm]["t_search"] for q in F]), calls=620.0,
                              uniq=np.mean([q["results"][nm]["info"]["n_eval"] for q in F]), eff=None,
                              learners=[q["results"][nm]["info"]["estimator"] for q in F], source="main run")
        S["alpha"][ds]["0.99"] = row
    # search statistics at alpha = 0.99 (learner usage, redundant evaluations)
    r = load(f"{ds}_a0.99")
    if r and len(r["folds"]) == 5:
        hits = {}
        for f in range(5):
            for m in ["WAFO-PSO", "WAFO-GA"]:
                for k, v in r["folds"][str(f)][m]["learner_hits"].items(): hits[k] = hits.get(k, 0) + v
        tot = sum(hits.values()); S["search"][ds] = {k: 100 * v / tot for k, v in hits.items()}
# paired tests alpha=1.0 vs 0.99 on number of features (all datasets, both engines pooled: 40 pairs)
pk, pa = [], []
for ds in S["alpha"]:
    if "1.0" in S["alpha"][ds] and "0.99" in S["alpha"][ds]:
        for m in ["WAFO-PSO", "WAFO-GA"]:
            pk += list(np.array(S["alpha"][ds]["1.0"][m]["ks"]) - np.array(S["alpha"][ds]["0.99"][m]["ks"]))
            pa += list(np.array(S["alpha"][ds]["1.0"][m]["accs"]) - np.array(S["alpha"][ds]["0.99"][m]["accs"]))
if pk:
    S["compact_test"] = dict(n=len(pk), mean_dk=float(np.mean(pk)), mean_dacc=100 * float(np.mean(pa)),
                             p_k=float(wilcoxon(pk).pvalue) if any(pk) else 1.0,
                             p_acc=float(wilcoxon(pa).pvalue) if any(pa) else 1.0, n_more=int(np.sum(np.array(pk) > 0)), n_less=int(np.sum(np.array(pk) < 0)))
for tag in ["pima", "heart"]:
    r = load(f"{tag}_a0.99_perm6543210")
    if r and len(r["folds"]) == 5:
        S["perm"][tag] = {m: dict(acc=100 * np.mean([r["folds"][str(f)][m]["acc"] for f in range(5)]),
                                  k=np.mean([r["folds"][str(f)][m]["k"] for f in range(5)]),
                                  learners=[r["folds"][str(f)][m]["learner"] for f in range(5)]) for m in ["WAFO-PSO", "WAFO-GA"]}
for s in ["42", "7", "2026"]:
    r = load("heart_a0.99_onehot" + ("" if s == "42" else f"_s{s}"))
    if r and len(r["folds"]) == 5:
        S["onehot"][s] = {m: [r["folds"][str(f)][m]["acc"] for f in range(5)] for m in ["WAFO-PSO", "WAFO-GA"]}
# ordinal (original codes) WAFO on Heart for the same seeds: seed 42 from this study, seeds 7/2026 from the main runs
import pickle, pandas as pd
yh = pd.read_csv(ROOT + "/heart_statlog.csv")["Outcome"].values
S["ordinal"] = {}
r = load("heart_a0.99")
if r: S["ordinal"]["42"] = {m: [r["folds"][str(f)][m]["acc"] for f in range(5)] for m in ["WAFO-PSO", "WAFO-GA"]}
for s in ["7", "2026"]:
    d = f"{ROOT}/results_x_heart_seed{s}"; o = {"WAFO-PSO": [], "WAFO-GA": []}
    for f in range(5):
        q = pickle.load(open(f"{d}/fold_{f}.pkl", "rb"))
        for m, nm in [("WAFO-PSO", "Adv PSO+AutoML"), ("WAFO-GA", "Adv GA+AutoML")]:
            o[m].append(float(np.mean(q["results"][nm]["y_pred"] == yh[q["test_idx"]])))
    S["ordinal"][s] = o
if len(S["onehot"]) == 3:
    from scipy import stats
    S["oh_test"] = {}
    for m in ["WAFO-PSO", "WAFO-GA"]:
        a = np.concatenate([S["ordinal"][s][m] for s in ["42", "7", "2026"]]); b = np.concatenate([S["onehot"][s][m] for s in ["42", "7", "2026"]])
        d_ = b - a; k = len(d_); t = d_.mean() / np.sqrt((1 / k + 0.25) * d_.var(ddof=1)); p = 2 * stats.t.sf(abs(t), k - 1)
        S["oh_test"][m] = dict(ordinal=100 * a.mean(), onehot=100 * b.mean(), diff=100 * d_.mean(), p=float(p))
    print("onehot", S["oh_test"])
for p in glob.glob(f"{D}/cost_*.json"):
    c = json.load(open(p)); S["cost"].setdefault(c["dataset"], {})[c["method"]] = c
json.dump(S, open(os.path.join(ROOT, "results", "revision", "summary.json"), "w"), indent=1, default=float)
for ds, v in S["alpha"].items():
    for a, row in v.items():
        print(ds, a, {m: (round(q["acc"], 2), round(q["k"], 1), round(q["t"]), round(q["uniq"]), (None if q["eff"] is None else round(q["eff"]))) for m, q in row.items()})
print("compact", S.get("compact_test")); print("perm", S["perm"]); print("search", S["search"]); print("cost", {d: list(v) for d, v in S["cost"].items()})
