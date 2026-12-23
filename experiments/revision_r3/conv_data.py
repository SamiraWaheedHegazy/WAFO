# Best-so-far inner-CV fitness per iteration for WAFO-PSO, WAFO-GA (saved main runs) and Random Search (r2 runs).
# Writes r2/stats/convergence.csv: dataset, method, seed, fold, iter, calls, best_fitness.
import os, sys, json, glob, pickle, numpy as np, pandas as pd
B = "/home/claude/wafo/"; sys.path.insert(0, B + "exp2"); from ni_lib import RUNS, load
P = dict(pima=15, heart=15, wdbc=20, parkinson=20)
rows = []
for ds in RUNS:
    for seed, d in RUNS[ds]:
        if d.startswith("XL:"): continue   # Heart/WDBC seed 42: curves not saved
        for f, fr in load(B + d).items():
            for m, lab in (("Adv PSO+AutoML", "WAFO-PSO"), ("Adv GA+AutoML", "WAFO-GA")):
                c = np.maximum.accumulate(np.asarray(fr["results"][m]["info"]["curve"], float))
                rows += [dict(dataset=ds, method=lab, seed=seed, fold=int(f), iter=i, calls=P[ds] * (i + 1), best_fitness=v) for i, v in enumerate(c)]
for p in glob.glob(B + "r2/out/rs_*.json") + glob.glob(B + "r2/out/check_*.json"):
    d = json.load(open(p)); F = d["folds"]; F = F if isinstance(F, list) else list(F.values())
    tag = os.path.basename(p)[:-5]; parts = tag.split("_")
    if tag.startswith("rs_"): ds, seed, lab = parts[1], int(parts[2][1:]), "Random search"
    else: continue
    for fo in F:
        c = np.maximum.accumulate(np.asarray(fo["curve"], float))
        rows += [dict(dataset=ds, method=lab, seed=seed, fold=int(fo.get("fold", F.index(fo))), iter=i, calls=P[ds] * (i + 1), best_fitness=v) for i, v in enumerate(c)]
C = pd.DataFrame(rows); os.makedirs(B + "r2/stats", exist_ok=True); C.to_csv(B + "r2/stats/convergence.csv", index=False)
print(C.groupby(["dataset", "method"]).apply(lambda g: g[["seed", "fold"]].drop_duplicates().shape[0]))
