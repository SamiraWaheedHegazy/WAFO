# Single-process timing (gene-keyed vs canonical cache) and equal-budget benchmarks, seed 42.
import json, os, glob, numpy as np, pandas as pd
O = "/home/claude/wafo/r2/out/"; ST = "/home/claude/wafo/r2/stats/"
rows = []
for ds in ["pima", "heart", "wdbc", "parkinson"]:
    for eng in ["ga", "pso"]:
        g, c = O + f"gene_{ds}_{eng}_s42.json", O + f"canon_{ds}_{eng}_s42.json"
        if not (os.path.exists(g) and os.path.exists(c)): continue
        G, Cn = json.load(open(g)), json.load(open(c))
        if not (G.get("done") and Cn.get("done")): continue
        fs = sorted(set(G["folds"]) & set(Cn["folds"]), key=int)
        same = all(G["folds"][f]["y_pred"] == Cn["folds"][f]["y_pred"] and G["folds"][f]["mask"] == Cn["folds"][f]["mask"] and abs(G["folds"][f]["fitness"] - Cn["folds"][f]["fitness"]) < 1e-12 for f in fs)
        m = lambda R, k: float(np.mean([R["folds"][f][k] for f in fs]))
        rows.append(dict(dataset=ds, engine=eng.upper(), folds=len(fs), identical=same, calls=m(G, "calls"),
                         trained_gene=m(G, "n_eval"), trained_canon=m(Cn, "n_eval"), distinct=m(Cn, "n_effective"),
                         t_gene=m(G, "t_search"), t_canon=m(Cn, "t_search"), rss_gene=m(G, "peak_rss_mb"), rss_canon=m(Cn, "peak_rss_mb"),
                         acc=100 * m(G, "acc"), k=m(G, "k")))
T = pd.DataFrame(rows); T.to_csv(ST + "cost_timing.csv", index=False)
brow = []
for p in glob.glob(O + "budget_*_s42.json"):
    d = json.load(open(p))
    if not d.get("done"): continue
    for f, r in d["folds"].items():
        for meth in ("M1-7", "FLAML-eqT", "FLAML-eqT-R", "TPOT-eqT"):
            x = r.get(meth, {})
            brow.append(dict(dataset=d["dataset"], fold=int(f), method=meth, budget_s=r["budget_s"], acc=100 * x["acc"] if "acc" in x else np.nan,
                             mcc=x.get("mcc", np.nan), time=x.get("time", np.nan), trials=x.get("trials", x.get("evaluated", np.nan)), learner=x.get("learner", ""), error=x.get("error", "")))
Bd = pd.DataFrame(brow); Bd.to_csv(ST + "budget.csv", index=False)
done = sorted(set(T.dataset)) if len(T) else []
bdone = sorted(set(Bd.dataset)) if len(Bd) else []
status = "Done" if len(done) == 4 and len(bdone) == 4 else f"Done for {', '.join(done) or 'none'} (timing) and {', '.join(bdone) or 'none'} (budget)"
json.dump(dict(status=status), open("/home/claude/asc/audit_cost.json", "w"))
print(T.round(2).to_string())
if len(Bd): print(Bd.groupby(["dataset", "method"])[["acc", "time", "budget_s", "trials"]].mean().round(2))
print(status)
T.to_json(ST + "cost_timing.json", orient="records")
if len(Bd):
    agg = Bd.groupby(["dataset", "method"]).agg(acc=("acc", "mean"), acc_sd=("acc", "std"), time=("time", "mean"), budget=("budget_s", "mean"), trials=("trials", "mean"), folds=("fold", "count")).reset_index()
    agg.to_json(ST + "budget_agg.json", orient="records")
