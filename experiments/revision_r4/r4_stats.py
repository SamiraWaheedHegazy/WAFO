# Round-4 analyses from saved results only (nothing is re-run here). Outputs r4/stats/*.csv and r4/stats/r4_summary.json.
#  (1) density_grid.csv   : Parkinson's, RS / WAFO-PSO / WAFO-GA at p in {0.05, 0.1, 0.2, 0.5}, 3 seeds x 5 folds:
#                           test acc, k, k / (pN), inner accuracy, fitness, inner-outer gap, distinct pipelines
#  (2) dsel.csv           : budget-matched density selection (600 calls), chosen p, vs fixed p = 0.1 runs
#  (3) representation.csv : N + 4 (main) vs N + 17 (GA, PSO) vs mixed-variable GA, 4 datasets x 3 seeds x 5 folds
#  (4) flaml_foldlocal.csv: M4-M6 fold-local vs original (and seed-42 same-conditions leaky rerun)
#  pairwise tests: corrected resampled t-test (Nadeau-Bengio, rho = 0.25), Holm within a family, TOST at +-2 points.
import os as _o, sys as _s; _s.path[:] = [x for x in _s.path if _o.path.abspath(x or ".") != _o.path.dirname(_o.path.abspath(__file__))]   # this folder holds queue.py, which must not shadow the standard-library module
import os, sys, glob, json, pickle, numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef
B = "/home/claude/wafo/"; O2, O4 = B + "r2/out/", B + "r4/out/"; OUT = B + "r4/stats/"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, B + "exp2"); from ni_lib import load
RHO = 0.25; NFEAT = dict(pima=8, heart=13, wdbc=30, parkinson=753); SEEDS = (42, 7, 2026)

def ct(d):
    d = np.asarray(d, float); n = len(d); se = np.sqrt((1 / n + RHO) * d.var(ddof=1)); return d.mean(), se, n
def test(a, b, delta=2.0):
    """a, b: accuracies in % over the same folds. Returns mean diff, 95% CI, two-sided p, TOST p (equivalence +-delta)."""
    m, se, n = ct(np.asarray(a) - np.asarray(b))
    if se == 0: return dict(diff=m, lo=m, hi=m, p=1.0 if m == 0 else 0.0, p_tost=0.0 if abs(m) < delta else 1.0, n=n)
    q = tdist.ppf(0.975, n - 1); p = 2 * tdist.sf(abs(m / se), n - 1)
    p_tost = max(tdist.sf((m + delta) / se, n - 1), tdist.sf((delta - m) / se, n - 1))
    return dict(diff=m, lo=m - q * se, hi=m + q * se, p=p, p_tost=p_tost, n=n)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj

def from_json(path, label, **kw):
    r = json.load(open(path)); rows = []
    for f, v in r["folds"].items():
        rows.append(dict(seed=r["seed"], fold=int(f), method=label, acc=100 * v["acc"], bacc=100 * v["bacc"], mcc=v["mcc"], k=v["k"],
                         inner=100 * v["inner_q"], fitness=v["fitness"], n_eval=v.get("n_eval"), calls=v.get("calls"),
                         t=v.get("t_search"), learner=v["learner"], chosen_p=v.get("dsel_chosen"), **kw))
    return rows

PKL = dict(parkinson={(0.1, 42): "results_parkinson_sparse", (0.1, 7): "results_parkinson_sparse_seed7", (0.1, 2026): "results_parkinson_sparse_seed2026",
                      (0.05, 42): "results_parkinson_p005", (0.2, 42): "results_parkinson_p020", (0.5, 42): "results_parkinson"})
def from_pickle(d, seed, eng, label, ds="parkinson", **kw):
    F = load(B + d); y = pd.read_csv(B + "parkinson_subject_mean.csv").Outcome.values if ds == "parkinson" else None; rows = []
    key = "Adv GA+AutoML" if eng == "ga" else "Adv PSO+AutoML"
    for f in sorted(F):
        m = F[f]["results"][key]; te = np.asarray(F[f]["test_idx"]); yt = y[te]; yp = np.asarray(m["y_pred"])
        k = int(np.asarray(m["mask"]).sum()); q = float(m["inner_cv"])
        rows.append(dict(seed=seed, fold=f, method=label, acc=100 * accuracy_score(yt, yp), bacc=100 * balanced_accuracy_score(yt, yp),
                         mcc=matthews_corrcoef(yt, yp), k=k, inner=100 * q, fitness=0.99 * q + 0.01 * (1 - k / NFEAT[ds]),
                         n_eval=m["info"].get("n_eval"), calls=620, t=m.get("t_search"), learner=m["info"].get("estimator"), chosen_p=None, **kw))
    return rows

def density_grid():
    rows = []
    for p in (0.05, 0.1, 0.2, 0.5):
        for s in SEEDS:
            for eng in ("ga", "pso"):
                lab = f"WAFO-{eng.upper()}"
                if (p, s) in PKL["parkinson"]: rows += from_pickle(PKL["parkinson"][(p, s)], s, eng, lab, p=p)
                else: rows += from_json(O2 + f"pdp{p}_{eng}_s{s}.json", lab, p=p)
            path = O2 + f"rs_parkinson_s{s}.json" if p == 0.1 else O4 + f"rsp{p}_parkinson_s{s}.json"
            if os.path.exists(path): rows += from_json(path, "RS", p=p)
    D = pd.DataFrame(rows); D["k_over_pN"] = D.k / (D.p * 753); D["gap"] = D.inner - D.acc
    return D

XDIR = {("pima", 42): "results_official", ("pima", 7): "results_x_pima_seed7", ("pima", 2026): "results_x_pima_seed2026",
        ("heart", 7): "results_x_heart_seed7", ("heart", 2026): "results_x_heart_seed2026", ("wdbc", 7): "results_x_wdbc_seed7",
        ("wdbc", 2026): "results_x_wdbc_seed2026", ("parkinson", 42): "results_parkinson_sparse",
        ("parkinson", 7): "results_parkinson_sparse_seed7", ("parkinson", 2026): "results_parkinson_sparse_seed2026"}
def ylab(ds):
    if ds == "parkinson": return pd.read_csv(B + "parkinson_subject_mean.csv").Outcome.values
    if ds == "heart": return pd.read_csv(B + "heart_statlog.csv").Outcome.values
    if ds == "pima": return pd.read_csv(B + "diabetes.csv").Outcome.values
    from sklearn.datasets import load_breast_cancer; return 1 - load_breast_cancer().target
def main_rows(ds, eng):
    """N + 4 main runs: test metrics from the saved main results; inner accuracy from the pickles, or (Heart/WDBC seed 42)
    from the exact single-process replication gene_<ds>_<eng>_s42 (identical predictions, Table 14)."""
    rows = []; y = ylab(ds); key = "Adv GA+AutoML" if eng == "ga" else "Adv PSO+AutoML"
    for s in SEEDS:
        if (ds, s) in XDIR:
            F = load(B + XDIR[(ds, s)])
            for f in sorted(F):
                m = F[f]["results"][key]; te = np.asarray(F[f]["test_idx"]); yp = np.asarray(m["y_pred"]); k = int(np.asarray(m["mask"]).sum())
                q = float(m["inner_cv"]); n_eval = m["info"].get("n_eval")
                rows.append(dict(dataset=ds, seed=s, fold=f, method=f"N+4 {eng.upper()}", acc=100 * accuracy_score(y[te], yp),
                                 bacc=100 * balanced_accuracy_score(y[te], yp), mcc=matthews_corrcoef(y[te], yp), k=k, inner=100 * q,
                                 fitness=0.99 * q + 0.01 * (1 - k / NFEAT[ds]), n_eval=n_eval, t=m.get("t_search"), learner=m["info"].get("estimator")))
        else:
            path = O2 + f"gene_{ds}_{eng}_s42.json"
            for r in from_json(path, f"N+4 {eng.upper()}"): r["dataset"] = ds; rows.append(r)
    return rows
def representation():
    rows = []
    for ds in NFEAT:
        for eng in ("ga", "pso"): rows += main_rows(ds, eng)
        for lab, pat in (("N+17 GA", "n17_{}_ga_s{}"), ("N+17 PSO", "n17_{}_pso_s{}"), ("Mixed GA", "mixed_{}_ga_s{}")):
            for s in SEEDS:
                path = O4 + pat.format(ds, s) + ".json"
                if os.path.exists(path):
                    for r in from_json(path, lab): r["dataset"] = ds; rows.append(r)
    return pd.DataFrame(rows)


def f(x, d=2): return f"{x:.{d}f}"
def pf(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def ci(r): return f"{r['diff']:+.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
def dsel_frame():
    rows = []
    for e in ("ga", "pso", "rs"):
        for s in SEEDS:
            p = O4 + f"dsel_parkinson_{e}_s{s}.json"
            if os.path.exists(p): rows += from_json(p, {"ga": "WAFO-GA", "pso": "WAFO-PSO", "rs": "RS"}[e])
    return pd.DataFrame(rows)

def flaml_frame():
    rows = []
    for p in sorted(glob.glob(O4 + "fl*_s*.json")):
        r = json.load(open(p)); mode = r["mode"]
        for f, v in r["folds"].items():
            for m, x in v.items():
                if m == "test_idx": continue
                rows.append(dict(dataset=r["dataset"], seed=r["seed"], fold=int(f), method=m, mode=mode, acc=100 * x["acc"], bacc=100 * x["bacc"], mcc=x["mcc"],
                                 k=x["k"], inner=100 * x["inner"], learner=x["learner"], orig_acc=100 * x["orig_acc"] if "orig_acc" in x else np.nan,
                                 orig_learner=x.get("orig_learner")))
    return pd.DataFrame(rows)
def flaml_summary(L):
    P = pd.read_csv(B + "r2/stats/metrics_per_fold.csv"); P["acc"] *= 100; out, wafo = [], []
    for ds in NFEAT:
        for m in ("AutoML", "Seq PSO+AutoML", "Seq GA+AutoML"):
            fl = L[(L.dataset == ds) & (L.method == m) & (L["mode"] == "fl")].set_index(["seed", "fold"])
            if fl.empty: continue
            orig = P[(P.dataset == ds) & (P.method == m)].set_index(["seed", "fold"]).acc.loc[fl.index]
            r = test(fl.acc, orig)
            lk = L[(L.dataset == ds) & (L.method == m) & (L["mode"] == "leaky")].set_index(["seed", "fold"])
            row = dict(dataset=ds, method=m, n=len(fl), fl=fl.acc.mean(), orig=orig.mean(), d=ci(r), p=r["p"])
            if not lk.empty:
                j = lk.index.intersection(fl.index); r2 = test(fl.acc.loc[j], lk.acc.loc[j])
                row.update(n_ctrl=len(j), fl42=fl.acc.loc[j].mean(), leaky42=lk.acc.loc[j].mean(), d_ctrl=ci(r2), p_ctrl=r2["p"])
            out.append(row)
            for w in ("Adv GA+AutoML", "Adv PSO+AutoML"):
                wa = P[(P.dataset == ds) & (P.method == w)].set_index(["seed", "fold"]).acc.loc[fl.index]
                a, b = test(wa, orig), test(wa, fl.acc)
                wafo.append(dict(dataset=ds, wafo=w, other=m, n=len(fl), d_orig=a["diff"], p_orig=a["p"], d_fl=b["diff"], p_fl=b["p"], lo_fl=b["lo"], hi_fl=b["hi"]))
    return out, wafo

if __name__ == "__main__":
    S = {}
    D = density_grid(); D.to_csv(OUT + "density_grid.csv", index=False)
    rows = []
    for p in (0.05, 0.1, 0.2, 0.5):
        d = D[D.p == p]; pv = d.pivot_table(index=["seed", "fold"], columns="method", values=["acc", "inner"])
        for m in ("RS", "WAFO-GA", "WAFO-PSO"):
            x = d[d.method == m]
            row = dict(p=p, method=m, n=len(x), acc=x.acc.mean(), sd=x.acc.std(), k=x.k.mean(), kpN=x.k_over_pN.mean(), inner=x.inner.mean(), gap=x.gap.mean())
            if m != "RS":
                a = test(pv["acc"][m], pv["acc"]["RS"]); i = test(pv["inner"][m], pv["inner"]["RS"])
                row.update(dacc=ci(a), pacc=a["p"], dinner=f"{i['diff']:+.2f}", pinner=i["p"])
            rows.append(row)
    S["density"] = rows
    X = dsel_frame(); X.to_csv(OUT + "dsel.csv", index=False); F = D[D.p == 0.1]; rows = []
    for m in ("WAFO-GA", "WAFO-PSO", "RS"):
        a = X[X.method == m].set_index(["seed", "fold"]); b = F[F.method == m].set_index(["seed", "fold"]).loc[a.index]
        r = test(a.acc, b.acc); cp = a.chosen_p.value_counts().reindex([0.05, 0.1, 0.2, 0.5], fill_value=0)
        rows.append(dict(method=m, n=len(a), acc=a.acc.mean(), sd=a.acc.std(), bacc=a.bacc.mean(), mcc=a.mcc.mean(), k=a.k.mean(), inner=a.inner.mean(),
                         fixed=b.acc.mean(), fixed_k=b.k.mean(), d=ci(r), p=r["p"], chosen=" / ".join(str(int(v)) for v in cp.values)))
    S["dsel"] = rows
    R = representation(); R.to_csv(OUT + "representation.csv", index=False); rows = []
    for ds in NFEAT:
        q = R[R.dataset == ds]; pv = q.pivot_table(index=["seed", "fold"], columns="method", values="acc").dropna(); ps = []
        for m, b in (("N+17 GA", "N+4 GA"), ("Mixed GA", "N+4 GA"), ("N+17 PSO", "N+4 PSO")):
            r = test(pv[m], pv[b]); ps.append(r["p"])
            x, y = q[q.method == m], q[q.method == b]
            rows.append(dict(dataset=ds, method=m, base=b, n=len(pv), acc=x.acc.mean(), k=x.k.mean(), inner=x.inner.mean(), neval=x.n_eval.mean(),
                             base_acc=y.acc.mean(), base_k=y.k.mean(), d=ci(r), p=r["p"], p_tost=r["p_tost"]))
        for r_, ph in zip(rows[-3:], holm(ps)): r_["p_holm"] = ph
    S["rep"] = rows
    L = flaml_frame()
    if len(L):
        L.to_csv(OUT + "flaml_foldlocal.csv", index=False); S["flaml"], S["flaml_wafo"] = flaml_summary(L)
        print(pd.DataFrame(S["flaml"]).round(3).to_string()); print(pd.DataFrame(S["flaml_wafo"]).round(3).to_string())
    json.dump(S, open(OUT + "r4_summary.json", "w"), indent=1, default=float)
    print(pd.DataFrame(S["density"]).round(3).to_string()); print(pd.DataFrame(S["dsel"]).round(3).to_string()); print(pd.DataFrame(S["rep"]).round(3).to_string())
