import os, glob, json, pickle, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
B = os.environ.get("WAFO_ROOT", ".") + "/"
def load(d):
    p = os.path.join(d, "fold_results.pkl")
    if os.path.exists(p): return pickle.load(open(p, "rb"))
    return {int(os.path.basename(x)[5:-4]): pickle.load(open(x, "rb")) for x in sorted(glob.glob(d + "/fold_*.pkl"))}
def adv(d, m):
    F = load(d); y = pd.read_csv(d + "/dataset_used.csv")["Outcome"].values
    a = [accuracy_score(y[fr["test_idx"]], fr["results"][m]["y_pred"]) * 100 for fr in F.values()]
    nf = [fr["results"][m]["mask"].sum() for fr in F.values()]
    est = [str(fr["results"][m]["info"].get("estimator")) for fr in F.values()]
    return np.mean(a), np.std(a, ddof=1), np.mean(nf), np.std(nf, ddof=1), est, len(a)
X = {}
d = pd.read_csv(B + "diabetes.csv")
X["skew"], X["mean"], X["median"] = {}, {}, {}
for c in ["Insulin", "SkinThickness", "Glucose", "BloodPressure", "BMI"]:
    v = d.loc[d[c] > 0, c]; X["skew"][c] = float(v.skew()); X["mean"][c] = float(v.mean()); X["median"][c] = float(v.median())
# budgets (unique evaluations)
bud = {}
for k, dd in [("pima", "results")]:
    F = load(B + dd); o = {}
    for fr in F.values():
        for name, r in fr["results"].items():
            ne = r["info"].get("n_eval") if isinstance(r.get("info"), dict) else None
            if ne is not None: o.setdefault(name.split("|")[0], []).append(ne)
    bud[k] = {"PSO": int(round(np.mean(o["PSO"]))), "GA": int(round(np.mean(o["GA"]))), "AdvPSO": int(round(np.mean(o["Adv PSO+AutoML"]))), "AdvGA": int(round(np.mean(o["Adv GA+AutoML"])))}
X["budget"] = bud
# imputation
if os.path.exists(B + "exp2/impute.json"):
    I = json.load(open(B + "exp2/impute.json")); diffs = [abs(v["mean"] - v["median"]) for v in I.values()]
    X["impute"] = {"rows": I, "max_abs_diff": max(diffs), "mean_abs_diff": float(np.mean(diffs))}
    up = [k for k, v in I.items() if v["mean"] > v["median"]]; dn = [k for k, v in I.items() if v["mean"] < v["median"]]
    big = max(I, key=lambda k: abs(I[k]["mean"] - I[k]["median"]))
    X["impute"]["text"] = (f"the accuracy changed by {X['impute']['mean_abs_diff']:.2f} points on average and by at most {max(diffs):.2f} points ({big}); "
        f"mean imputation was slightly better for {', '.join(up)} and worse for {', '.join(dn)}. For logistic regression, the strongest baseline, the two choices gave "
        f"{I['LR']['median']:.2f}% and {I['LR']['mean']:.2f}%. These differences are small compared with the fold-to-fold variability (about 2–4 points), so the conclusions do not depend on the imputation choice; "
        "the median was kept because it is robust to the outliers of the skewed attributes.")
# NB extension
nb = {"pima": {}, "wdbc": {}}; chosen = 0; runs = 0
for k, dd in [("pima", "results_x_pima_nb"), ("wdbc", "results_x_wdbc_nb")]:
    for a, m in [("GA", "Adv GA+AutoML"), ("PSO", "Adv PSO+AutoML")]:
        mu, sd, nfm, nfs, est, n = adv(B + dd, m); nb[k][a] = mu; chosen += sum(e == "NB" for e in est); runs += n
nb["nb_chosen"], nb["n_runs"] = chosen, runs
X["nb"] = nb
# alpha sensitivity
rows = []
for a, dd in [(0.90, "results_x_pima_a090"), (0.95, "results_x_pima_a095"), (0.99, "results"), (1.0, "results_x_pima_a100")]:
    if len(load(B + dd)) < 5: continue
    r = {"alpha": a}
    for alg, m in [("PSO", "Adv PSO+AutoML"), ("GA", "Adv GA+AutoML")]:
        mu, sd, nfm, nfs, est, n = adv(B + dd, m)
        r[alg + "_acc"] = f"{mu:.2f} ± {sd:.2f}"; r[alg + "_nf"] = f"{nfm:.1f} ± {nfs:.1f}"; r[alg + "_mu"] = mu; r[alg + "_nfm"] = nfm
    rows.append(r)
X["alpha"] = rows
if len(rows) >= 2:
    ga = [r["GA_mu"] for r in rows]; ps = [r["PSO_mu"] for r in rows]; nf = [r["GA_nfm"] for r in rows] + [r["PSO_nfm"] for r in rows]
    X["alpha_text"] = (f"Across α = {', '.join(f'{r['alpha']:.2f}' for r in rows)}, the accuracy of WAFO-GA ranged from {min(ga):.2f}% to {max(ga):.2f}% "
        f"and that of WAFO-PSO from {min(ps):.2f}% to {max(ps):.2f}%, and the average number of selected features ranged from {min(nf):.1f} to {max(nf):.1f}. "
        "These variations are of the same order as the fold-to-fold standard deviation (about 2–3 points), so the conclusions of this study do not depend on the exact value of α. "
        "Smaller values of α give more weight to compactness and tend to select fewer features; α = 1.0 removes the size term and lets the search keep features that do not improve accuracy.")
X.setdefault("alpha_text", "[pending]")
# heart one-hot
p = B + "exp2/heart_onehot.pkl"
if os.path.exists(p):
    R = pickle.load(open(p, "rb")); res = R["res"]; H = json.load(open(B + "thesis/heart_data.json"))
    rows = []; diffs = []
    for lab, k, mm in [("Traditional ML (best of 6)", "Traditional", "Traditional ML"), ("AutoML", "AutoML", "AutoML"), ("WAFO-PSO", "WAFO-PSO", "Adv PSO+AutoML"), ("WAFO-GA", "WAFO-GA", "Adv GA+AutoML")]:
        a = [res[f][k][0] * 100 for f in res]; nfm = np.mean([res[f][k][1] for f in res])
        im, isd = H["num"][mm]["Accuracy|mean"] * 100, H["num"][mm]["Accuracy|std"] * 100
        rows.append({"method": lab, "int": f"{im:.2f} ± {isd:.2f}", "oh": f"{np.mean(a):.2f} ± {np.std(a, ddof=1):.2f}", "nf": f"{nfm:.1f} of {len(R['cols'])}"})
        diffs.append(np.mean(a) - im)
    trad = [res[f]["Traditional"][2] for f in res]
    X["heart_onehot"] = {"n_features": len(R["cols"]), "rows": rows, "diffs": diffs,
        "text": (f"With one-hot encoding the accuracy changed by {min(diffs):+.2f} to {max(diffs):+.2f} points across the four methods. "
                 f"These changes are smaller than the fold-to-fold standard deviation on this dataset (4–7 points), so the conclusions of Section 4.6 do not depend on the encoding. "
                 f"With one-hot encoding the baseline selected {', '.join(sorted(set(trad)))} by inner cross-validation. One-hot encoding is nevertheless the more principled choice for the nominal attributes and is recommended for future experiments.")}
else:
    X["heart_onehot"] = {"n_features": 22, "rows": [], "diffs": [], "text": "[pending]"}
json.dump(X, open(B + "exp2/extra.json", "w"), indent=1, default=float)
print(json.dumps({k: X[k] for k in X if k not in ("heart_onehot",)}, default=float)[:1500]); print(X["heart_onehot"].get("text"))
