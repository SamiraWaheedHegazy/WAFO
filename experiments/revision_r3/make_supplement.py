# Supplementary tables (Excel) for the round-3 revision, built only from saved result files.
import json, pandas as pd, numpy as np, os
ST = "/home/claude/wafo/r2/stats/"
OUT = "/home/claude/asc/WAFO_Supplementary_Tables_R3.xlsx"
LAB = {"Traditional ML": "M1 Traditional ML", "PSO": "M2 PSO-FS", "GA": "M3 GA-FS", "AutoML": "M4 AutoML (FLAML)", "Seq PSO+AutoML": "M5 Seq PSO+AutoML",
       "Seq GA+AutoML": "M6 Seq GA+AutoML", "Adv PSO+AutoML": "M7 WAFO-PSO", "Adv GA+AutoML": "M8 WAFO-GA", "Majority class": "Majority class"}
DS = {"pima": "PIMA", "heart": "Statlog (Heart)", "wdbc": "WDBC", "parkinson": "Parkinson's"}
sheets = {}
# S1 full metrics (mean, SD over 15 folds; AUPRC for Heart/WDBC over 10 folds)
P = pd.read_csv(ST + "metrics_per_fold.csv")
M = ["acc", "bacc", "sens", "spec", "prec", "f1", "mcc", "auroc", "auprc", "k"]
g = P.groupby(["dataset", "method"])[M]
s1 = g.mean().round(4).add_suffix("_mean").join(g.std().round(4).add_suffix("_sd")).join(P.groupby(["dataset", "method"])["auprc"].count().rename("n_folds_auprc")).reset_index()
s1["dataset"] = s1.dataset.map(DS); s1["method"] = s1.method.map(LAB)
sheets["S1_metrics"] = s1
s2 = pd.read_csv(ST + "feature_reduction.csv"); s2["dataset"] = s2.dataset.map(DS); sheets["S2_feature_reduction"] = s2.round(4)
sq = pd.read_csv(ST + "seq_mismatch.csv")
s3 = sq.groupby(["dataset", "method"]).agg(folds=("mismatch", "size"), mismatch_rate=("mismatch", "mean")).reset_index()
s3["dataset"] = s3.dataset.map(DS)
s3b = pd.crosstab([sq.method, sq.fs_wrapper], sq.automl_family).reset_index()
sheets["S3_seq_mismatch_rate"] = s3.round(3); sheets["S3b_seq_mismatch_crosstab"] = s3b
pw = pd.read_csv(ST + "pairwise.csv"); pw["dataset"] = pw.dataset.map(DS); sheets["S4_pairwise_all_margins"] = pw.round(4)
sheets["S5_stability_jaccard"] = pd.read_csv(ST + "stability.csv").round(3)
sheets["S6_selection_frequency"] = pd.read_csv(ST + "selection_frequency.csv").round(3)
sheets["S7_pareto"] = pd.read_csv(ST + "pareto.csv").round(3)
S = json.load(open(ST + "r2_summary.json"))
for k, nm in [("random_search", "S8_random_search"), ("ablation", "S9_ablation"), ("argmax", "S10_argmax"), ("alt_fitness", "S11_alt_fitness")]:
    d = pd.DataFrame(S[k]); d["learners"] = d["learners"].astype(str); d["seeds"] = d["seeds"].astype(str); sheets[nm] = d.round(4)
sheets["S12_learner_orders"] = pd.DataFrame(S["orders"]).astype({"acc_orders": str, "p_acc": str, "k_orders": str}).round(4)
sheets["S13_parkinson_density_inner"] = pd.read_csv(ST + "parkinson_density_inner.csv").round(3)
sheets["S14_parkinson_density_vs_pipes"] = pd.read_csv(ST + "parkinson_density_inner_vs_pipelines.csv").round(4)
sheets["S15_inner_fitness_vs_RS"] = pd.read_csv(ST + "inner_fitness_vs_rs.csv").round(4)
for f, nm in [("cost_timing.csv", "S16_timing_cache"), ("budget.csv", "S17_equal_budget")]:
    if os.path.exists(ST + f): sheets[nm] = pd.read_csv(ST + f).round(4)
with pd.ExcelWriter(OUT) as w:
    readme = pd.DataFrame({"sheet": list(sheets), "content": [
        "All metrics per pipeline (mean and SD over 3 seeds x 5 outer folds); AUPRC for Heart/WDBC over seeds 7 and 2026 only",
        "Feature reduction of both WAFO variants vs all-feature pipelines, corrected t-test",
        "Sequential hybrids: share of folds where FS classifier differs from FLAML's final model",
        "Cross-tabulation of FS classifier vs FLAML model family",
        "All pairwise comparisons, both WAFO variants, NI margins 1/2/3, Holm, IUT",
        "Mean pairwise Jaccard similarity of selected subsets across outer folds",
        "Selection frequency of the 15 most selected features",
        "Pareto frontier of mean accuracy vs % features",
        "Random search vs WAFO (same encoding and budget)", "Ablation A1-A4 vs full WAFO-GA", "Arg-max learner encoding",
        "Lexicographic and MCC-based fitness", "Five random learner orders", "Parkinson's density chosen by inner fitness, per fold",
        "Inner-selected density vs other pipelines", "Final inner fitness of WAFO vs random search"] + (["Single-process timing: gene vs canonical cache"] if "S16_timing_cache" in sheets else []) + (["Equal-budget FLAML/TPOT and M1 with WAFO learners"] if "S17_equal_budget" in sheets else [])})
    readme.to_excel(w, sheet_name="README", index=False)
    for k, v in sheets.items(): v.to_excel(w, sheet_name=k[:31], index=False)
print("written", OUT, len(sheets))
