# WAFO — round-4 revision: code and results

Everything here was added in round 4; R3 code and results (`r2/`) and the main runs (`results_*`) are unchanged.

## Experiments (all on the outer folds, seeds and inner CV of the main runs)
| Job list | Script | What | Output |
|---|---|---|---|
| jobsA.txt `rsp*` | r4_exp.py | Random search at p = 0.05 / 0.2 / 0.5, Parkinson's, 3 seeds | out/rsp*.json |
| jobsA.txt `dsel_*` | r4_exp.py (R4_DSEL) | Budget-matched density selection, 4 × 150 calls, GA / PSO / RS | out/dsel_*.json |
| jobsA.txt `n17_*`, `mixed_*` | r4_exp.py (R2_VARIANT) | N + 17 learner-specific vector (GA, PSO) and mixed-variable GA, 4 datasets × 3 seeds | out/n17_*, out/mixed_* |
| jobsB.txt `flfl_*`, `flleaky_*` | r4_flaml.py + lib/flaml_foldlocal.py | FLAML M4–M6 with fold-local preprocessing; seed-42 rerun of the original protocol (control) | out/fl*.json |
| jobsC.txt | ../r2/r2_exp.py, ../r2/r2_budget.py | Timing (gene vs canonical cache) and equal-budget comparisons extended to folds 4–5 of WDBC and Parkinson's | ../r2/out/{gene,canon,budget}_*.json |

Run: `python queue.py jobsA.txt` (two workers were used for A and B, one for C because it measures time). Each result file holds per-fold predictions, probabilities, selected features, learner, active hyperparameters, fitness trace, calls, distinct pipelines, fits, search time and peak memory; runs resume from the last saved fold.

## Statistics
`python r4_stats.py` → stats/density_grid.csv, dsel.csv, representation.csv, flaml_foldlocal.csv, tost_main.csv and r4_summary.json (used directly by the manuscript builder for Section 4.12 and Tables 23–26). `../r2/cost_summary.py` → Tables 14–16.
Corrected resampled t-test: se = sqrt((1/n + 0.25) s_d^2), df = n − 1; TOST at ±2 points; Holm within the family stated in each caption.

## Environment
Intel Xeon 2.10 GHz, 2 vCPU, 7 GB RAM, Ubuntu 24.04.5; Python 3.13.18, scikit-learn 1.9.1, FLAML 2.1.2, TPOT 1.1.0, NumPy 2.5.3, SciPy 1.18.1, LightGBM 4.7.0, XGBoost 2.0.3; one OpenMP/BLAS thread per job.
Note: the main runs used a FLAML version whose default learner list included a linear SGD learner; FLAML 2.1.2 does not. The seed-42 `flleaky_*` runs repeat the original protocol in the current environment as a control.

## Version
Add the Git commit hash or release tag of the pushed repository here and in the manuscript's Data availability statement.

Raw per-run result files (one JSON per run, per-fold predictions etc.) are packed in out.zip in this folder to keep the repository small; unzip it in place to use the scripts.
