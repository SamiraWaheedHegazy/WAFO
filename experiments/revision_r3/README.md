# Round-3 revision experiments (controlled experiments for the Applied Soft Computing review)

All runs use the outer folds, seeds (42, 7, 2026) and inner 5-fold CV of the main study; test-fold indices are checked against the main runs.

| Script | Purpose |
|---|---|
| `r2_exp.py` | One resumable run (dataset, seed, engine `pso|ga|rs`, variant `full|A1|A2|A3|A4|argmax|lexi|mcc`, initial density, learner order, canonical cache). Writes `out/<tag>.json` after every fold (metrics, predictions, probabilities, masks, curves, counts, time, memory). |
| `queue.py` | Runs the job lists `jobs.txt` (108 controlled runs, two workers) and `jobs_timing.txt` (single-process timing and equal-budget runs, one worker). |
| `r2_budget.py` | Equal-budget benchmarks: M1 with the seven WAFO learners, FLAML with WAFO-GA's wall-clock time (default and restricted learner lists), TPOT with the same time. |
| `r2_stats.py` | Statistics from the saved main runs: all metrics, pairwise corrected t-tests for both WAFO variants with margins 1/2/3, feature reduction, Jaccard stability, sequential-hybrid mismatch, Pareto frontier. |
| `r2_summary.py` | Compares every controlled run with the main run fold by fold (random search, ablation, density chosen by inner fitness, learner orders, arg-max encoding, alternative fitness, canonical cache). |
| `cost_summary.py`, `conv_data.py`, `make_supplement.py` | Timing tables, convergence curves, supplementary Excel. |

Reproduce: `OMP_NUM_THREADS=1 python queue.py jobs.txt` (two copies), then `python queue.py jobs_timing.txt` (one copy), then the summary scripts. Environment: Python 3.13.18, scikit-learn 1.9.1, FLAML 2.1.2, TPOT 1.1.0, NumPy 2.5.3, SciPy 1.18.1.

Raw per-run result files (one JSON per run, per-fold predictions etc.) are packed in out.zip in this folder to keep the repository small; unzip it in place to use the scripts.
