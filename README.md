# WAFO — Wrapper-based AutoML Optimization Framework

Code and data for the paper *"WAFO: A Wrapper-based AutoML Optimization Framework that Jointly Selects Features, Models and Hyper-parameters with Metaheuristics for Leakage-free Healthcare Prediction"* (Hegazy, Haron & Mahmoud, Menoufia University).

WAFO is a hybrid wrapper algorithm in which one PSO or GA search jointly selects the feature subset, the learning algorithm (7 candidates) and its hyper-parameters. **WAFO+** adds a resampling gene and a decision-threshold gene with an MCC objective.

## Contents
| Folder | Content |
|---|---|
| `src/` | `wafo_framework.py` (methods M1–M8), `wafo_plus.py` (M9–M10 and ablation), `replication.py` (re-implementation of the two published PIMA methods), report scripts |
| `notebooks/` | Google Colab notebooks that run the scripts and resume after a disconnect |
| `data/` | PIMA Indians Diabetes (`diabetes.csv`) and Statlog (Heart) (`heart_statlog.csv`); WDBC is loaded from scikit-learn |
| `experiments/` | Additional analyses: one-hot encoding (Heart), mean vs. median imputation, repeated cross-validation with three seeds (`seeds_analysis.py`), sensitivity summary |
| `results/` | Per-method and per-fold results, sensitivity analyses and repeated cross-validation (Excel) |

## Evaluation protocol
Nested stratified cross-validation: outer 5 folds (seed 42) for testing, inner 5 folds for every selection. All pre-processing (zeros → missing, median imputation, z-score scaling, resampling) is fitted on training folds only.

## How to run
```bash
pip install -r requirements.txt
cd src
python wafo_framework.py                                   # PIMA, methods M1–M8
WAFO_DATASET=wdbc  WAFO_OUT=results_wdbc  python wafo_framework.py
WAFO_DATASET=heart WAFO_DATA=../data/heart_statlog.csv WAFO_OUT=results_heart python wafo_framework.py
python wafo_plus.py                                        # WAFO+ (M9–M10) and ablation
python replication.py                                      # published methods under identical conditions
```
Repeated cross-validation: run `wafo_framework.py` with `WAFO_SEED=7` and `WAFO_SEED=2026`, then `python experiments/seeds_analysis.py`.

Optional environment variables: `WAFO_SEED` (default 42), `WAFO_ALPHA` (fitness weight, default 0.99), `WAFO_EXTRA_LEARNERS=1` (adds Gaussian Naive Bayes to the learner set), `WAFO_AUTOML_BUDGET` (seconds, default 60).

## Citation
[to be added after publication]

## License
MIT License — see the LICENSE file.
