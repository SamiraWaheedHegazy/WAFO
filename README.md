# WAFO — Wrapper-based AutoML Optimization Framework

Code, data and per-fold results of the master's thesis *"An Automated Framework Integrating Metaheuristic Feature Selection and AutoML for Healthcare Data Analytics"* (Samira Waheed Abdelbaky Hegazy; supervisors Prof. Dr. Asmaa Haron and Dr. Nesma Mahmoud; Faculty of Computers and Information, Menoufia University, 2026).

**WAFO** encodes a complete pipeline — feature subset, learning algorithm (7 candidates) and its hyper-parameters — in one real-valued vector, and optimises it with a single metaheuristic search (PSO or GA; GWO and WOA also supported). **WAFO+** adds a resampling gene and a decision-threshold gene and optimises the Matthews correlation coefficient for screening.

## Main results (leakage-free nested CV, 3 seeds × 5 outer folds)

| Dataset (features) | Best pipeline (accuracy %) | WAFO-GA (%) | Features used by WAFO-GA |
|---|---|---|---|
| PIMA diabetes (8) | **WAFO-GA 76.35** | 76.35 | 4.8 of 8 |
| Statlog Heart (13) | Traditional ML 82.96 | 81.98 | 7.5 of 13 |
| WDBC breast cancer (30) | Traditional ML 97.72 | 95.96 | 11.9 of 30 |
| Parkinson's disease (753) | **WAFO-PSO 82.94** | 82.40 | ≈165 of 753 |

- WAFO used 40–78% fewer features than the full set on every dataset (Wilcoxon p < 0.001).
- On PIMA, WAFO-GA was non-inferior to all six other pipelines (margin 2 points, corrected resampled t-test, p ≤ 0.041).
- GWO and WOA gained 2–5 points when used inside the WAFO encoding instead of for feature selection alone (PIMA, Heart, Parkinson's).
- WAFO+ reduced missed diabetic patients on PIMA from 115 to 60 (McNemar p ≤ 0.004).
- Two published PIMA results (80% and 97.5%) fell to 69–76% when re-implemented without data leakage.
- An accuracy advantage over AutoML is **not** statistically established on any dataset.

## Contents
| Folder | Content |
|---|---|
| `src/` | `wafo_framework.py` (methods M1–M8 on all datasets), `wafo_plus.py` (M9–M10 and ablation), `replication.py` (re-implementation of two published PIMA methods), report scripts |
| `experiments/` | Repeated CV (`seeds_multi.py`, `pd_seeds.py`), GWO/WOA/TPOT comparison (`sota.py`, `sota_multi.py`), statistical tests (`ni.py`: non-inferiority, confidence intervals, Wilcoxon), Parkinson's analysis (`pd_analysis.py`, `prepare_parkinson.py`), sensitivity analyses (α, imputation, one-hot encoding) |
| `data/` | `diabetes.csv` (PIMA), `heart_statlog.csv`, `parkinson_subject_mean.csv` (252 subjects; three recordings averaged per subject). WDBC is loaded from scikit-learn |
| `notebooks/` | Google Colab notebooks |
| `results/` | Excel tables and JSON summaries of every experiment reported in the thesis |

## Revision experiments (external paper)
`experiments/revision/` reproduces the analyses added after the supervisor's review, on the seed-42 folds:
- `rev_exp.py` — WAFO-PSO/WAFO-GA with a chosen weight α (0.90, 0.95, 0.99, 1.0), learner order (`REV_PERM`) or input file (`REV_DATA`, e.g. one-hot Statlog Heart); also counts fitness calls, trained candidates and distinct effective pipelines.
- `cost_exp.py` — time, number of pipeline evaluations and peak memory of WAFO, FLAML, TPOT and the sequential hybrids on one outer fold.
- `summarise.py` — collects everything into `results/revision/summary.json`; all tables are in `results/Revision_Experiments_External_Paper.xlsx`.

## Evaluation protocol
Nested stratified cross-validation: 5 outer folds for testing and 5 inner folds for every data-driven choice, repeated with seeds 42, 7 and 2026. Zeros → missing, median imputation, z-score scaling and resampling are fitted on training folds only.

## How to run
Run from a folder that contains the files of `src/`, `experiments/` and `data/` (or set `WAFO_ROOT` to it).
```bash
pip install -r requirements.txt
python wafo_framework.py                                                     # PIMA, M1–M8, seed 42
WAFO_DATASET=heart WAFO_DATA=heart_statlog.csv WAFO_OUT=results_heart python wafo_framework.py
WAFO_DATASET=wdbc WAFO_OUT=results_wdbc python wafo_framework.py
WAFO_DATASET=parkinson WAFO_INIT_P=0.1 WAFO_OUT=results_parkinson_sparse python wafo_framework.py
WAFO_SEED=7 ...  /  WAFO_SEED=2026 ...                                        # repeated CV
python wafo_plus.py                                                          # WAFO+ and ablation
python replication.py                                                        # published methods
WAFO_DATASET=heart WAFO_DATA=heart_statlog.csv SOTA_OUT=exp2/sota_heart python experiments/sota.py   # GWO, WOA, TPOT
```
Environment variables: `WAFO_SEED` (42), `WAFO_ALPHA` (0.99), `WAFO_INIT_P` (initial feature density, 0.5; 0.1 for Parkinson's), `WAFO_FOLDS` (e.g. `0,2,4` to split folds across processes), `WAFO_EXTRA_LEARNERS=1` (adds Naive Bayes), `WAFO_AUTOML_BUDGET` (60 s). Set `OMP_NUM_THREADS=1` when running several processes in parallel. FLAML uses a wall-clock budget, so AutoML-based results can differ by a few tenths of a point between machines; all other methods reproduce exactly.

## Citation
To be added after publication.

## License
MIT License.
