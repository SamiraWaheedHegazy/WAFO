# Literature checks for round 3 (20 Dec 2026)

## Verified
- **AutoDC** — Y. Bai, Y. Li, Y. Shen, M. Yang, W. Zhang, B. Cui, "AutoDC: an automatic machine learning framework for disease classification", Bioinformatics 38(13) (2022) 3415–3421, doi:10.1093/bioinformatics/btac334.
  AutoML for disease classification from gene-expression data; two-stage feature selection (gene contribution scores) and a two-layer multi-armed bandit that jointly tunes feature engineering, algorithm selection and hyperparameters; beat three AutoML frameworks on two public datasets. Code: github.com/dingdian110/AutoDC.
  → Closest prior work for "features + CASH jointly" in a medical setting. Difference: bandit/Bayesian search over a conditional space with filter-based FS, gene-expression data; WAFO: wrapper subset search inside one fixed-length vector for any continuous metaheuristic, low-dimensional clinical data.
- **arXiv 1912.12912** — M. Binder, J. Moosbauer, J. Thomas, B. Bischl, "Multi-objective hyperparameter tuning and feature selection using filter ensembles", GECCO 2020, 471–479 (arXiv v2 title: "Model-agnostic approaches to multi-objective simultaneous hyperparameter tuning and feature selection"); R package mosmafs.
  Joint HPO + FS as a multi-objective problem (performance vs number of features), via multi-objective model-based optimisation or an NSGA-II wrapper with mixed-integer operators, both using parameterised filter ensembles. Three learners (SVM-RBF, xgboost, kknn) tuned separately — the learner is fixed per experiment (inferred from how results are reported); 14 OpenML binary datasets incl. wdbc.
  → Joint FS + HPO, but no algorithm selection. Must be cited; WAFO adds learner choice to the same vector.
- **Kangra & Singh 2024** (IJ-AI 13(2) 1489–1498, doi:10.11591/ijai.v13.i2.pp1489-1498): zeros replaced by mean; text mentions both 10-fold CV and 70/30 split; GA fitness = accuracy, data used for it not stated; GA pop 100, 50 gens, crossover 0.6, mutation 0.3, tournament; PIMA LR 76→80%, KNN 74→78%.

## Rejected
- References listed in a 2025 jpsr.uruk.edu.iq paper (e.g. "Toderean et al. Sci Rep 15:10421", "Dannach et al. ESWA 235:121151") could not be found → not used.

## Novelty statement (no "first")
"To our knowledge, previous joint approaches either tune features with the hyperparameters of a fixed learner (e.g. Binder et al.; Huang and Wang) or search a conditional pipeline space with Bayesian or bandit methods (Auto-WEKA, Auto-sklearn, AutoDC). WAFO places subset, learner and shared hyperparameters in one fixed-length real vector, so that any continuous metaheuristic can search them together."
