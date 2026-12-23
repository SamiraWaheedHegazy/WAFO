# Verified facts for the audit report (round 3)

Environment (main and new runs): Intel Xeon @ 2.10 GHz, 2 vCPUs, 7 GB RAM, Ubuntu 24.04.5, Python 3.13.18, scikit-learn 1.9.1, FLAML 2.1.2, TPOT 1.1.0, numpy 2.5.3, scipy 1.18.1, LightGBM 4.7.0, XGBoost 2.0.3. OMP_NUM_THREADS=1; two jobs shared the two cores in the main runs (timing contention).

C1 fitness: CONFIRMED. Features needed to outweigh one patient: PIMA 2, Heart 6, WDBC 7, Parkinson's 370 (n_tr = 0.8 n; α/n_tr vs 0.01/N). Q is mean of inner-fold accuracies, so α/n_tr is approximate. Lexicographic + MCC runs queued (lexi_*, mcc_*).
C2 Parkinson density: CONFIRMED (p chosen after seeing p = 0.5 outer results). Fix: inner-CV selection over p ∈ {0.05, 0.1, 0.2, 0.5}, 3 seeds, both engines (pdp* jobs + existing runs).
C3 ablation: CONFIRMED gap. A1–A4 jobs queued (WAFO-GA, 4 ds × 3 seeds). A5 = main run.
C5 learner pools: CONFIRMED. M1/M2/M3 pool = NB, SVM, DT, KNN, LR, RF; WAFO pool = LR, SVM, KNN, DT, RF, ET, HGB.
C6 seq mismatch: PARTLY CONFIRMED — mismatch measured: Seq GA 67–90 %, Seq PSO 70–100 % of folds (wafo/r2/stats/seq_mismatch.csv; 100 folds with saved info, Heart/WDBC seed 42 not saved).
C7/C8 NI + WAFO-PSO: CONFIRMED; full pairwise for both variants, margins 1/2/3, one-sided 95 % bounds → stats/pairwise.csv. PIMA WAFO-GA IUT p: δ=1 0.115, δ=2 0.041, δ=3 0.013; WAFO-PSO 0.318/0.133/0.047. WDBC WAFO-PSO IUT δ=2 p = 0.031.
C9 metrics: CONFIRMED; all metrics + majority baseline → stats/metrics_summary.csv. Parkinson's specificity ≈ 0.46–0.53 (majority 74.6 % positive). AUPRC not available for Heart/WDBC seed 42 (only Excel summaries saved) → 10 folds. SVM AUROC from Platt-scaled probabilities (SVC probability=True in final model; probability off during inner CV for speed).
C10 novelty: CONFIRMED; AutoDC and Binder et al. verified (literature_notes.md).
C11 Fig 1: CONFIRMED; redrawn (asc/img/arch_r3.png).
C12 Parkinson's: ALREADY CORRECT (753 = 755 columns − id − class); gender binary → text fixed.
C13 seeds: CONFIRMED inconsistency — Table 16 default learners use 5-fold × 3 repeats; WAFO arm uses 3 seeds; wording to be fixed.
C14 feature reduction: PARTLY CONFIRMED — 40 % is the 3-seed WAFO-GA mean (4.8/8), seed 42 = 30 %; full table → stats/feature_reduction.csv.
C15 caching: CONFIRMED wording issue; canonical cache implemented (R2_CANON); PIMA GA seed 42 identical accuracies, trained candidates 261→158 (fold 0).
C16 learner order: CONFIRMED gap; 5 random orders (PIMA/Heart, both engines) + argmax encoding queued.
C17 PSO-FS = GA-FS on PIMA: VERIFIED genuine (identical masks and predictions in all 5 folds, separate runs).
C18 GWO/WOA: VERIFIED +2.09/+3.13, +1.85/+2.22, −0.70/−0.35, +3.14/+5.15 pp (reviewer had −0.36, +5.14: rounding); seed 42 only.
C19 Pareto: PARTLY CONFIRMED — computed frontier (stats/pareto.csv): PIMA {WAFO-GA, M5}; Heart {WAFO-GA, M1}; WDBC {WAFO-GA, WAFO-PSO, M3, M6, M1}; Parkinson's {WAFO-PSO, M6}.
C20 runtimes: CONFIRMED — 41 s (main run, 2 jobs on 2 cores), 27 s (cost run), 24 s (single-process Table 14). Canonical-cache timing jobs to run alone at the end.
C21/C22 re-implementations: CONFIRMED wording problem; Karuppasamy = P-G-S (no GA), abstract 96.7 %, figure 97.5 %, SMOTE-ENN before split only in workflow figure. Kangra: fitness data not stated; 10-fold CV and 70/30 both mentioned. Text fixed.
C23 re-implementation table: to build in #24 from replication.py (70/30 vs 80/20, seeds 0–4, mean imputation whole data for Kangra "as reported", z-score + SMOTEENN before split for Karuppasamy "as reported").
Random search (new): PIMA seed 42 76.04 % (k 4.4), seed 7 75.78 %; WAFO-GA seed 42 77.21 %. RS ~100 s/fold vs WAFO-GA ~25 s (RS trains all 390 candidates; WAFO repeats candidates and hits cache).

C23 re-implementation protocols (replication.py, results_base/Replication_Results.xlsx; 5 random splits, seeds 0–4):
- Kangra "as reported": zeros → column mean over WHOLE dataset; 70/30 stratified split; z-score fitted on train; binary GA (pop 100, 50 gens) per classifier, fitness = accuracy on (a) test split or (b) 5-fold CV on train; six classifiers default settings. Leakage-free arm: nested CV (WAFO protocol).
- Karuppasamy "as reported": z-score on WHOLE data, SMOTE-ENN on WHOLE data, then stratified 80/20; zeros not imputed. Leakage-free arm: split first, median imputation + z-score + SMOTE-ENN inside training folds (imblearn pipeline). P-G-S = binary PSO (LR wrapper, α-fitness) → GridSearchCV (5-fold) for SVM, LR, KNN, DT → StackingClassifier (LR meta, cv=5).
- Karuppasamy reported per-model accuracies (their paper): SVM 91, LR 89.9, KNN 96.7, DT 96.6, stacking 97.5 → abstract's 96.7 % equals their KNN value; 97.5 % is the stacking value in their figure.
- Our resample-first stacking 96.10 ± 1.77; split-first 70.52 ± 4.07. This is an approximate re-implementation (wrapper learner, grids and PSO settings are ours), not exact replication.
- SMOTE creates interpolated synthetic samples, not copies; when applied before the split, test patients contribute to synthetic training points and ENN edits the pool from which the test set is drawn.
