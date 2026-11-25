# %% [markdown]
# ## 10. Framework architecture figures

# %%
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.environ.get("WAFO_OUT", "results"), "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight"})

def box(ax, x, y, w, h, text, fc, ec="#333", fs=9, bold=False, lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(ax, p, q, color="#333", ls="-", lw=1.3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))

# ---------------------------------------------------------------------------
# Figure A: overall framework
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 9.6)); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.06); ax.axis("off")
ax.text(0.5, 1.035, "Wrapper-based AutoML Optimization Framework (WAFO)", ha="center", va="top",
        fontsize=15, fontweight="bold")

# Stage 1: data + outer split
box(ax, 0.02, 0.86, 0.17, 0.07, "Healthcare datasets\n(PIMA · WDBC)", "#E8EEF7", bold=True)
box(ax, 0.23, 0.86, 0.24, 0.07, "Outer stratified 5-fold CV\n(80% train / 20% test per fold)", "#E8EEF7")
box(ax, 0.51, 0.86, 0.22, 0.07, "Pre-processing (fit on train only)\nzeros→NaN · median impute · z-score", "#E8EEF7")
arrow(ax, (0.19, 0.895), (0.23, 0.895)); arrow(ax, (0.47, 0.895), (0.51, 0.895))
box(ax, 0.77, 0.86, 0.21, 0.07, "Held-out test fold\n(used only in final evaluation)", "#FBE3E3", ec="#B03A2E", ls="--")
arrow(ax, (0.35, 0.93), (0.875, 0.93), color="#B03A2E", ls="--", rad=-0.12)

# Optimisation layer frame
ax.add_patch(FancyBboxPatch((0.02, 0.24), 0.96, 0.58, boxstyle="round,pad=0.005,rounding_size=0.02",
                            fc="#FAFAFA", ec="#777", lw=1, ls="--"))
ax.text(0.03, 0.805, "Optimisation layer (outer-train data only, inner 5-fold CV as fitness)", fontsize=10,
        fontweight="bold", color="#444")
arrow(ax, (0.62, 0.86), (0.62, 0.825))

# Baselines column
box(ax, 0.04, 0.69, 0.27, 0.09, "Baselines", "#EDEDED", bold=True, fs=10)
box(ax, 0.04, 0.60, 0.27, 0.07, "M1  Traditional ML\n6 classifiers, all features", "#F4F4F4", fs=8.5)
box(ax, 0.04, 0.51, 0.27, 0.07, "M2  PSO-FS  /  M3  GA-FS\nbinary wrapper + each classifier", "#F4F4F4", fs=8.5)
box(ax, 0.04, 0.42, 0.27, 0.07, "M4  AutoML (FLAML)\nmodel selection + HPO, all features", "#F4F4F4", fs=8.5)

# Sequential column
box(ax, 0.35, 0.69, 0.27, 0.09, "Mode 1 — Sequential hybrid\n(M5 PSO→AutoML, M6 GA→AutoML)", "#E3F1E3", bold=True, fs=9.5)
box(ax, 0.35, 0.585, 0.27, 0.08, "Stage 1: Metaheuristic FS\nbinary PSO / GA, fitness F(S)", "#F1F8F1", fs=8.5)
box(ax, 0.35, 0.475, 0.27, 0.08, "Optimal subset S*\n(chosen by inner CV)", "#F1F8F1", fs=8.5)
box(ax, 0.35, 0.365, 0.27, 0.08, "Stage 2: AutoML on S*\nalgorithm + hyper-parameters", "#F1F8F1", fs=8.5)
arrow(ax, (0.485, 0.585), (0.485, 0.555)); arrow(ax, (0.485, 0.475), (0.485, 0.445))

# Advanced column
box(ax, 0.66, 0.69, 0.30, 0.09, "Mode 2 — Advanced joint wrapper\nWAFO (M7, M8) · WAFO+ (M9, M10)", "#FDEBD9", bold=True, fs=9.5)
box(ax, 0.66, 0.595, 0.30, 0.075,
    "Encode one solution: [features | algorithm |\nhyper-params (+ resampling, threshold)]", "#FEF5EC", fs=8.3)
box(ax, 0.66, 0.50, 0.30, 0.07, "Decode → pipeline (S, A, λ [, sampler, t])\nscored by inner 5-fold CV", "#FEF5EC", fs=8.3)
box(ax, 0.66, 0.405, 0.30, 0.07, "Fitness = α·Q + (1−α)·(1 − |S|/N),  α = 0.99\nQ = CV accuracy (WAFO) or (MCC+1)/2 (WAFO+)", "#FEF5EC", fs=8.3)
box(ax, 0.66, 0.31, 0.30, 0.07, "PSO velocity/position update\nor GA selection · crossover · mutation", "#FEF5EC", fs=8.3)
arrow(ax, (0.81, 0.595), (0.81, 0.57)); arrow(ax, (0.81, 0.50), (0.81, 0.475)); arrow(ax, (0.81, 0.405), (0.81, 0.38))
arrow(ax, (0.96, 0.345), (0.96, 0.632), rad=0.45, color="#C4501B")
ax.text(0.988, 0.49, "iterate until\nbudget", fontsize=7.5, color="#C4501B", rotation=90, va="center")

# Output stage
box(ax, 0.04, 0.265, 0.58, 0.06, "Best configuration per method:  (S*, A*, λ*)", "#EAE6F4", fs=9.5, bold=True)
for x in (0.175, 0.485): arrow(ax, (x, 0.365 if x > 0.3 else 0.42), (x, 0.325))
arrow(ax, (0.66, 0.30), (0.62, 0.295))
box(ax, 0.10, 0.14, 0.36, 0.08, "Re-train on full outer-train fold", "#EAE6F4", fs=9.5)
box(ax, 0.54, 0.14, 0.40, 0.08, "Evaluate on held-out test fold (20%)", "#FBE3E3", ec="#B03A2E", fs=9.5)
arrow(ax, (0.33, 0.265), (0.28, 0.22)); arrow(ax, (0.46, 0.18), (0.54, 0.18))
box(ax, 0.04, 0.02, 0.92, 0.09,
    "Outputs (per method, pooled over 5 folds):  Accuracy · Precision · Recall · F1 · Specificity · AUC · MCC · Kappa\n"
    "Confusion matrix · Classification report · Execution time · #Features · Feature Reduction Ratio · Friedman & McNemar tests",
    "#E8EEF7", fs=9)
arrow(ax, (0.74, 0.14), (0.74, 0.11))
fig.savefig(os.path.join(OUT, "fig_framework_architecture.png")); fig.savefig(os.path.join(OUT, "fig_framework_architecture.pdf"))
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure B: solution encoding of the advanced mode
# ---------------------------------------------------------------------------
feats = ["Preg", "Gluc", "BP", "Skin", "Ins", "BMI", "DPF", "Age"]
vals = [0.12, 0.91, 0.33, 0.08, 0.27, 0.76, 0.64, 0.83]
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.set_xlim(0, 12.7); ax.set_ylim(0, 3.6); ax.axis("off")
x = 0.2
for f, v in zip(feats, vals):
    on = v > 0.5
    box(ax, x, 1.7, 0.95, 0.75, f"{v:.2f}", "#CFE3F5" if on else "#F2F2F2", fs=9)
    ax.text(x + 0.475, 1.45, f + ("  ✓" if on else "  ✗"), ha="center", fontsize=8, color="#2E5E99" if on else "#999")
    x += 1.0
box(ax, x + 0.1, 1.7, 1.05, 0.75, "0.90", "#FDEBD9", fs=9); ax.text(x + 0.62, 1.45, "→ HGB", ha="center", fontsize=8, color="#C4501B")
x += 1.25
for i, (v, lab) in enumerate([(0.41, "lr=0.04"), (0.55, "depth=5"), (0.20, "iter=100")]):
    box(ax, x, 1.7, 0.95, 0.75, f"{v:.2f}", "#E3F1E3", fs=9); ax.text(x + 0.475, 1.45, lab, ha="center", fontsize=8, color="#3B7D3B")
    x += 1.0
ax.annotate("", xy=(0.2, 2.75), xytext=(8.15, 2.75), arrowprops=dict(arrowstyle="<->", color="#2E5E99"))
ax.text(4.2, 2.85, "Feature genes (> 0.5 → selected)", ha="center", color="#2E5E99", fontsize=9.5)
ax.text(8.85, 2.85, "Algorithm gene", ha="center", color="#C4501B", fontsize=9.5)
ax.annotate("", xy=(9.65, 2.75), xytext=(12.15, 2.75), arrowprops=dict(arrowstyle="<->", color="#3B7D3B"))
ax.text(10.9, 2.85, "Hyper-parameter genes", ha="center", color="#3B7D3B", fontsize=9.5)
ax.text(6.2, 0.75, "Decoded candidate:  S = {Glucose, BMI, DPF, Age}  ·  A = HistGradientBoosting  ·  λ = (learning_rate, max_depth, max_iter)",
        ha="center", fontsize=9.5)
ax.text(6.2, 0.3, "Algorithm gene → one of {LR, SVM, KNN, DT, RF, ET, HGB}; hyper-parameter genes are decoded on each algorithm's own (log-)scale",
        ha="center", fontsize=8.5, color="#555")
ax.text(6.2, 3.4, "Solution encoding in the advanced joint wrapper (dimension = 8 + 1 + 3 = 12)", ha="center",
        fontsize=12, fontweight="bold")
fig.savefig(os.path.join(OUT, "fig_solution_encoding.png")); fig.savefig(os.path.join(OUT, "fig_solution_encoding.pdf"))
plt.close(fig)
print("Architecture figures saved to", OUT)

# ---------------------------------------------------------------------------
# Figure C: WAFO+ solution encoding (adds resampling + threshold genes)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(15, 3.8)); ax.set_xlim(0, 15.6); ax.set_ylim(0, 3.8); ax.axis("off")
x = 0.2
for f, v in zip(feats, vals):
    on = v > 0.5
    box(ax, x, 1.75, 0.95, 0.75, f"{v:.2f}", "#CFE3F5" if on else "#F2F2F2", fs=9)
    ax.text(x + 0.475, 1.5, f + ("  ✓" if on else "  ✗"), ha="center", fontsize=8, color="#2E5E99" if on else "#999")
    x += 1.0
box(ax, x + 0.1, 1.75, 1.05, 0.75, "0.62", "#FDEBD9", fs=9); ax.text(x + 0.62, 1.5, "→ RF", ha="center", fontsize=8, color="#C4501B")
x += 1.3
for v, lab in [(0.41, "n_est=112"), (0.55, "depth=9"), (0.20, "leaf=3")]:
    box(ax, x, 1.75, 0.95, 0.75, f"{v:.2f}", "#E3F1E3", fs=9); ax.text(x + 0.475, 1.5, lab, ha="center", fontsize=8, color="#3B7D3B")
    x += 1.0
box(ax, x + 0.15, 1.75, 1.05, 0.75, "0.81", "#EADCF5", fs=9); ax.text(x + 0.67, 1.5, "→ SMOTE-ENN", ha="center", fontsize=8, color="#6A3D9A")
box(ax, x + 1.4, 1.75, 1.05, 0.75, "0.46", "#F9D9DC", fs=9); ax.text(x + 1.92, 1.5, "→ t = 0.48", ha="center", fontsize=8, color="#B2182B")
ax.text(4.2, 2.9, "Feature genes", ha="center", color="#2E5E99", fontsize=9.5)
ax.text(8.9, 2.9, "Algorithm", ha="center", color="#C4501B", fontsize=9.5)
ax.text(11.0, 2.9, "Hyper-parameters", ha="center", color="#3B7D3B", fontsize=9.5)
ax.text(13.27, 2.9, "Resampling", ha="center", color="#6A3D9A", fontsize=9.5)
ax.text(14.52, 2.9, "Threshold", ha="center", color="#B2182B", fontsize=9.5)
ax.text(7.8, 0.85, "Resampling gene → {None, RandomOverSampler, SMOTE, SMOTE-ENN} (applied inside training folds only);  "
        "threshold gene → t ∈ [0.25, 0.75]", ha="center", fontsize=9)
ax.text(7.8, 0.4, "Fitness = α · (MCC + 1)/2 + (1 − α) · (1 − |S|/N),  α = 0.99,  inner 5-fold CV", ha="center", fontsize=9.5)
ax.text(7.8, 3.5, "WAFO+ solution encoding (dimension = 8 + 1 + 3 + 1 + 1 = 14)", ha="center", fontsize=12, fontweight="bold")
fig.savefig(os.path.join(OUT, "fig_wafo_plus_encoding.png")); fig.savefig(os.path.join(OUT, "fig_wafo_plus_encoding.pdf"))
plt.close(fig)
