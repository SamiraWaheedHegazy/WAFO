# Mean vs median imputation for the 6 baseline classifiers on PIMA, same outer folds (seed 42)
import sys, json, numpy as np
sys.path.insert(0, os.environ.get("WAFO_ROOT", "."))
import os; os.environ["WAFO_OUT"] = os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "tmp_imp"
import wafo_framework as W
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
skf = StratifiedKFold(5, shuffle=True, random_state=42)
out = {}
for name, clf in W.base_classifiers(42).items():
    r = {}
    for st in ["median", "mean"]:
        p = Pipeline([("imp", SimpleImputer(strategy=st)), ("sc", StandardScaler()), ("clf", clf)])
        r[st] = float(cross_val_score(p, W.X_all, W.y_all, cv=skf, scoring="accuracy").mean() * 100)
    out[name] = r; print(name, r, flush=True)
json.dump(out, open(os.path.join(os.environ.get("WAFO_ROOT", "."), "exp2") + "/" + "impute.json", "w"), indent=1)
