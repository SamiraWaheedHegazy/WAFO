# Fold-local preprocessing for FLAML (round-4 revision, comment M4).
# In the main runs, median imputation and standardisation were fitted on the whole outer-training set before
# FLAML ran its own internal 5-fold CV, so FLAML's internal validation folds had seen the imputer/scaler.
# Here every FLAML learner is wrapped so that the imputer and scaler are refitted on whatever data that learner
# is trained on (each internal CV training split, and the final refit on the outer-training set), and applied
# to the data it predicts. The outer test fold is never used for fitting anything, as before.
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from flaml import AutoML
from flaml.automl.task.factory import task_factory

DEFAULT = ["lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth", "lrl1"]   # FLAML 2.1.2 default list here
FIT_LOG = []        # (n rows the imputer was fitted on) for each fit, to verify the protocol


def _wrap(base):
    class FoldLocal(base):
        def fit(self, X_train, y_train, budget=None, free_mem_ratio=0, **kw):
            self._fl = None
            return super().fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **kw)

        def _preprocess(self, X):
            X = super()._preprocess(X)
            X = np.asarray(X, dtype=float)
            if getattr(self, "_fl", None) is None:
                imp = SimpleImputer(strategy="median").fit(X)
                sc = StandardScaler().fit(imp.transform(X))
                self._fl = (imp, sc)
                FIT_LOG.append(X.shape[0])
            imp, sc = self._fl
            return sc.transform(imp.transform(X))
    FoldLocal.__name__ = "FoldLocal_" + base.__name__
    return FoldLocal


def fold_local_automl(names=DEFAULT):
    """An AutoML object with fold-local versions of the given learners registered as '<name>_fl'."""
    t = task_factory("classification")
    a = AutoML()
    for n in names:
        a.add_learner(n + "_fl", _wrap(t.estimator_class_from_str(n)))
    return a, [n + "_fl" for n in names]
