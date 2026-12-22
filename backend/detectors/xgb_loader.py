"""sklearn-free XGBoost JSON model wrapper for backend inference."""
import numpy as np
from xgboost import Booster, DMatrix


class XGBBoosterModel:
    def __init__(self, booster, best_iteration=None):
        self._booster = booster
        self.best_iteration = None if best_iteration is None else int(best_iteration)

    def get_booster(self):
        return self._booster

    def _iteration_range(self):
        if self.best_iteration is None:
            return (0, 0)
        return (0, self.best_iteration + 1)

    def predict(self, X, output_margin=False):
        return self._booster.predict(
            DMatrix(X),
            output_margin=output_margin,
            iteration_range=self._iteration_range(),
        )

    def predict_proba(self, X):
        probs = np.asarray(self.predict(X, output_margin=False), dtype=np.float64).ravel()
        return np.column_stack((1.0 - probs, probs))


def load_xgb_model(path, *, n_jobs=2, best_iteration=None):
    booster = Booster()
    booster.load_model(str(path))
    if n_jobs is not None:
        booster.set_param({'nthread': int(n_jobs)})
    return XGBBoosterModel(booster, best_iteration=best_iteration)
