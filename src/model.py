"""Boosted-tree classifier whose class weight is derived from each fit's own labels."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier


class BalancedXGBClassifier(ClassifierMixin, BaseEstimator):
    """Computing scale_pos_weight inside fit keeps validation-fold labels out of CV training."""

    def __init__(self, balance_classes=False, n_estimators=100, max_depth=3, learning_rate=0.1,
                 min_child_weight=1, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
                 n_jobs=1, random_state=42):
        self.balance_classes = balance_classes
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("BalancedXGBClassifier requires binary 0/1 labels with both classes present")
        positives = int((y == 1).sum())
        self.scale_pos_weight_ = float((y == 0).sum() / positives) if self.balance_classes else 1.0
        self.model_ = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda,
            scale_pos_weight=self.scale_pos_weight_, n_jobs=self.n_jobs, random_state=self.random_state,
        )
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(X)

    def get_booster(self):
        check_is_fitted(self, "model_")
        return self.model_.get_booster()
