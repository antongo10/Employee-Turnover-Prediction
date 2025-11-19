from typing import Dict, Any, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
import numpy as np


def build_logistic_model(preprocessor) -> Pipeline:
    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    pipe = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('clf', clf)
    ])
    return pipe


def build_tree_model(preprocessor) -> Pipeline:
    clf = DecisionTreeClassifier(max_depth=6, random_state=42)
    pipe = Pipeline(steps=[
        ('preprocess', preprocessor),
        ('clf', clf)
    ])
    return pipe


def get_feature_importance(model: Pipeline, feature_names: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Attempt to get feature importances or coefficients depending on model type
    clf = model.named_steps['clf']
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        importances = np.abs(clf.coef_).ravel()
    else:
        importances = np.zeros(len(feature_names))
    return feature_names, importances