import os
from typing import Dict
import numpy as np
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer

from data_pipeline import load_dataset, DEFAULT_CSV_PATH
from features import build_preprocessor
from models import build_logistic_model, build_tree_model
from evaluate import evaluate_binary


MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


def ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)


def main():
    X, y, df_full = load_dataset(DEFAULT_CSV_PATH)
    categorical = ['department', 'role']
    numeric = ['tenure', 'workload', 'satisfaction', 'performance_score']

    preprocessor, interaction_tf = build_preprocessor(categorical, numeric)

    # We will build a combined pipeline: interaction -> preprocessor -> model
    def combine(preprocessor: ColumnTransformer):
        from sklearn.pipeline import Pipeline
        return Pipeline(steps=[
            ('interaction', interaction_tf),
            ('preprocess', preprocessor),
        ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # Logistic Regression
    logreg_pipe = build_logistic_model(combine(preprocessor))
    logreg_pipe.fit(X_train, y_train)
    logreg_prob = logreg_pipe.predict_proba(X_test)[:, 1]
    logreg_metrics = evaluate_binary(y_test.values, logreg_prob)

    # Decision Tree
    tree_pipe = build_tree_model(combine(preprocessor))
    tree_pipe.fit(X_train, y_train)
    tree_prob = tree_pipe.predict_proba(X_test)[:, 1]
    tree_metrics = evaluate_binary(y_test.values, tree_prob)

    ensure_models_dir()
    dump(logreg_pipe, os.path.join(MODELS_DIR, 'logreg.joblib'))
    dump(tree_pipe, os.path.join(MODELS_DIR, 'tree.joblib'))

    print('Training complete. Metrics:')
    print('LogReg:', logreg_metrics)
    print('Tree   :', tree_metrics)


if __name__ == '__main__':
    main()