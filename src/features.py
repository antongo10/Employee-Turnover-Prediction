from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {'workload', 'satisfaction'}.issubset(df.columns):
        df['workload_x_satisfaction'] = df['workload'] * df['satisfaction']
    return df


def build_preprocessor(categorical_features: List[str], numeric_features: List[str]) -> ColumnTransformer:
    interaction_transformer = FunctionTransformer(add_interactions, validate=False)

    # Numeric features include the interaction added via FunctionTransformer in pipeline
    numeric_pipeline = StandardScaler()
    categorical_pipeline = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_pipeline, categorical_features),
            ('num', numeric_pipeline, numeric_features + ['workload_x_satisfaction']),
        ],
        remainder='drop'
    )
    return preprocessor, interaction_transformer