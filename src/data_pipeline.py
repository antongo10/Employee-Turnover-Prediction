import os
from typing import Tuple, Optional
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DEFAULT_CSV_PATH = os.path.join(DATA_DIR, 'hr_data_sample.csv')


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def generate_synthetic_data(n: int = 300, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    departments = ["Engineering", "Sales", "HR", "Finance", "Operations"]
    roles = ["Analyst", "Manager", "Associate", "Senior", "Lead"]

    dept = rng.choice(departments, size=n)
    role = rng.choice(roles, size=n)
    tenure = rng.integers(1, 120, size=n) / 12.0  # years
    workload = rng.normal(45, 10, size=n)  # hours/week
    satisfaction = np.clip(rng.normal(0.6, 0.2, size=n), 0, 1)
    performance = np.clip(rng.normal(3.0, 0.7, size=n), 1, 5)  # 1-5

    # Attrition propensity driven by higher workload, lower satisfaction and performance, lower tenure
    logit = (
        0.03 * (workload - 40)
        - 2.0 * (satisfaction - 0.5)
        - 0.4 * (performance - 3.0)
        - 0.2 * (tenure - 2.0)
    )
    prob = 1 / (1 + np.exp(-logit))
    attrition = rng.binomial(1, np.clip(prob, 0.02, 0.95))

    df = pd.DataFrame({
        'employee_id': np.arange(1, n + 1),
        'department': dept,
        'role': role,
        'tenure': tenure.round(2),
        'workload': workload.round(1),
        'satisfaction': satisfaction.round(2),
        'performance_score': performance.round(2),
        'attrition': attrition,
    })
    return df


def save_csv(df: pd.DataFrame, path: str = DEFAULT_CSV_PATH) -> None:
    ensure_data_dir()
    df.to_csv(path, index=False)


def load_csv(path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    ensure_data_dir()
    if not os.path.exists(path):
        df = generate_synthetic_data()
        save_csv(df, path)
        return df
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Basic cleaning: drop duplicates, fill missing numerics with median, categoricals with mode
    df = df.drop_duplicates()
    for col in ['tenure', 'workload', 'satisfaction', 'performance_score']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    for col in ['department', 'role']:
        if col in df.columns:
            df[col] = df[col].astype('category')
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].mode().iloc[0])
    if 'attrition' in df.columns:
        df['attrition'] = pd.to_numeric(df['attrition'], errors='coerce').fillna(0).astype(int)
    return df


def get_features_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    label = df['attrition'] if 'attrition' in df.columns else None
    features = df[['department', 'role', 'tenure', 'workload', 'satisfaction', 'performance_score']].copy()
    return features, label


def load_dataset(path: str = DEFAULT_CSV_PATH) -> Tuple[pd.DataFrame, Optional[pd.Series], pd.DataFrame]:
    df = load_csv(path)
    df = clean_data(df)
    X, y = get_features_labels(df)
    return X, y, df