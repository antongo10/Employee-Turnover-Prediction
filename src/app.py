import os
import numpy as np
import pandas as pd
from joblib import load
import dash
from dash import html, dcc, dash_table
from dash.dependencies import Input, Output
import plotly.express as px

from data_pipeline import load_dataset, DEFAULT_CSV_PATH

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


def list_models():
    models = []
    for name in ['logreg', 'tree']:
        path = os.path.join(MODELS_DIR, f'{name}.joblib')
        if os.path.exists(path):
            models.append((name, path))
    return models


def load_model(name: str):
    path = os.path.join(MODELS_DIR, f'{name}.joblib')
    if not os.path.exists(path):
        return None
    return load(path)


X, y, df_full = load_dataset(DEFAULT_CSV_PATH)
available_models = [m[0] for m in list_models()]

app = dash.Dash(__name__)
app.title = 'Employee Attrition Risk'

app.layout = html.Div([
    html.H2('Employee Attrition Risk Dashboard'),
    html.Div([
        html.Label('Model'),
        dcc.Dropdown(options=[{'label': m.upper(), 'value': m} for m in ['logreg', 'tree']],
                     value=available_models[0] if available_models else 'logreg', id='model-select'),
        html.Label('Department'),
        dcc.Dropdown(options=[{'label': d, 'value': d} for d in sorted(df_full['department'].unique())] + [{'label': 'All', 'value': 'All'}],
                     value='All', id='dept-filter'),
    ], style={'display': 'flex', 'gap': '1rem', 'alignItems': 'center'}),

    html.Div([
        dcc.Graph(id='risk-by-dept'),
        dcc.Graph(id='feature-importance'),
    ], style={'display': 'flex', 'gap': '1rem'}),

    html.H3('Top High-Risk Employees'),
    dash_table.DataTable(id='high-risk-table', page_size=10,
                         style_table={'overflowX': 'auto'},
                         style_cell={'textAlign': 'left'})
])


@app.callback(
    [Output('risk-by-dept', 'figure'), Output('feature-importance', 'figure'), Output('high-risk-table', 'data'), Output('high-risk-table', 'columns')],
    [Input('model-select', 'value'), Input('dept-filter', 'value')]
)
def update_dashboard(model_name, dept):
    model = load_model(model_name)
    if model is None:
        # If models are not trained yet, return placeholders
        fig_placeholder = px.scatter(x=[0], y=[0], title='No model found. Run: python src/train.py')
        return fig_placeholder, fig_placeholder, [], []

    df = df_full.copy()
    if dept and dept != 'All':
        df = df[df['department'] == dept]

    # Predict probabilities
    X_df = df[['department', 'role', 'tenure', 'workload', 'satisfaction', 'performance_score']]
    probs = model.predict_proba(X_df)[:, 1]
    df['attrition_risk'] = probs

    # Risk by department
    risk_by_dept = df.groupby('department')['attrition_risk'].mean().reset_index()
    fig_risk = px.bar(risk_by_dept, x='department', y='attrition_risk', title='Average Attrition Risk by Department',
                      labels={'attrition_risk': 'Risk (0-1)'})

    # Feature importance
    # Try retrieving the feature names from the preprocessing pipeline
    preprocess = model.named_steps['preprocess']
    try:
        # OneHotEncoder feature names + numeric names
        cat_names = preprocess.named_transformers_['cat'].get_feature_names_out(['department', 'role'])
        num_names = np.array(['tenure', 'workload', 'satisfaction', 'performance_score', 'workload_x_satisfaction'])
        feature_names = np.concatenate([cat_names, num_names])
    except Exception:
        feature_names = np.array([f'f{i}' for i in range(model.named_steps['clf'].n_features_in_)])

    clf = model.named_steps['clf']
    if hasattr(clf, 'feature_importances_'):
        importances = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        importances = np.abs(clf.coef_).ravel()
    else:
        importances = np.zeros_like(feature_names, dtype=float)

    imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    imp_df = imp_df.sort_values('importance', ascending=False).head(20)
    fig_imp = px.bar(imp_df, x='feature', y='importance', title=f'Feature Importance ({model_name.upper()})')

    # High-risk employees table
    df_sorted = df.sort_values('attrition_risk', ascending=False)
    table_cols = [
        {'name': 'employee_id', 'id': 'employee_id'},
        {'name': 'department', 'id': 'department'},
        {'name': 'role', 'id': 'role'},
        {'name': 'tenure', 'id': 'tenure'},
        {'name': 'workload', 'id': 'workload'},
        {'name': 'satisfaction', 'id': 'satisfaction'},
        {'name': 'performance_score', 'id': 'performance_score'},
        {'name': 'attrition_risk', 'id': 'attrition_risk'},
    ]
    table_data = df_sorted.head(50).to_dict('records')

    return fig_risk, fig_imp, table_data, table_cols


if __name__ == '__main__':
    # Dash >=3 uses app.run instead of app.run_server
    app.run(host='127.0.0.1', port=8050, debug=True)