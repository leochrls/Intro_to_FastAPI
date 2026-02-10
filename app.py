import dash
from dash import dcc, html, Input, Output, State, ctx, MATCH, ALL
import dash_bootstrap_components as dbc
import requests
import pandas as pd
import plotly.io as pio
import plotly.graph_objects as go
import plotly.express as px
import json
import os
from dash.exceptions import PreventUpdate

# --- CONFIGURATION ---
BASE_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
from dash import dash_table
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY], suppress_callback_exceptions=True)
app.title = "Data Science Pipeline"

# --- STYLES ---
SIDEBAR_STYLE = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "16rem",
    "padding": "2rem 1rem",
    "background-color": "#f8f9fa",
}

CONTENT_STYLE = {
    "margin-left": "18rem",
    "margin-right": "2rem",
    "padding": "2rem 1rem",
}

# --- UTILITAIRES ---
def fetch_api(endpoint, payload=None, method="POST"):
    try:
        url = f"{BASE_URL}{endpoint}"
        if method == "POST":
            r = requests.post(url, json=payload)
        else:
            r = requests.get(url)
        if r.status_code == 200:
            json_resp = r.json()
            # On essaie de combiner result et artifacts
            res = json_resp.get('result', {})
            artifacts = json_resp.get('artifacts', {})
            
            # Si res est un dict, on injecte les artifacts dedans
            if isinstance(res, dict):
                res['artifacts'] = artifacts
            # Si res est None ou autre, on regarde si on a des artifacts
            elif res is None and artifacts:
                res = {'artifacts': artifacts}
                
            return res, None
        else:
            return None, f"Erreur {r.status_code}: {r.text}"
    except Exception as e:
        return None, str(e)

# --- COMPONENTS ---

# --- HELPER COMPONENTS ---
def make_breadcrumb(active_phase):
    return dbc.Breadcrumb(
        items=[
            {"label": "Accueil", "href": "/", "external_link": True},
            {"label": active_phase, "active": True},
        ],
        className="mb-4"
    )

sidebar = html.Div(
    [
        html.H2("DataApp", className="display-4"),
        html.Hr(),
        html.P("Pipeline Data Science", className="lead"),
        dbc.Nav(
            [
                dbc.NavLink("1. Nettoyage", href="/", active="exact"),
                dbc.NavLink("2. EDA", href="/eda", active="exact"),
                dbc.NavLink("3. Multivarié", href="/multivar", active="exact"),
                dbc.NavLink("4. Machine Learning", href="/ml", active="exact"),
                dbc.NavLink("5. Tuning", href="/tuning", active="exact"),
            ],
            vertical=True,
            pills=True,
        ),
        html.Hr(),
        html.H5("Dataset Actif"),
        html.Div(id="sidebar-info", children=[
            dbc.Badge("Aucun dataset", color="secondary", className="mr-1"),
        ]),
        # Store pour les stats sidebar (optionnel si on veut plus de détails)
        dcc.Store(id='store-sidebar-stats', storage_type='session'),
    ],
    style=SIDEBAR_STYLE,
)

content = html.Div(id="page-content", style=CONTENT_STYLE)

# --- LAYOUT ---
app.layout = html.Div([
    dcc.Location(id="url"),
    # GLOBAL STORES
    dcc.Store(id='store-dataset-id', storage_type='session'), # Dataset ID GLOBAL
    dcc.Store(id='store-cleaner-id', storage_type='session'),
    dcc.Store(id='store-model-id', storage_type='session'),
    
    sidebar,
    content
])

# --- PAGE LAYOUTS ---

def layout_clean():
    return html.Div([
        make_breadcrumb("1. Nettoyage & Préparation"),
        
        # Stepper simulé
        dbc.Row([
            dbc.Col([
                dbc.Progress(value=20, label="Phase 1/5", color="primary", className="mb-3", style={"height": "20px"}),
            ])
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("🛠️ Génération de Données"),
                    dbc.CardBody([
                        dbc.Button("🔄 Générer Nouveau Dataset", id="btn-gen-clean", color="primary", className="mb-2 w-100"),
                        dbc.Tooltip("Crée un jeu de données synthétique avec Outliers et NaNs", target="btn-gen-clean"),
                        html.Div(id="out-gen-clean")
                    ])
                ], className="mb-4 shadow-sm"),
                
                dbc.Card([
                    dbc.CardHeader("⚙️ Configuration Cleaner"),
                    dbc.CardBody([
                        html.Label("Stratégie Imputation :"),
                        dcc.Dropdown(
                            id="sel-impute",
                            options=[
                                {"label": "Moyenne", "value": "mean"},
                                {"label": "Médiane", "value": "median"},
                                {"label": "Mode", "value": "most_frequent"}
                            ],
                            value="mean",
                            clearable=False,
                            className="mb-2"
                        ),
                        dbc.Button("🎓 Apprendre (Fit)", id="btn-fit-clean", color="info", className="mb-2 w-100"),
                        dbc.Tooltip("Calcule les statistiques (moyenne/mode) sur le dataset", target="btn-fit-clean"),
                        html.Div(id="out-fit-clean")
                    ])
                ], className="mb-4 shadow-sm"),

                dbc.Card([
                    dbc.CardHeader("✨ Transformation"),
                    dbc.CardBody([
                        dbc.Button("✨ Nettoyer les Données", id="btn-trans-clean", color="success", className="mb-2 w-100"),
                        dbc.Tooltip("Applique le nettoyage et sauvegarde le dataset propre", target="btn-trans-clean"),
                        html.Div(id="out-trans-clean")
                    ])
                ], className="mb-4 shadow-sm"),
            ], md=4),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("👀 Aperçu des Données (Top 10)"),
                    dbc.CardBody([
                        dcc.Loading(
                            dash_table.DataTable(
                                id='table-clean-preview',
                                style_table={'overflowX': 'auto'},
                                style_cell={'textAlign': 'left', 'padding': '5px'},
                                style_header={'backgroundColor': 'white', 'fontWeight': 'bold'},
                                page_size=10
                            ),
                            type="dot"
                        )
                    ])
                ], className="shadow-sm h-100")
            ], md=8)
        ])
    ])

def layout_eda():
    return html.Div([
        make_breadcrumb("2. Analyse Exploratoire (EDA)"),
        
        dbc.Row([
            dbc.Col([
                dbc.Button("📊 Générer les Graphiques", id="btn-show-eda", color="primary", className="mb-3"),
                dbc.Tooltip("Lance le calcul des statistiques et génère les graphiques", target="btn-show-eda"),
            ])
        ]),
        
        html.Div(id="eda-status"),
        
        dcc.Loading(
            dbc.Tabs([
                dbc.Tab(label="Distributions", tab_id="tab-dist", children=[
                    html.Div(id="content-dist", className="p-3")
                ]),
                dbc.Tab(label="Corrélations", tab_id="tab-corr", children=[
                    html.Div(id="content-corr", className="p-3")
                ]),
                dbc.Tab(label="Relations", tab_id="tab-rel", children=[
                    html.Div(id="content-rel", className="p-3")
                ]),
            ], id="tabs-eda", active_tab="tab-dist"),
            type="dot"
        )
    ])


def layout_mv():
    return html.Div([
        make_breadcrumb("3. Analyse Multivariée"),
        
        dbc.Row([
            # Colonne Controls
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("⚙️ Paramètres PCA"),
                    dbc.CardBody([
                        dbc.Label("Nombre de Composantes :"),
                        dcc.Slider(2, 6, 1, value=2, id="slider-pca", marks={i: str(i) for i in range(2,7)}),
                        dbc.Checkbox(id="check-scale-pca", label="StandardScaler", value=True, className="mb-3"),
                        dbc.Button("Calculer PCA", id="btn-pca", color="primary", className="w-100"),
                    ])
                ], className="mb-4 shadow-sm"),

                dbc.Card([
                    dbc.CardHeader("⚙️ Paramètres Clustering"),
                    dbc.CardBody([
                        dbc.Label("K Max (pour Elbow) :"),
                        dcc.Slider(2, 10, 1, value=5, id="slider-k", marks={i: str(i) for i in range(2,11)}),
                        dbc.Checkbox(id="check-scale-cluster", label="StandardScaler", value=True, className="mb-3"),
                        dbc.Button("Lancer Clustering", id="btn-kmeans", color="primary", className="w-100 mt-3"),
                    ])
                ], className="mb-4 shadow-sm"),
            ], md=3),
            
            # Colonne Résultats Tabs
            dbc.Col([
                dbc.Tabs([
                    dbc.Tab(label="Analyse PCA", tab_id="tab-pca", children=[
                        html.Div(id="out-pca-status", className="mt-2"),
                        dbc.Row([
                            dbc.Col(dcc.Graph(id="graph-scree"), md=6),
                            dbc.Col(dcc.Graph(id="graph-biplot"), md=6),
                        ])
                    ]),
                    dbc.Tab(label="Clustering (K-Means)", tab_id="tab-cluster", children=[
                        html.Div(id="out-cluster-status", className="mt-2"),
                        dbc.Row([
                            dbc.Col(dcc.Graph(id="graph-elbow"), md=6),
                            dbc.Col(dcc.Graph(id="graph-silhouette"), md=6),
                        ])
                    ]),
                ], active_tab="tab-pca")
            ], md=9)
        ])
    ])


def layout_ml():
    return html.Div([
        make_breadcrumb("4. Machine Learning (Supervisé)"),
        
        dbc.Row([
            # Colonne Gauche: Entraînement & Prédiction
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("⚙️ Entraînement"),
                    dbc.CardBody([
                        dbc.Label("Algorithme :"),
                        dbc.Select(id="sel-model", options=[
                            {"label": "Random Forest", "value": "rf"},
                            {"label": "Logistic Regression", "value": "logreg"}
                        ], value="rf", className="mb-3"),
                        dbc.Button("Entraîner le Modèle", id="btn-train", color="success", className="w-100"),
                    ])
                ], className="mb-4 shadow-sm"),
                
                dbc.Card([
                    dbc.CardHeader("🚀 Prédiction Temps Réel"),
                    dbc.CardBody([
                         dbc.Row([
                            dbc.Col(dbc.Input(id="in-x1", placeholder="x1", type="number", value=0.5), width=6, className="mb-2"),
                            dbc.Col(dbc.Input(id="in-x4", placeholder="x4 (Moy=50)", type="number", value=50), width=6, className="mb-2"),
                         ]),
                        dbc.Select(id="in-seg", options=[
                            {"label": "Segment A", "value": "A"},
                            {"label": "Segment B", "value": "B"},
                            {"label": "Segment C", "value": "C"}
                        ], value="A", className="mb-3"),
                        dbc.Button("Prédire", id="btn-predict", color="dark", outline=True, className="w-100", disabled=True),
                        html.Div(id="out-predict", className="mt-3")
                    ])
                ], className="shadow-sm")
            ], md=4),
            
            # Colonne Droite: Dashboard Résultats
            dbc.Col([
                html.H4("Tableau de Bord Performance", className="mb-3"),
                
                # Cartes Métriques
                dbc.Row([
                    dbc.Col(dbc.Card([
                        dbc.CardBody([html.H2(id="val-acc", children="-", className="text-success"), html.P("Accuracy")])
                    ], className="text-center shadow-sm mb-3"), width=4),
                    dbc.Col(dbc.Card([
                        dbc.CardBody([html.H2(id="val-f1", children="-", className="text-info"), html.P("F1 Score")])
                    ], className="text-center shadow-sm mb-3"), width=4),
                    dbc.Col(dbc.Card([
                        dbc.CardBody([html.H2(id="val-auc", children="-", className="text-warning"), html.P("AUC-ROC")])
                    ], className="text-center shadow-sm mb-3"), width=4),
                ]),
                
                # Graphiques
                html.Div(id="div-ml-plots", children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id="graph-cm"), md=4),
                        dbc.Col(dcc.Graph(id="graph-roc"), md=4),
                        dbc.Col(dcc.Graph(id="graph-radar"), md=4),
                    ])
                ], style={"display": "none"})
                
            ], md=8)
        ])
    ])



def layout_tuning():
    return dbc.Container([
        html.H2("Phase 5: Tuning & Explicabilité", className="mb-4 text-warning"),
        
        # Row 1: Tuning Global & Feature Importance Global
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("🛠️ Optimisation (GridSearch)"),
                    dbc.CardBody([
                        html.P("Optimise les hyperparamètres (LogReg).", className="small text-muted"),
                        dbc.Button("Lancer GridSearch", id="btn-tune", color="warning", className="w-100"),
                        html.Div(id="out-tune", className="mt-2")
                    ])
                ], className="mb-4 shadow-sm")
            ], md=4),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("🌍 Feature Importance Globale"),
                    dbc.CardBody([
                        dbc.Button("Afficher Importance", id="btn-explain", color="info", className="mb-2"),
                        dcc.Graph(id="graph-explain", style={"height": "300px"})
                    ])
                ], className="mb-4 shadow-sm")
            ], md=8)
        ]),

        # Row 2: Explainability Local (Waterfall)
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("📍 Explication Locale (Waterfall)"),
                    dbc.CardBody([
                         dbc.Row([
                            dbc.Col(dbc.Input(id="in-ex-x1", placeholder="x1", type="number", value=0.5), width=4),
                            dbc.Col(dbc.Input(id="in-ex-x4", placeholder="x4", type="number", value=50), width=4),
                            dbc.Col(dbc.Select(id="in-ex-seg", options=[
                                {"label": "Seg A", "value": "A"},
                                {"label": "Seg B", "value": "B"},
                                {"label": "Seg C", "value": "C"}
                            ], value="A"), width=4),
                         ], className="mb-3"),
                        dbc.Button("Expliquer cette Prédiction", id="btn-explain-local", color="dark", outline=True, className="w-100"),
                        dcc.Graph(id="graph-waterfall", className="mt-3")
                    ])
                ], className="shadow-sm")
            ], md=12)
        ])
    ])


# --- ROUTER CALLBACK ---
@app.callback(Output("page-content", "children"), [Input("url", "pathname")])
def render_page_content(pathname):
    if pathname == "/":
        return layout_clean()
    elif pathname == "/eda":
        return layout_eda()
    elif pathname == "/multivar":
        return layout_mv()
    elif pathname == "/ml":
        return layout_ml()
    elif pathname == "/tuning":
        return layout_tuning()
    return html.Div(
        [
            html.H1("404: Not found", className="text-danger"),
            html.Hr(),
            html.P(f"The pathname {pathname} was not recognised..."),
        ],
        className="p-5 bg-light rounded-3",
    )


# --- CALLBACKS LOGIC ---

# 1. CLEANING

# 1. SIDEBAR
@app.callback(
    Output("sidebar-info", "children"),
    Input("store-dataset-id", "data")
)
def update_sidebar(dataset_id):
    if not dataset_id:
        return dbc.Badge("Aucun dataset", color="secondary")
    return dbc.Badge(f"ID: {dataset_id[:8]}", color="success", className="p-2")

# 2. CLEANING
@app.callback(
    [Output("out-gen-clean", "children"), 
     Output("store-dataset-id", "data"), 
     Output("table-clean-preview", "data"), 
     Output("table-clean-preview", "columns")],
    Input("btn-gen-clean", "n_clicks"),
    prevent_initial_call=True
)
def gen_clean(n):
    res, err = fetch_api("/dataset/generate", {"phase": "clean", "seed": 42, "n": 500})
    if err: 
        return dbc.Alert(f"Erreur: {err}", color="danger"), dash.no_update, [], []
    
    msg = dbc.Alert(f"Dataset généré avec succès ({res['total_rows']} lignes)", color="success", dismissable=True)
    
    # Format DataTable
    columns = [{"name": i, "id": i} for i in res['columns']]
    data = res['sample']
    
    return msg, res['dataset_id'], data, columns

@app.callback(
    [Output("out-fit-clean", "children"), Output("store-cleaner-id", "data")],
    Input("btn-fit-clean", "n_clicks"),
    State("store-dataset-id", "data"),
    State("sel-impute", "value"),
    prevent_initial_call=True
)
def fit_clean(n, dataset_id, strategy):
    if not dataset_id: return dbc.Alert("Veuillez d'abord générer un dataset.", color="warning"), dash.no_update
    
    res, err = fetch_api("/clean/fit", {"dataset_id": dataset_id, "impute_strategy": strategy})
    if err: return dbc.Alert(f"Erreur: {err}", color="danger"), dash.no_update
    
    return dbc.Alert("Nettoyeur entraîné avec succès", color="success", dismissable=True), res['cleaner_id']

@app.callback(
    [Output("out-trans-clean", "children"), 
     Output("store-dataset-id", "data", allow_duplicate=True),
     Output("table-clean-preview", "data", allow_duplicate=True),
     Output("table-clean-preview", "columns", allow_duplicate=True)],
    Input("btn-trans-clean", "n_clicks"),
    State("store-dataset-id", "data"),
    State("store-cleaner-id", "data"),
    prevent_initial_call=True
)
def trans_clean(n, dataset_id, cleaner_id):
    if not dataset_id or not cleaner_id: 
        return dbc.Alert("Il manque le Dataset ou le Cleaner (Fit).", color="warning"), dash.no_update, dash.no_update, dash.no_update
        
    res, err = fetch_api("/clean/transform", {"dataset_id": dataset_id, "cleaner_id": cleaner_id})
    if err: return dbc.Alert(f"Erreur: {err}", color="danger"), dash.no_update, dash.no_update, dash.no_update
    
    c = res['counters']
    msg = dbc.Alert([
        html.H5("Nettoyage Terminé !", className="alert-heading"),
        html.Hr(),
        html.P(f"Valeurs Imputées : {c['imputed']}"),
        html.P(f"Outliers Traités : {c['outliers_processed']}"),
        html.P(f"Lignes Supprimées : {c['rows_dropped']}"),
    ], color="success", dismissable=True)
    
    # Update Preview
    preview_data = res.get('preview', [])
    if preview_data:
        columns = [{"name": i, "id": i} for i in preview_data[0].keys()]
    else:
        columns = []
        
    return msg, res['processed_dataset_id'], preview_data, columns

# 2. EDA
@app.callback(
    [Output("content-dist", "children"), 
     Output("content-corr", "children"), 
     Output("content-rel", "children"), 
     Output("eda-status", "children")],
    Input("btn-show-eda", "n_clicks"),
    State("store-dataset-id", "data"),
    prevent_initial_call=True
)
def show_plots(n, dataset_id):
    if not dataset_id:
        return [], [], [], dbc.Alert("Veuillez d'abord générer un dataset.", color="warning")
    
    try:
        r = requests.post(f"{BASE_URL}/eda/plots", json={"dataset_id": dataset_id})
        if r.status_code != 200:
             return [], [], [], dbc.Alert(f"Erreur API: {r.text}", color="danger")
        
        full_json = r.json()
        artifacts = full_json.get("artifacts") or full_json.get("result", {}).get("artifacts")
        
        if not artifacts: 
            return [], [], [], dbc.Alert("Pas de graphiques reçus.", color="warning")
        
        # 1. Distributions
        dist_plots = []
        for name, plot_json in artifacts.items():
            if name.startswith("dist_") or name.startswith("bar_"):
                fig = pio.from_json(plot_json)
                dist_plots.append(dbc.Col(dcc.Graph(figure=fig), md=6, className="mb-4"))
        
        # 2. Corrélations
        corr_plots = []
        if "corr_matrix" in artifacts:
            fig = pio.from_json(artifacts["corr_matrix"])
            corr_plots.append(dbc.Col(dcc.Graph(figure=fig, style={"height": "600px"}), md=12))
            
        # 3. Relations
        rel_plots = []
        if "pairplot" in artifacts:
             fig = pio.from_json(artifacts["pairplot"])
             rel_plots.append(dbc.Col(dcc.Graph(figure=fig, style={"height": "800px"}), md=12))
        
        return dbc.Row(dist_plots), dbc.Row(corr_plots), dbc.Row(rel_plots), None

    except Exception as e:
        return [], [], [], dbc.Alert(str(e), color="danger")

# 3. MV
@app.callback(
    [Output("out-pca-status", "children"), 
     Output("graph-scree", "figure"), 
     Output("graph-biplot", "figure")],
    Input("btn-pca", "n_clicks"),
    State("slider-pca", "value"), 
    State("check-scale-pca", "value"),
    State("store-dataset-id", "data"),
    prevent_initial_call=True
)
def run_pca(n, n_comps, scale, dataset_id):
    if not dataset_id: return dbc.Alert("Pas de Dataset !", color="danger"), {}, {}
    
    try:
        # 1. Fit & Transform (pour les loadings si besoin, mais ici on appelle directement les plots)
        # On appelle le nouvel endpoint /pca/plots qui fait tout
        res, err = fetch_api("/mv/pca/plots", {"dataset_id": dataset_id, "n_components": n_comps, "scale": scale})
        
        if err: return dbc.Alert(err, color="danger"), {}, {}
        
        artifacts = res.get("artifacts", {})
        scree = pio.from_json(artifacts.get("scree_plot", "{}"))
        biplot = pio.from_json(artifacts.get("biplot", "{}"))
        
        return dbc.Alert("PCA Calculée avec succès", color="success", dismissable=True), scree, biplot
        
    except Exception as e:
        return dbc.Alert(f"Erreur: {str(e)}", color="danger"), {}, {}

@app.callback(
    [Output("out-cluster-status", "children"), 
     Output("graph-elbow", "figure"), 
     Output("graph-silhouette", "figure")],
    Input("btn-kmeans", "n_clicks"),
    State("slider-k", "value"), # Ici c'est K Max
    State("check-scale-cluster", "value"),
    State("store-dataset-id", "data"),
    prevent_initial_call=True
)
def run_kmeans(n, k_max, scale, dataset_id):
    if not dataset_id: return dbc.Alert("Pas de Dataset !", color="danger"), {}, {}
    
    try:
        # Note: k_max est passé comme paramètre "k" à l'endpoint qui gère le range
        res, err = fetch_api("/mv/cluster/plots", {"dataset_id": dataset_id, "k": k_max, "scale": scale})
        
        if err: return dbc.Alert(err, color="danger"), {}, {}
        
        artifacts = res.get("artifacts", {})
        elbow = pio.from_json(artifacts.get("elbow_plot", "{}"))
        silhouette = pio.from_json(artifacts.get("silhouette_plot", "{}"))
        
        return dbc.Alert(f"Clustering (K=2..{k_max}) analysé", color="success", dismissable=True), elbow, silhouette
        
    except Exception as e:
        return dbc.Alert(f"Erreur: {str(e)}", color="danger"), {}, {}

# 4. ML
@app.callback(
    [Output("val-acc", "children"), 
     Output("val-f1", "children"), 
     Output("val-auc", "children"),
     Output("graph-cm", "figure"),
     Output("graph-roc", "figure"),
     Output("graph-radar", "figure"),
     Output("div-ml-plots", "style"),
     Output("store-model-id", "data"), 
     Output("btn-predict", "disabled")],
    Input("btn-train", "n_clicks"),
    State("sel-model", "value"), 
    State("store-dataset-id", "data"),
    prevent_initial_call=True
)
def train_model(n, model_type, dataset_id):
    if not dataset_id: 
        return "-", "-", "-", {}, {}, {}, {"display": "none"}, None, True
    
    # 1. Entraînement
    res, err = fetch_api("/ml/train", {"dataset_id": dataset_id, "model_type": model_type})
    if err: 
        # On pourrait afficher une alerte ici, mais le Output ne le permet pas facilement avec ce layout
        # On va utiliser val-acc pour l'erreur temporairement ou ajouter un Output Alert
        return "Err", "Err", "Err", {}, {}, {}, {"display": "none"}, None, True
    
    m = res['metrics']
    model_id = res['model_id']
    
    # 2. Récupération des Plots
    res_plots, err_plots = fetch_api(f"/ml/model-plots/{model_id}", method="GET")
    
    cm_fig = {}
    roc_fig = {}
    radar_fig = {}
    
    if res_plots and "artifacts" in res_plots:
        arts = res_plots["artifacts"]
        if "confusion_matrix" in arts:
            cm_fig = pio.from_json(arts["confusion_matrix"])
        if "roc_curve" in arts:
            roc_fig = pio.from_json(arts["roc_curve"])
        if "radar_chart" in arts:
            radar_fig = pio.from_json(arts["radar_chart"])
            
    # Formattage AUC
    auc_val = f"{m['auc']:.2f}" if m['auc'] else "N/A"
    
    return f"{m['accuracy']:.2f}", f"{m['f1']:.2f}", auc_val, cm_fig, roc_fig, radar_fig, {"display": "block"}, model_id, False

@app.callback(
    Output("out-predict", "children"),
    Input("btn-predict", "n_clicks"),
    State("store-model-id", "data"), 
    State("in-x1", "value"), 
    State("in-x4", "value"), 
    State("in-seg", "value"),
    prevent_initial_call=True
)
def predict(n, model_id, x1, x4, seg):
    if not model_id: return dbc.Alert("Modèle non entraîné !", color="warning")
    
    fake_data = [{"x1": x1, "x2": 10, "x3": 0.5, "x4": x4, "x5": 1, "x6": 5, "segment": seg}]
    res, err = fetch_api("/ml/predict", {"model_id": model_id, "data": fake_data})
    if err: return dbc.Alert(f"Erreur: {err}", color="danger")
    p = res[0]
    return dbc.Alert(f"Prédiction: {p['prediction']} (Proba: {p.get('probability', 0):.2f})", color="dark")

# 5. TUNING
@app.callback(
    Output("out-tune", "children"),
    Input("btn-tune", "n_clicks"),
    State("store-dataset-id", "data"), 
    prevent_initial_call=True
)
def tune(n, dataset_id):
    if not dataset_id: return dbc.Alert("Pas de Dataset !", color="danger")
    res, err = fetch_api("/ml2/tune", {"dataset_id": dataset_id, "model_type": "logreg", "cv": 3})
    if err: return dbc.Alert(err, color="danger")
    return dbc.Alert(f"Best CV Score: {res['best_cv_score']:.4f} | Params: {res['best_params']}", color="success")

@app.callback(
    Output("graph-explain", "figure"),
    Input("btn-explain", "n_clicks"),
    State("store-model-id", "data"), 
    prevent_initial_call=True
)
def explain(n, model_id):
    if not model_id: return dash.no_update
    
    try:
        res, err = fetch_api(f"/ml2/feature-importance/{model_id}", method="GET")
        
        # DEBUG
        print(f"DEBUG APP Explain: Err={err}, Res={res}")
        
        if err: return {
            "layout": {
                "title": f"Erreur API: {err}",
                "xaxis": {"visible": False},
                "yaxis": {"visible": False}
            }
        }
        
        if not res or 'top_features' not in res:
             return {
                "layout": {
                    "title": "Aucune donnée de Feature Importance reçue",
                    "xaxis": {"visible": False},
                    "yaxis": {"visible": False}
                }
            }
            
        data = res['top_features']
        if not data:
             return {
                "layout": {
                    "title": "Liste features vide (Top Features empty)",
                    "xaxis": {"visible": False},
                    "yaxis": {"visible": False}
                }
            }

        df_imp = pd.DataFrame(data)
        fig = px.bar(df_imp, x="importance", y="feature", orientation='h', title=f"Importance Globale ({res['model_type']})")
        return fig
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {}

@app.callback(
    Output("graph-waterfall", "figure"),
    Input("btn-explain-local", "n_clicks"),
    State("store-model-id", "data"),
    State("in-ex-x1", "value"),
    State("in-ex-x4", "value"),
    State("in-ex-seg", "value"),
    prevent_initial_call=True
)
def explain_local_fn(n, model_id, x1, x4, seg):
    if not model_id: return dash.no_update
    
    data_dict = {"x1": x1, "x2": 10, "x3": 0.5, "x4": x4, "x5": 1, "x6": 5, "segment": seg}
    
    try: 
        res, err = fetch_api("/ml2/explain-instance", {"model_id": model_id, "data": data_dict})
        
        # DEBUG
        print(f"DEBUG APP Local: Err={err}, Res Keys={res.keys() if res else 'None'}")
        
        if err: return {
            "layout": {
                "title": f"Erreur API: {err}",
                "xaxis": {"visible": False},
                "yaxis": {"visible": False}
            }
        }
    
        if not res or "top_contributors" not in res:
             return {
                "layout": {
                    "title": "Pas de contributions reçues",
                    "xaxis": {"visible": False},
                    "yaxis": {"visible": False}
                }
            }
        
        contribs = res["top_contributors"]
        base_val = res.get("base_value", 0) # Base value for waterfall start
        prediction = res.get("prediction", 0)
        proba = res.get("probability", 0)

        # Plotly Waterfall
        # On limite aux 10 plus gros contributeurs pour lisibilité
        top_k = contribs[:10][::-1] # Reverse pour avoir le plus gros en haut ou en bas selon préference
        
        features = [x['feature'] for x in top_k]
        contributions = [x['contribution'] for x in top_k]
        
        # Ajout 'Base value'
        # Waterfall Plotly logic is slightly different: 
        # measure=['relative', 'relative', ..., 'total']
        
        fig = go.Figure(go.Waterfall(
            name = "Explication", 
            orientation = "h",
            measure = ["relative"] * len(contributions),
            x = contributions,
            y = features,
            connector = {"mode":"between", "line":{"width":4, "color":"rgb(0, 0, 0)", "dash":"solid"}}
        ))

        fig.update_layout(title=f"Explication Locale (Pred: {prediction}, Proba: {proba:.2f})", showlegend = False, template="plotly_white")
        return fig
    except Exception as e:
        print(f"DEBUG APP Local Exception: {e}")
        import traceback
        traceback.print_exc()
        return {
            "layout": {
                "title": f"Exception Frontend: {e}",
                "xaxis": {"visible": False},
                "yaxis": {"visible": False}
            }
        }   
    
if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=8050)
