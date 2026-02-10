# -*- coding: utf-8 -*-
import requests
import json
import sys
import time

# Configuration
BASE_URL = "http://127.0.0.1:8000"
SEPARATOR = "=" * 80

def print_header(title):
    print(f"\n{SEPARATOR}")
    print(f" {title}")
    print(SEPARATOR)

def check_response(response, step_name):
    if response.status_code != 200:
        print(f" ÉCHEC : {step_name}")
        print(f"Status Code: {response.status_code}")
        try:
            print(f"Detail: {response.json()}")
        except:
            print(f"Text: {response.text}")
        sys.exit(1)
    else:
        print(f" SUCCÈS : {step_name}")
        return response.json()

# ==============================================================================
#  PARTIE 1 : NETTOYAGE (TP1)
# ==============================================================================
print_header("PHASE 1 : DATA CLEANING (TP1)")

# 1.1 Génération
print("🔹 1. Génération Dataset (Clean)...")
r = requests.post(f"{BASE_URL}/dataset/generate", json={"phase": "clean", "seed": 42, "n": 500})
data_clean = check_response(r, "Génération Clean")['result']
id_clean = data_clean['dataset_id']
print(f"   Dataset ID: {id_clean}")

# 1.2 Fit Cleaner
print("🔹 2. Apprentissage du Nettoyeur (Fit)...")
payload_fit = {
    "dataset_id": id_clean,
    "impute_strategy": "mean",
    "outlier_strategy": "clip"
}
r = requests.post(f"{BASE_URL}/clean/fit", json=payload_fit)
res_fit = check_response(r, "Fit Cleaner")['result']
id_cleaner = res_fit['cleaner_id']
print(f"   Cleaner ID: {id_cleaner}")

# 1.3 Transform
print("🔹 3. Application du Nettoyage (Transform)...")
r = requests.post(f"{BASE_URL}/clean/transform", json={"dataset_id": id_clean, "cleaner_id": id_cleaner})
res_trans = check_response(r, "Transformation")['result']
print(f"   Compteurs : {res_trans['counters']}")


# ==============================================================================
#  PARTIE 2 : EDA (TP2)
# ==============================================================================
print_header("PHASE 2 : EXPLORATORY DATA ANALYSIS (TP2)")

# 2.1 Génération
print("🔹 1. Génération Dataset (EDA)...")
r = requests.post(f"{BASE_URL}/dataset/generate", json={"phase": "eda", "seed": 10, "n": 500})
data_eda = check_response(r, "Génération EDA")['result']
id_eda = data_eda['dataset_id']

# 2.2 Summary
print("🔹 2. Statistiques Descriptives...")
r = requests.post(f"{BASE_URL}/eda/summary", json={"dataset_id": id_eda})
check_response(r, "Summary")

# 2.3 Plots
print("🔹 3. Génération des Graphiques...")
r = requests.post(f"{BASE_URL}/eda/plots", json={"dataset_id": id_eda})
res_plots = check_response(r, "Plots")
print(f"   Graphiques générés : {list(res_plots.get('artifacts', {}).keys())}")


# ==============================================================================
#  PARTIE 3 : ANALYSE MULTIVARIÉE (TP3)
# ==============================================================================
print_header("PHASE 3 : MULTIVARIATE ANALYSIS (TP3)")

# 3.1 Génération
print("🔹 1. Génération Dataset (MV)...")
r = requests.post(f"{BASE_URL}/dataset/generate", json={"phase": "mv", "seed": 99, "n": 500})
data_mv = check_response(r, "Génération MV")['result']
id_mv = data_mv['dataset_id']

# 3.2 PCA
print("🔹 2. PCA (Analyse en Composantes Principales)...")
r = requests.post(f"{BASE_URL}/mv/pca/fit_transform", json={"dataset_id": id_mv, "n_components": 2})
res_pca = check_response(r, "PCA")['result']
var_ratio = sum(res_pca['explained_variance_ratio'])
print(f"   Variance expliquée (2D) : {var_ratio:.2%}")

# 3.3 KMeans
print("🔹 3. Clustering K-Means...")
r = requests.post(f"{BASE_URL}/mv/cluster/kmeans", json={"dataset_id": id_mv, "k": 3})
res_km = check_response(r, "K-Means")['result']
print(f"   Silhouette Score : {res_km['silhouette_score']:.3f}")


# ==============================================================================
#  PARTIE 4 : MACHINE LEARNING BASELINE (TP4)
# ==============================================================================
print_header("PHASE 4 : ML BASELINE (TP4)")

# 4.1 Génération
print("🔹 1. Génération Dataset (ML)...")
r = requests.post(f"{BASE_URL}/dataset/generate", json={"phase": "ml", "seed": 123, "n": 800})
data_ml = check_response(r, "Génération ML")['result']
id_ml = data_ml['dataset_id']

# 4.2 Train (Random Forest)
print("🔹 2. Entraînement Random Forest...")
payload_train = {
    "dataset_id": id_ml,
    "model_type": "rf",
    "test_size": 0.2
}
r = requests.post(f"{BASE_URL}/ml/train", json=payload_train)
res_train = check_response(r, "Training")['result']
id_model = res_train['model_id']
metrics = res_train['metrics']
print(f"   Model ID: {id_model}")
print(f"   Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

# 4.3 Predict
print("🔹 3. Prédiction...")
fake_data = [{"x1": 0.5, "x2": 50, "x3": 0.5, "x4": 52, "x5": 1, "x6": 5, "segment": "A"}]
r = requests.post(f"{BASE_URL}/ml/predict", json={"model_id": id_model, "data": fake_data})
res_pred = check_response(r, "Prediction")['result']
print(f"   Prédiction : {res_pred[0]}")


# ==============================================================================
#  PARTIE 5 : ML AVANCÉ & EXPLICABILITÉ (TP5)
# ==============================================================================
print_header("PHASE 5 : TUNING & EXPLAINABILITY (TP5)")

# 5.1 Tuning
print("🔹 1. Optimisation Hyperparamètres (GridSearch)...")
print("   (Cela peut prendre quelques secondes...)")
payload_tune = {
    "dataset_id": id_ml, # On réutilise le dataset ML
    "model_type": "logreg",
    "search_method": "grid",
    "cv": 3,
    "metric": "accuracy"
}
r = requests.post(f"{BASE_URL}/ml2/tune", json=payload_tune)
res_tune = check_response(r, "Tuning")['result']
id_best_model = res_tune['best_model_id']
print(f"   Meilleur Score CV : {res_tune['best_cv_score']:.4f}")
print(f"   Meilleurs Params : {res_tune['best_params']}")

# 5.2 Explicabilité Locale
print("🔹 2. Explication d'une prédiction (Pourquoi ?)...")
# On explique pourquoi le modèle prédit ça pour notre fake_data
r = requests.post(f"{BASE_URL}/ml2/explain-instance", json={"model_id": id_best_model, "data": fake_data[0]})
res_explain = check_response(r, "Explain Instance")['result']
print(f"   Prédiction finale : {res_explain['prediction']}")
print("   Facteurs influents :")
for f in res_explain['top_contributors'][:3]: # Top 3
    print(f"     - {f['feature']} : {f['contribution']:.4f}")

print("\n" + "=" * 80)
print("PIPELINE COMPLET VALIDÉ AVEC SUCCÈS !")
print("=" * 80)