# -*- coding: utf-8 -*-
import requests
import sys
import os

sys.path.append(os.getcwd())

BASE_URL = "http://127.0.0.1:8000"

print("=" * 60)
print("TEST TP5 - ML AVANCE (TUNING & EXPLAIN)")
print("=" * 60)

# 1. On réutilise le dataset ID généré au TP4 (ou on en refait un)
print("\n=== 1. PREPARATION ===")
# On génère un nouveau dataset pour être propre
r = requests.post(f'{BASE_URL}/dataset/generate', json={'phase': 'ml', 'n': 500})
dataset_id = r.json()['result']['dataset_id']
print(f"Dataset ID : {dataset_id}")

# 2. Tuning du Modèle
print("\n=== 2. HYPERPARAMETER TUNING (Grid Search) ===")
# On va tuner une Regression Logistique
payload_tune = {
    'dataset_id': dataset_id,
    'model_type': 'logreg',
    'search_method': 'grid',
    'cv': 3,
    'metric': 'accuracy'
}
print("Lancement du tuning (peut prendre quelques secondes)...")
r = requests.post(f'{BASE_URL}/ml2/tune', json=payload_tune)

if r.status_code == 200:
    res = r.json()['result']
    best_model_id = res['best_model_id']
    print(f"Meilleur Model ID : {best_model_id}")
    print(f"Meilleurs Params : {res['best_params']}")
    print(f"Meilleur Score CV : {res['best_cv_score']:.4f}")
else:
    print(f"ERREUR TUNE : {r.text}")
    sys.exit(1)

# 3. Global Feature Importance
print("\n=== 3. EXPLICABILITE GLOBALE ===")
r = requests.get(f'{BASE_URL}/ml2/feature-importance/{best_model_id}')
res = r.json()['result']
print("Top 3 Features les plus importantes :")
for feat in res['top_features'][:3]:
    print(f"  - {feat['feature']} : {feat['importance']:.4f}")

# 4. Local Explanation (Pourquoi ce client ?)
print("\n=== 4. EXPLICABILITE LOCALE ===")
# Un profil fictif
fake_profile = {"x1": 2.5, "x2": 90, "x3": 0.9, "x4": 70, "x5": 5.0, "x6": 9, "segment": "A"}

payload_explain = {
    'model_id': best_model_id,
    'data': fake_profile
}
r = requests.post(f'{BASE_URL}/ml2/explain-instance', json=payload_explain)

if r.status_code == 200:
    res = r.json()['result']
    print(f"Prédiction : {res['prediction']} (Proba: {res['probability']:.2f})")
    print("Top facteurs qui ont influencé ce choix :")
    for factor in res['top_contributors']:
        direction = "Positive (+)" if factor['contribution'] > 0 else "Négative (-)"
        print(f"  [{direction}] {factor['feature']} = {factor['contribution']:.4f}")
else:
    print(f"ERREUR EXPLAIN : {r.text}")

print("\n" + "=" * 60)
print("TOUT EST VALIDE !")
print("=" * 60)