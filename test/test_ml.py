# -*- coding: utf-8 -*-
import requests
import json
import sys
import os

# --- CORRECTION DU PATH ---
# Ajoute le dossier courant au chemin de recherche Python
sys.path.append(os.getcwd())
# --------------------------

BASE_URL = "http://127.0.0.1:8000"

print("=" * 60)
print("TEST TP4 - ML BASELINE (TRAIN & PREDICT)")
print("=" * 60)

# ==============================================================================
# 1. Generation du dataset ML (Classification Binaire)
# ==============================================================================
print("\n=== 1. GENERATION DU DATASET ML ===")
# Phase ML génère une target 0/1 et un déséquilibre
# [cite_start]Source: [cite: 127-132]
payload_gen = {'phase': 'ml', 'seed': 123, 'n': 1000}

try:
    r = requests.post(f'{BASE_URL}/dataset/generate', json=payload_gen)
    if r.status_code != 200:
        print(f"ERREUR GEN: {r.text}")
        sys.exit(1)
        
    dataset_id = r.json()['result']['dataset_id']
    print(f"Dataset ID : {dataset_id}")
    print(f"Colonnes : {r.json()['result']['columns']}")

except Exception as e:
    print(f"CRASH : {e}")
    sys.exit(1)

# ==============================================================================
# 2. Entrainement du Modèle (Train)
# ==============================================================================
print("\n=== 2. ENTRAINEMENT (Random Forest) ===")
# On teste avec un Random Forest
# [cite_start]Source: [cite: 134-136]
payload_train = {
    'dataset_id': dataset_id,
    'model_type': 'rf',  # ou 'logreg'
    'test_size': 0.2,
    'seed': 42
}

r = requests.post(f'{BASE_URL}/ml/train', json=payload_train)
response = r.json()

if r.status_code == 200:
    res = response['result']
    model_id = res['model_id']
    print(f"Model ID : {model_id}")
    print("Métriques (Test set) :")
    # On affiche joliment les métriques
    metrics = res['metrics']
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  AUC       : {metrics['auc']:.4f}")
    
    if metrics['accuracy'] > 0.6:
        print("  [OK] Le modèle apprend quelque chose (>0.6)")
    else:
        print("  [Warning] Performance faible, vérifier la génération")
else:
    print(f"ERREUR TRAIN : {r.text}")
    sys.exit(1)

# ==============================================================================
# 3. Prédiction (Predict)
# ==============================================================================
print("\n=== 3. PREDICTION SUR NOUVELLES DONNEES ===")
# On crée deux profils fictifs (sans la target)
# [cite_start]Source: [cite: 139-141]
fake_data = [
    # Profil 1 : Probablement classe 0 (valeurs faibles)
    {"x1": -2.0, "x2": 10, "x3": 0.1, "x4": 30, "x5": 0.5, "x6": 1, "segment": "C"},
    # Profil 2 : Probablement classe 1 (valeurs fortes + Segment A)
    {"x1": 2.5, "x2": 90, "x3": 0.9, "x4": 70, "x5": 5.0, "x6": 9, "segment": "A"}
]

payload_pred = {
    'model_id': model_id,
    'data': fake_data
}

r = requests.post(f'{BASE_URL}/ml/predict', json=payload_pred)
response = r.json()

if r.status_code == 200:
    preds = response['result']
    print("Résultats de la prédiction :")
    for i, p in enumerate(preds):
        print(f"  Profil {i+1} : Classe {p['prediction']} (Proba: {p.get('probability', 'N/A'):.2f})")
else:
    print(f"ERREUR PREDICT : {r.text}")

# ==============================================================================
# 4. Info Modèle
# ==============================================================================
print("\n=== 4. INFO MODELE ===")
# [cite_start]Source: [cite: 142-143]
r = requests.get(f'{BASE_URL}/ml/model-info/{model_id}')
if r.status_code == 200:
    info = r.json()['result']
    print(f"Type : {info['model_type']}")
    print(f"Date création : {info['created_at']}")
    print(f"Features utilisées : {info['features_in']}")
    print("  [OK] Métadonnées récupérées")

print("\n" + "=" * 60)
print("FIN DU TEST TP4")
print("=" * 60)