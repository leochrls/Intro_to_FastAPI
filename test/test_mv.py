# -*- coding: utf-8 -*-
import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8000"

print("=" * 60)
print("TEST TP3 - ANALYSE MULTIVARIEE (PCA & KMEANS)")
print("=" * 60)

# ==============================================================================
# 1. Generation du dataset MV
# ==============================================================================
print("\n=== 1. GENERATION DU DATASET MV ===")
# On génère des données avec phase='mv' (3 clusters, colinéarité x1/x5)
payload_gen = {'phase': 'mv', 'seed': 42, 'n': 1000}
try:
    r = requests.post(f'{BASE_URL}/dataset/generate', json=payload_gen)
    response = r.json()
    
    if r.status_code != 200:
        print(f"ERREUR HTTP {r.status_code}: {response}")
        sys.exit(1)

    dataset_id = response['result']['dataset_id']
    print(f"Dataset ID généré : {dataset_id}")
    print(f"Colonnes : {response['result']['columns']}")
    print(f"Total rows : {response['result']['total_rows']}")

except Exception as e:
    print(f"CRASH CONNEXION : {e}")
    sys.exit(1)

# ==============================================================================
# 2. Test endpoint /mv/pca/fit_transform
# ==============================================================================
print("\n=== 2. TEST PCA (Principal Component Analysis) ===")
# On demande 2 composantes
payload_pca = {
    'dataset_id': dataset_id,
    'n_components': 2,
    'scale': True
}

r = requests.post(f'{BASE_URL}/mv/pca/fit_transform', json=payload_pca)
response = r.json()

if r.status_code == 200:
    res = response['result']
    print(f"Variance expliquée par composante : {res['explained_variance_ratio']}")
    total_var = sum(res['explained_variance_ratio'])
    print(f"Total variance expliquée (2D) : {total_var:.2%}")
    
    print("\nAnalyse des Loadings (Contributions) :")
    # On regarde les loadings pour vérifier la colinéarité x1/x5 sur PC1
    loadings = res['loadings']
    # On cherche x1 et x5
    x1_load = next((l for l in loadings if l['feature'] == 'x1'), None)
    x5_load = next((l for l in loadings if l['feature'] == 'x5'), None)
    
    if x1_load and x5_load:
        print(f"  > Loading x1 sur PC1 : {x1_load['PC1']:.3f}")
        print(f"  > Loading x5 sur PC1 : {x5_load['PC1']:.3f}")
        if abs(x1_load['PC1'] - x5_load['PC1']) < 0.2:
            print("  [OK] x1 et x5 ont des poids proches (colinéarité détectée)")
        else:
            print("  [?] x1 et x5 semblent divergents")
else:
    print(f"ERREUR PCA : {response}")

# ==============================================================================
# 3. Test endpoint /mv/cluster/kmeans
# ==============================================================================
print("\n=== 3. TEST K-MEANS CLUSTERING ===")
# On sait que le générateur crée 3 clusters, donc on teste k=3
payload_km = {
    'dataset_id': dataset_id,
    'k': 3,
    'scale': True
}

r = requests.post(f'{BASE_URL}/mv/cluster/kmeans', json=payload_km)
response = r.json()

if r.status_code == 200:
    res = response['result']
    print(f"Nombre de clusters demandés : {res['n_clusters']}")
    print(f"Silhouette Score (Qualité) : {res['silhouette_score']:.3f}")
    print(f"Taille des clusters trouvés : {res['cluster_sizes']}")
    
    # Vérification simple de la qualité
    if res['silhouette_score'] > 0.4:
         print("  [OK] Bonne séparation des clusters detected (> 0.4)")
    else:
         print("  [Warning] Séparation moyenne")
else:
    print(f"ERREUR KMEANS : {response}")

# ==============================================================================
# 4. Test endpoint /mv/report
# ==============================================================================
print("\n=== 4. TEST RAPPORT INTERPRETABLE ===")
r = requests.get(f'{BASE_URL}/mv/report/{dataset_id}')
response = r.json()

if r.status_code == 200:
    interp = response['result']['interpretation']
    print("Variables pilotant PC1 (Top Loadings) :")
    print(f"  {interp['PC1_driven_by']}")
    print("Variables pilotant PC2 :")
    print(f"  {interp['PC2_driven_by']}")
else:
    print(f"ERREUR REPORT : {response}")

print("\n" + "=" * 60)
print("FIN DU TEST TP3")
print("=" * 60)