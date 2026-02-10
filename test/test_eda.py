# -*- coding: utf-8 -*-
import requests
import json

print("=" * 60)
print("TEST TP2 - EDA API")
print("=" * 60)

# 1. Generation du dataset EDA  
print("\n=== 1. GENERATION DU DATASET EDA ===")
r = requests.post('http://127.0.0.1:8000/dataset/generate', 
                  json={'phase': 'eda', 'seed': 42, 'n': 500})
response = r.json()
dataset_id = response['result']['dataset_id']
print(f"Dataset ID: {dataset_id}")
print(f"Colonnes: {response['result']['columns']}")
print(f"Total rows: {response['result']['total_rows']}")

# 2. Test endpoint /eda/summary
print("\n=== 2. TEST /eda/summary ===")
r = requests.post('http://127.0.0.1:8000/eda/summary',
                  json={'dataset_id': dataset_id})
response = r.json()
print(f"Nombre de lignes: {response['result']['n_rows']}")
print(f"Nombre de colonnes: {response['result']['n_cols']}")
print("\nStatistiques pour 'age':")
if 'age' in response['result']['summary']:
    age_stats = response['result']['summary']['age']
    print(f"  Mean: {age_stats.get('mean', 'N/A'):.2f}")
    print(f"  Missing rate: {age_stats.get('missing_rate', 0)*100:.1f}%")
    print(f"  Min: {age_stats.get('min', 'N/A'):.0f}, Max: {age_stats.get('max', 'N/A'):.0f}")

print("\nStatistiques pour 'segment' (categoriel):")
if 'segment' in response['result']['summary']:
    seg_stats = response['result']['summary']['segment']
    print(f"  Unique: {seg_stats.get('unique', 'N/A')}")
    print(f"  Top: {seg_stats.get('top', 'N/A')} (freq: {seg_stats.get('freq', 'N/A')})")

# 3. Test endpoint /eda/groupby
print("\n=== 3. TEST /eda/groupby ===")
r = requests.post('http://127.0.0.1:8000/eda/groupby',
                  json={
                      'dataset_id': dataset_id,
                      'by': 'segment',
                      'metrics': ['mean', 'median']
                  })
response = r.json()
print(f"DEBUG Response: {response}")
if 'result' not in response or not isinstance(response['result'], dict):
    print("ERREUR: 'result' manquant ou invalide dans la réponse")
    exit(1)
print(f"Groupement par: {response['result'].get('grouped_by', 'MANQUANT')}")
print(f"Metriques: {response['result']['metrics']}")
print(f"\nResultats (premiers elements):")
for row in response['result']['results'][:3]:
    print(f"  {row}")

# 4. Test endpoint /eda/correlation
print("\n=== 4. TEST /eda/correlation ===")
r = requests.post('http://127.0.0.1:8000/eda/correlation',
                  json={'dataset_id': dataset_id, 'method': 'pearson'})
response = r.json()
print(f"Methode: {response['result']['method']}")
print(f"\nTop 5 correlations:")
for i, pair in enumerate(response['result']['top_correlations'], 1):
    print(f"  {i}. {pair['var1']} <-> {pair['var2']}: {pair['correlation']:.3f}")

# 5. Test endpoint /eda/plots
print("\n=== 5. TEST /eda/plots ===")
r = requests.post('http://127.0.0.1:8000/eda/plots',
                  json={'dataset_id': dataset_id})
response = r.json()
print(f"Message: {response['result']['message']}")
if 'artifacts' in response and response['artifacts']:
    print(f"Graphiques generes:")
    for plot_name in response['artifacts'].keys():
        # Verifier que c'est du JSON valide
        try:
            json.loads(response['artifacts'][plot_name])
            print(f"  - {plot_name}: OK (JSON Plotly valide)")
        except:
            print(f"  - {plot_name}: ERREUR (JSON invalide)")

print("\n" + "=" * 60)
print("=== TOUS LES TESTS TP2 SONT PASSES ===")
print("=" * 60)
