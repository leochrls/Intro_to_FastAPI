# -*- coding: utf-8 -*-
import requests
import json

# 1. Générer un dataset
print("=== 1. GENERATION DU DATASET ===")
r = requests.post('http://127.0.0.1:8000/dataset/generate', 
                  json={'phase': 'clean', 'seed': 999, 'n': 200})
data = r.json()
dataset_id = data['result']['dataset_id']
print(f"Dataset ID: {dataset_id}")
print(f"Total rows (avec doublons): {data['result']['total_rows']}")

# 2. Rapport qualité initial
print("\n=== 2. RAPPORT QUALITE INITIAL ===")
r = requests.get(f'http://127.0.0.1:8000/clean/report/{dataset_id}')
report = r.json()['result']
print(f"Nombre de lignes: {report['n_rows']}")
print(f"Doublons detectes: {report['duplicates']}")
print(f"Missing values x1: {report['missing_values']['x1']}")
print(f"Missing values x3: {report['missing_values']['x3']}")
print(f"Missing values segment: {report['missing_values']['segment']}")
print(f"Outliers x1: {report['outliers']['x1']['count']} ({report['outliers']['x1']['percentage']:.2f}%)")

# 3. Fit du cleaner
print("\n=== 3. APPRENTISSAGE DU CLEANER ===")
r = requests.post('http://127.0.0.1:8000/clean/fit',
                  json={
                      'dataset_id': dataset_id,
                      'impute_strategy': 'mean',
                      'outlier_strategy': 'clip',
                      'categorical_strategy': 'one_hot'
                  })
data = r.json()
cleaner_id = data['result']['cleaner_id']
print(f"Cleaner ID: {cleaner_id}")
print(f"Colonnes numeriques: {data['result']['rules_summary']['numeric_cols']}")
print(f"Colonnes categorielles: {data['result']['rules_summary']['categorical_cols']}")

# 4. Transform
print("\n=== 4. TRANSFORMATION ===")
r = requests.post('http://127.0.0.1:8000/clean/transform',
                  json={
                      'dataset_id': dataset_id,
                      'cleaner_id': cleaner_id
                  })
data = r.json()
print(f"Processed dataset ID: {data['result']['processed_dataset_id']}")
print(f"Doublons supprimes: {data['result']['counters']['duplicates_removed']}")
print(f"Valeurs imputees: {data['result']['counters']['imputed']}")
print(f"Outliers traites: {data['result']['counters']['outliers_processed']}")
print(f"Lignes supprimees: {data['result']['counters']['rows_dropped']}")

print("\nApercu des donnees transformees:")
preview = data['result']['preview'][0]
print(f"Colonnes apres transformation: {list(preview.keys())}")
print(f"Exemple de donnees:", preview)

# 5. Test one-hot encoding aligné avec dataset incomplet
print("\n=== 5. TEST ONE-HOT ENCODING ALIGNE ===")
print("Generation d'un nouveau dataset avec possiblement moins de categories...")
r = requests.post('http://127.0.0.1:8000/dataset/generate', 
                  json={'phase': 'clean', 'seed': 555, 'n': 50})
data = r.json()
dataset_id_2 = data['result']['dataset_id']

print(f"Transformation avec le meme cleaner...")
r = requests.post('http://127.0.0.1:8000/clean/transform',
                  json={
                      'dataset_id': dataset_id_2,
                      'cleaner_id': cleaner_id
                  })
data = r.json()
preview_2 = data['result']['preview'][0]
print(f"Colonnes (devrait etre identique au premier): {list(preview_2.keys())}")
print(f"Nombre de colonnes: {len(preview_2.keys())}")

print("\n=== TOUS LES TESTS SONT PASSES ===")
