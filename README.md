# TP2: Data Science Pipeline Application (Dash + FastAPI)

Bienvenue dans ce projet de pipeline Data Science complet, construit avec une architecture moderne séparant le frontend (Dash) du backend (FastAPI).

L'application guide l'utilisateur à travers 5 phases distinctes d'un projet de Data Science, de la génération de données synthétiques à l'explicabilité du modèle.

---

## 🚀 Fonctionnalités & Structure du Projet

L'application est divisée en 5 onglets principaux, chacun correspondant à une étape clé du pipeline.

### 1. Phase 1 : Génération & Nettoyage de Données
*   **Objectif** : Créer un jeu de données brutal (avec valeurs manquantes, outliers) et le nettoyer.
*   **Actions** : Génération automatique, choix de la stratégie d'imputation (Moyenne/Médiane), suppression des outliers.
*   **Architecture** : Backend `cleaner.py`.

![Phase 1](image/phase_1.png)

### 2. Phase 2 : Analyse Exploratoire (EDA)
*   **Objectif** : Comprendre la distribution des données.
*   **Visualisations** : Histogrammes interactifs pour chaque variable, analyse des corrélations.
*   **Architecture** : Backend `eda_service.py` renvoie les figures JSON Plotly.

![Phase 2](image/phase_2.png)

### 3. Phase 3 : Analyse Multivariée (Non-supervisé)
*   **Objectif** : Réduire la dimensionnalité et trouver des clusters.
*   **Méthodes** :
    *   **PCA (ACP)** : Biplot interactif (Variables + Individus), Eboulis des valeurs propres.
    *   **K-Means** : Méthode du coude (Elbow) pour trouver k optimal, Silhouette Score, Visualisation 2D.
*   **Architecture** : Backend `multivariate.py`.

![Phase 3](image/phase_3.png)

### 4. Phase 4 : Machine Learning (Supervisé)
*   **Objectif** : Entraîner un modèle prédictif et évaluer sa performance.
*   **Modèles** : Random Forest, Logistic Regression.
*   **Dashboard Performance** :
    *   Cartes de Métriques (Accuracy, F1, AUC).
    *   Matrice de Confusion.
    *   Courbe ROC.
    *   Radar Chart comparatif.
*   **Architecture** : Backend `modeler.py`.

![Phase 4](image/phase_4.png)

### 5. Phase 5 : Tuning & Explicabilité
*   **Objectif** : Optimiser le modèle et comprendre ses décisions (Boîte Blanche).
*   **Fonctionnalités** :
    *   **Hyperparameter Tuning** : GridSearch pour trouver les meilleurs paramètres.
    *   **Importance Globale** : Quelles variables pèsent le plus ? (Feature Importance).
    *   **Explication Locale (Waterfall)** : Pourquoi le modèle a prédit cette classe pour *ce* client spécifique ?
*   **Architecture** : Backend `modeler.py` (extensions).

![Phase 5](image/phase_5.png)

---

## � Installation via Docker (Recommandé)

Le projet contient une configuration **Docker Compose** prête à l'emploi. C'est la méthode la plus simple pour lancer l'application sans gérer les dépendances Python manuellement.

### 1. Lancer l'application
```bash
docker-compose up --build
```
*Cette commande va construire les images pour le Backend et le Frontend, et les lancer simultanément.*

### 2. Accéder à l'application
*   **Frontend (Dash)** : http://localhost:8050
*   **Backend (FastAPI)** : http://localhost:8000/docs

---

## �🛠️ Installation & Démarrage (Manuel)

### Pré-requis
*   Python 3.9+
*   Pip

### 1. Installation des dépendances
```bash
pip install -r requirements.txt
```

### 2. Lancer le Backend (FastAPI)
Le backend gère toute la logique métier et les calculs lourds.
```bash
uvicorn src.main:app --reload
```
*L'API sera accessible sur http://127.0.0.1:8000 (Documentation auto sur /docs)*

### 3. Lancer le Frontend (Dash)
Le frontend est l'interface utilisateur.
```bash
python app.py
```
*L'application sera accessible sur http://127.0.0.1:8050*

---

## 🧪 Tests & Vérification

Le projet a été conçu avec une approche **Test-Driven** partielle. Chaque brique API peut être testée indépendamment.

Tous les scripts de test se trouvent dans le dossier `test/`.

### Test Global (Intégration)
Pour vérifier que **tout** le pipeline fonctionne (du nettoyage à l'explication locale) en une seule commande :

```bash
python test/test_complet.py
```
*Ce script simule un parcours utilisateur complet : génération, nettoyage, eda, pca, training, et explication.*

### Tests Unitaires par Module
Vous pouvez tester chaque module individuellement si besoin :

*   **Nettoyage** : `python test/test_cleaning.py`
*   **EDA** : `python test/test_eda.py`
*   **Multivarié** : `python test/test_mv.py`
*   **Machine Learning** : `python test/test_ml.py`
*   **Tuning/Explain** : `python test/test_ml2.py`
*   **Pipeline Complet** : `python test/test_complet.py`
*   **Notebook** : Un notbeook de démosntration est également disponible.

---

## 📂 Architecture du Code

```
tp_02/
├── app.py              # Application Frontend (Dash) - Point d'entrée UI
├── src/
│   ├── main.py         # Point d'entrée Backend (FastAPI)
│   ├── routers/        # Routes API (Endpoints)
│   │   ├── dataset.py
│   │   ├── clean.py
│   │   ├── eda.py
│   │   ├── mv.py       # PCA/Kmeans routes
│   │   ├── ml.py       # Training/Predict routes
│   │   └── ml2.py      # Tuning/Explain routes
│   ├── services/       # Logique Métier (Business Logic)
│   │   ├── cleaner.py
│   │   ├── eda_service.py
│   │   ├── multivariate.py
│   │   ├── modeler.py  # ML + Tuning + Explainability
│   │   └── store.py    # Gestionnaire de persistance (In-Memory pour TP)
│   └── schemas/        # Modèles Pydantic (Validation des données)
├── test/               # Scripts de test (Integration & Unitaires)
├── image/              # Screenshots pour la documentation
└── requirements.txt    # Dépendances Python
```

---
