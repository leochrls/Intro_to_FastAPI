import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from src.services.store import store
import datetime
from sklearn.metrics import confusion_matrix, roc_curve
import plotly.express as px
import plotly.graph_objects as go

class ModelerService:
    
    def train_model(self, dataset_id: str, model_type: str, test_size: float = 0.2, seed: int = 42):
        """
        Entraîne un modèle baseline et retourne ses métriques.
        """
        # 1. Chargement
        df = store.load_dataset(dataset_id)
        
        if "target" not in df.columns:
            raise ValueError("Le dataset ne contient pas de colonne 'target'.")

        X = df.drop(columns=["target"])
        y = df["target"]
        
        # 2. Split Train/Test reproductible
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        
        # 3. Création du Pipeline (Preprocessing + Model)
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore')) # Important pour la prod !
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
            
        # Choix du modèle
        if model_type == "logreg":
            clf = LogisticRegression(random_state=seed)
        elif model_type == "rf":
            clf = RandomForestClassifier(random_state=seed)
        else:
            raise ValueError("Type de modèle inconnu")
            
        # Pipeline Complet
        model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                         ('classifier', clf)])
        
        # 4. Entraînement
        model_pipeline.fit(X_train, y_train)
        
        # 5. Calcul des métriques (sur le Test set)
        y_pred = model_pipeline.predict(X_test)
        y_proba = model_pipeline.predict_proba(X_test)[:, 1] if hasattr(model_pipeline, "predict_proba") else None
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "auc": roc_auc_score(y_test, y_proba) if y_proba is not None else None
            } 
        
        # 6. Sauvegarde
        # On sauvegarde tout le pipeline, ainsi que les métadonnées
        metadata = {
            "dataset_id": dataset_id,
            "model_type": model_type,
            "metrics": metrics,
            "features_in": list(X.columns),
            "created_at": str(datetime.datetime.now()),
            "params": {"test_size": test_size, "seed": seed}
            }
        
        model_id = store.save_model(model_pipeline, metadata=metadata)
        
        return {
            "model_id": model_id,
            "metrics": metrics,
            "features_used": list(X.columns)
        }

    def _align_features(self, df_new: pd.DataFrame, loaded: dict) -> pd.DataFrame:
        """Helper pour aligner les colonnes du DataFrame avec celles du modèle."""
        
        features_in = loaded["meta"].get("features_in", [])
        
        for col in features_in:
            if col not in df_new.columns:
                # 1. Tentative de reconstruction si c'est une colonne OHE (ex: segment_A)
                if "_" in col:
                    try:
                        base, val = col.rsplit("_", 1) 
                        if base in df_new.columns:
                            df_new[col] = (df_new[base] == val).astype(int)
                            continue
                    except:
                        pass
                
                # 2. Sinon, on remplit par 0
                df_new[col] = 0
                
        # On force l'ordre et la sélection des colonnes
        return df_new[features_in]

    def predict(self, model_id: str, data: list):
        """
        Prédiction sur de nouvelles données.
        [cite_start]Source: [cite: 139-141]
        """
        # Chargement
        loaded = store.load_model(model_id)
        pipeline = loaded["model"]
        
        # Conversion en DataFrame
        df_new = pd.DataFrame(data)
        
        # Alignement
        df_new = self._align_features(df_new, loaded)

        # Prédiction
        preds = pipeline.predict(df_new)
        probas = pipeline.predict_proba(df_new)[:, 1] if hasattr(pipeline, "predict_proba") else [None]*len(preds)
        
        return [
            {"prediction": int(p), "probability": float(pb) if pb is not None else 0.0} 
            for p, pb in zip(preds, probas)
        ]

    def get_model_info(self, model_id: str):
        """Récupère les métadonnées d'un modèle."""
        loaded = store.load_model(model_id)
        return loaded["meta"]
    
    def tune_model(self, dataset_id: str, model_type: str, search_method: str, cv: int, metric: str):
        """
        Optimise les hyperparamètres via Cross-Validation.
        """
        # 1. Préparation (identique au train classique)
        df = store.load_dataset(dataset_id)
        X = df.drop(columns=["target"])
        y = df["target"]
        
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])

        # 2. Définition de l'espace de recherche (Grid)
        if model_type == "rf":
            clf = RandomForestClassifier(random_state=42)
            # Paramètres à tester pour le Random Forest
            param_grid = {
                'classifier__n_estimators': [50, 100],
                'classifier__max_depth': [None, 10, 20],
                'classifier__min_samples_leaf': [1, 5]
            }
        elif model_type == "logreg":
            clf = LogisticRegression(random_state=42, max_iter=1000)
            # Paramètres à tester pour la LogReg
            param_grid = {
                'classifier__C': [0.1, 1.0, 10.0],
                'classifier__penalty': ['l2']
            }
        else:
            raise ValueError("Modèle inconnu")

        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', clf)])

        # 3. Lancement de la recherche
        print(f"Start Tuning {model_type} with {search_method}...")
        if search_method == "grid":
            search = GridSearchCV(pipeline, param_grid, cv=cv, scoring=metric, n_jobs=-1)
        else:
            search = RandomizedSearchCV(pipeline, param_grid, cv=cv, scoring=metric, n_iter=5, n_jobs=-1)
            
        search.fit(X, y)
        
        # 4. Sauvegarde du meilleur modèle
        best_model = search.best_estimator_
        best_params = search.best_params_
        best_score = search.best_score_
        
        # On nettoie les clés des params (enlever le prefixe 'classifier__')
        clean_params = {k.replace('classifier__', ''): v for k, v in best_params.items()}
        
        metadata = {
            "dataset_id": dataset_id,
            "model_type": model_type,
            "best_params": clean_params,
            "cv_best_score": best_score,
            "is_tuned": True,
            "features_in": list(X.columns)
        }
        
        best_model_id = store.save_model(best_model, metadata=metadata)
        
        return {
            "best_model_id": best_model_id,
            "best_params": clean_params,
            "best_cv_score": best_score
        }

    def explain_global(self, model_id: str):
        """
        Retourne l'importance globale des features.
        """
        loaded = store.load_model(model_id)
        pipeline = loaded["model"]
        model_type = loaded["meta"]["model_type"]
        classifier = pipeline.named_steps['classifier']
        
        if model_type == "rf":
            importances = classifier.feature_importances_
        elif model_type == "logreg":
            importances = classifier.coef_[0]
        else:
            print(f"DEBUG: Unknown model type {model_type}")
            return {"model_type": model_type, "top_features": []}

        # Récupération des noms de features
        try:
            feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
        except Exception as e:
             # Fallback intelligent basé sur la taille réelle
             print(f"DEBUG: get_feature_names_out failed: {e}")
             feature_names = [f"feat_{i}" for i in range(len(importances))]
             
        # Check alignment length
        print(f"DEBUG: Features ({len(feature_names)}) vs Importances ({len(importances)})")
        
        if len(feature_names) != len(importances):
             print("DEBUG: Mismatch! Using numeric fallback.")
             feature_names = [f"f_{i}" for i in range(len(importances))]

        importance_dict = dict(zip(feature_names, importances))
            
        # Tri par importance absolue décroissante
        sorted_imp = sorted(importance_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        
        return {
            "model_type": model_type,
            "top_features": [{"feature": k, "importance": float(v)} for k, v in sorted_imp[:10]]
        }

    def explain_local(self, model_id: str, data_dict: dict):
        """
        Explique pourquoi le modèle prédit ça pour CETTE ligne.
        """
        loaded = store.load_model(model_id)
        pipeline = loaded["model"]
        model_type = loaded["meta"]["model_type"]
        
        # 1. Transformer la ligne brute en vecteurs numériques
        df_row = pd.DataFrame([data_dict])
        
        # Alignement pour ajouter les colonnes manquantes (fillNA, OHE manual...)
        df_row = self._align_features(df_row, loaded)
        
        # On accède au preprocessor pour transformer juste cette ligne
        preprocessor = pipeline.named_steps['preprocessor']
        X_trans = preprocessor.transform(df_row) # Array numpy ou sparse
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()
            
        feature_names = preprocessor.get_feature_names_out()
        print(f"DEBUG Local: Row Shape {X_trans.shape}, Features {len(feature_names)}")
        
        explanations = []
        classifier = pipeline.named_steps['classifier']
        
        if model_type == "logreg":
            # Contribution = Coeff * Valeur
            coeffs = classifier.coef_[0]
            # X_trans est une matrice sparse ou array (1, n_features)
            values = X_trans[0]
            
            for name, coef, val in zip(feature_names, coeffs, values):
                contribution = coef * val
                explanations.append({
                    "feature": name,
                    "value": float(val),
                    "coefficient": float(coef),
                    "contribution": float(contribution)
                })
        
        elif model_type == "rf":
            # Simplification pour RF : on renvoie juste la valeur de la feature 
            # et son importance globale (l'explication locale RF exacte type SHAP est complexe à coder from scratch)
            importances = classifier.feature_importances_
            values = X_trans[0]
            for name, imp, val in zip(feature_names, importances, values):
                # Approximation : contribution = valeur * importance globale
                explanations.append({
                    "feature": name,
                    "value": float(val),
                    "global_importance": float(imp),
                    "contribution": float(val * imp) 
                })

        # Trier par contribution absolue (les facteurs les plus influents)
        explanations.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        
        prediction = int(pipeline.predict(df_row)[0])
        proba = float(pipeline.predict_proba(df_row)[0][1])

        return {
            "prediction": prediction,
            "probability": proba,
            "top_contributors": explanations[:5] # Top 5 [cite: 177]
        }

    def generate_model_plots(self, model_id: str):
        """
        Génère les graphiques de performance (Confusion Matrix, ROC).
        """
        # 1. Chargement Modèle & Data
        loaded = store.load_model(model_id)
        pipeline = loaded["model"]
        meta = loaded["meta"]
        dataset_id = meta["dataset_id"]
        params = meta.get("params", {"test_size": 0.2, "seed": 42})
        
        df = store.load_dataset(dataset_id)
        X = df.drop(columns=["target"])
        y = df["target"]
        
        # 2. Re-Split pour avoir le Test Set
        # Note: Idéalement on devrait sauvegarder les indices du test set, 
        # mais avec le seed fixe c'est reproductible.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=params.get("test_size", 0.2), 
            random_state=params.get("seed", 42), 
            stratify=y
        )
        
        # 3. Prédictions
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
        
        artifacts = {}
        
        # 4. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm, 
            text_auto=True, 
            color_continuous_scale="Blues",
            labels=dict(x="Prédiction", y="Réalité", color="Compte"),
            x=["Classe 0", "Classe 1"],
            y=["Classe 0", "Classe 1"],
            title="Matrice de Confusion",
            template="plotly_white"
        )
        artifacts["confusion_matrix"] = fig_cm.to_json()
        
        # 5. ROC Curve
        if y_proba is not None:
             fpr, tpr, thresholds = roc_curve(y_test, y_proba)
             fig_roc = go.Figure()
             fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"AUC = {meta['metrics']['auc']:.3f}" if meta['metrics']['auc'] else "ROC"))
             fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Hasard', line=dict(dash='dash', color='grey')))
             fig_roc.update_layout(
                 title="Courbe ROC",
                 xaxis_title="Taux Faux Positifs (FPR)",
                 yaxis_title="Taux Vrais Positifs (TPR)",
                 template="plotly_white"
             )
             artifacts["roc_curve"] = fig_roc.to_json()
             
        # 6. Radar Chart (Métriques)
        categories = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
        values = [
            meta['metrics'].get('accuracy', 0),
            meta['metrics'].get('precision', 0),
            meta['metrics'].get('recall', 0),
            meta['metrics'].get('f1', 0),
            meta['metrics'].get('auc', 0) if meta['metrics'].get('auc') else 0
        ]
        
        # Fermer le polygone
        values.append(values[0])
        categories.append(categories[0])
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=f"{meta['model_type']}"
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1])
            ),
            showlegend=False,
            title="Radar Chart Performance",
            template="plotly_white"
        )
        artifacts["radar_chart"] = fig_radar.to_json()
        
        return artifacts

modeler_service = ModelerService()