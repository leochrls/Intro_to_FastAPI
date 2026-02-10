import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from src.services.store import store

class CleanerService:
    def fit(self, dataset_id: str, impute_strategy="mean", outlier_strategy="clip", cat_strategy="one_hot"):
        # 1. Chargement
        df = store.load_dataset(dataset_id)
        
        # 2. Rapport Avant (Qualité)
        initial_report = self._get_quality_report(df)

        # 3. Apprentissage des règles (Logique Custom)
        # On sépare numériques et catégorielles
        # Note: on force le typage car x2 contient des "oops" (str)
        df_num = df.select_dtypes(include=[np.number]).columns.tolist()
        df_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Pour x2 qui est "object" à cause des fautes de frappe, on tente de le convertir
        # Les colonnes qui devraient être numériques mais sont object
        potential_num = ["x1", "x2", "x3"] # On sait que x1, x2, x3 sont nums d'après le sujet
        
        rules = {
            "impute_strategy": impute_strategy,
            "outlier_strategy": outlier_strategy,
            "cat_strategy": cat_strategy,
            "numeric_cols": [],
            "categorical_cols": [],
            "imputers": {}, # stockera les moyennes/medianes
            "outlier_bounds": {}, # stockera les bornes IQR
            "encoders": {}, # stockera les mappings cat
            "categories": {} # stockera les catégories uniques pour one-hot aligné
        }

        
        # --- A. Gestion des Types & Imputation ---
        for col in df.columns:
            # On traite comme numérique si c'est dans la liste "force" ou si c'est déjà numérique
            if col in potential_num or pd.api.types.is_numeric_dtype(df[col]):
                # On convertit en num, les "oops" deviennent NaN
                series = pd.to_numeric(df[col], errors='coerce')
                rules["numeric_cols"].append(col)
                
                # Apprentissage Imputer
                if impute_strategy == "mean":
                    val = series.mean()
                elif impute_strategy == "median":
                    val = series.median()
                else:
                    val = 0
                rules["imputers"][col] = val

                # Apprentissage Outliers (IQR)
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                rules["outlier_bounds"][col] = {
                    "lower": Q1 - 1.5 * IQR,
                    "upper": Q3 + 1.5 * IQR
                }
            else:
                rules["categorical_cols"].append(col)
                # Pour le cat, on garde le mode pour les NaNs
                rules["imputers"][col] = df[col].mode()[0] if not df[col].mode().empty else "missing"
                # Sauvegarder les catégories uniques pour l'alignement du one-hot encoding
                rules["categories"][col] = sorted(df[col].dropna().unique().tolist())

        # 4. Sauvegarde du "Cleaner" (les règles apprises)
        cleaner_id = store.save_model(rules, metadata={"type": "cleaner"})
        
        return {
            "cleaner_id": cleaner_id,
            "rules_summary": {k: v for k, v in rules.items() if k not in ["imputers", "outlier_bounds"]},
            "initial_report": initial_report
        }

    def transform(self, dataset_id: str, cleaner_id: str):
        # 1. Chargement
        df = store.load_dataset(dataset_id)
        rules = store.load_model(cleaner_id)["model"]
        
        counters = {"imputed": 0, "outliers_processed": 0, "rows_dropped": 0, "duplicates_removed": 0}
        
        # 2. Détection et suppression des doublons
        n_duplicates = df.duplicated().sum()
        if n_duplicates > 0:
            df = df.drop_duplicates()
            counters["duplicates_removed"] = int(n_duplicates)
        
        # 3. Application des règles de nettoyage
        
        # A. Conversion & Imputation Numérique
        for col in rules["numeric_cols"]:
            # Conversion (les "oops" deviennent NaN)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Comptage NaN avant imputation
            n_nan = df[col].isna().sum()
            counters["imputed"] += int(n_nan)
            
            # Imputation
            df[col] = df[col].fillna(rules["imputers"][col])
            
            # Outliers
            lower = rules["outlier_bounds"][col]["lower"]
            upper = rules["outlier_bounds"][col]["upper"]
            
            mask_outlier = (df[col] < lower) | (df[col] > upper)
            n_outliers = mask_outlier.sum()
            
            if n_outliers > 0:
                if rules["outlier_strategy"] == "clip":
                    df.loc[df[col] < lower, col] = lower
                    df.loc[df[col] > upper, col] = upper
                    counters["outliers_processed"] += int(n_outliers)
                elif rules["outlier_strategy"] == "remove":
                    # On ne supprime pas tout de suite pour ne pas casser la boucle
                    # On marque les index à supprimer ? 
                    # Simplification: on met NaN et on dropera à la fin
                    df.loc[mask_outlier, col] = np.nan 
                    counters["rows_dropped"] += int(n_outliers)

        if rules["outlier_strategy"] == "remove":
            df.dropna(inplace=True)

        # B. Catégorielles avec imputation d'abord
        for col in rules["categorical_cols"]:
            # Imputation des NaN avec le mode appris
            n_nan = df[col].isna().sum()
            counters["imputed"] += int(n_nan)
            df[col] = df[col].fillna(rules["imputers"][col])
        
        # C. One-Hot Encoding aligné
        if rules["cat_strategy"] == "one_hot":
            # Sauvegarder les colonnes numériques avant get_dummies
            numeric_cols_in_df = [col for col in df.columns if col not in rules["categorical_cols"]]
            
            # Appliquer get_dummies
            df = pd.get_dummies(df, columns=rules["categorical_cols"], dummy_na=False, dtype=int)
            
            # Construire la liste des colonnes attendues dans l'ordre
            expected_cols = numeric_cols_in_df.copy()
            
            # Ajouter les colonnes one-hot attendues (basées sur les catégories apprises lors du fit)
            for cat_col in rules["categorical_cols"]:
                for category in rules["categories"].get(cat_col, []):
                    expected_cols.append(f"{cat_col}_{category}")
            
            # Ajouter les colonnes manquantes avec des 0 (int)
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = 0
            
            # Garder uniquement les colonnes attendues dans le bon ordre
            df = df[expected_cols]

        # 4. Sauvegarde Résultat
        processed_id = store.save_dataset(df)
        
        return {
            "processed_dataset_id": processed_id,
            "counters": counters,
            "preview": df.head(20).to_dict(orient="records")
        }

    def _get_quality_report(self, df):
        """Génère le rapport demandé: missing, types, etc."""
        return {
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "missing_values": df.isna().sum().to_dict(),
            "missing_rate": (df.isna().sum() / len(df)).to_dict(),
            "duplicates": int(df.duplicated().sum()),
            "dtypes": {k: str(v) for k, v in df.dtypes.items()}
        }
    
    def get_report(self, dataset_id: str):
        """
        Génère un rapport qualité sans transformation.
        Retourne: missing rate, doublons, outliers potentiels, types détectés
        """
        df = store.load_dataset(dataset_id)
        
        # Rapport de base
        report = self._get_quality_report(df)
        
        # Détection des outliers potentiels (IQR) pour les colonnes numériques
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_info = {}
        
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) > 0:
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                n_outliers = ((series < lower) | (series > upper)).sum()
                outliers_info[col] = {
                    "count": int(n_outliers),
                    "percentage": float(n_outliers / len(series) * 100),
                    "lower_bound": float(lower),
                    "upper_bound": float(upper)
                }
        
        report["outliers"] = outliers_info
        
        return report

cleaner_service = CleanerService()