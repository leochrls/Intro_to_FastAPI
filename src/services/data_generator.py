import numpy as np
import pandas as pd
import random

class DataGenerator:
    """
    Génère les datasets pour les 5 phases du projet.
    """
    
    def generate(self, phase: str, seed: int, n: int = 1000) -> pd.DataFrame:
        # Reproductibilité [cite: 11]
        np.random.seed(seed)
        random.seed(seed)
        
        if phase == "clean":
            return self._gen_clean(n)
        elif phase == "eda":
            return self._gen_eda(n)
        elif phase == "mv":
            return self._gen_mv(n)
        elif phase in ["ml", "ml2"]:
            return self._gen_ml(n)
        else:
            raise ValueError(f"Phase {phase} inconnue")

    def _gen_clean(self, n: int) -> pd.DataFrame:
        """
        TP1 : Génère des données sales (NaN, Outliers, Types cassés)
        MAJ: Utilise la base de données ML pour assurer la cohérence du pipeline.
        """
        # 1. Base : On part du dataset ML (propre et complet)
        df = self._gen_ml(n)
        
        # 2. Adaptation Types
        # x2 doit être object pour supporter les strings "oops"
        df["x2"] = df["x2"].astype(object)

        # 3. Injection de défauts (Missing Values 10-20%) [cite: 32]
        # x3 dans ML est beta(2,2), on peut l'utiliser.
        for col in ["x1", "x3", "segment"]:
            mask = np.random.rand(n) < 0.15
            df.loc[mask, col] = np.nan

        # 4. Injection d'Outliers (1-3%) [cite: 34]
        outlier_indices = np.random.choice(n, size=int(n * 0.02), replace=False)
        df.loc[outlier_indices, "x1"] = df.loc[outlier_indices, "x1"] * 10

        # 5. Types cassés (ex: "oops" dans x2) [cite: 35]
        broken_indices = np.random.choice(n, size=int(n * 0.02), replace=False)
        df.loc[broken_indices, "x2"] = "oops"
        
        # On force x2 en str pour le moment (sera converti par Cleaner)
        df["x2"] = df["x2"].astype(str)

        # 6. Doublons (1-5%) [cite: 33]
        n_dupes = int(n * 0.03)
        duplicates = df.sample(n_dupes, replace=True)
        df = pd.concat([df, duplicates], ignore_index=True)

        return df

    def _gen_eda(self, n: int) -> pd.DataFrame:
        """
        TP2 : Génère des données pour l'analyse exploratoire
        Source: [cite: 67-75]
        """
        # 1. Variables numériques
        data = {
            "age": np.random.randint(18, 71, n).astype(float),
            "income": np.random.uniform(20000, 150000, n),
            "spend": np.random.uniform(100, 5000, n),
            "visits": np.random.randint(1, 51, n).astype(float),
            "segment": np.random.choice(["A", "B", "C"], n),
            "channel": np.random.choice(["web", "store", "app"], n)
        }
        df = pd.DataFrame(data)
        
        # 2. Optionnel : churn corrélé avec spend (plus de spend = moins de churn)
        churn_proba = 1 / (1 + np.exp((df["spend"] - 2500) / 500))  # Sigmoid
        df["churn"] = (np.random.random(n) < churn_proba).astype(int)
        
        # 3. Injection de Missing Values (5-10%) [cite: 75]
        for col in ["age", "income", "spend", "visits"]:
            mask = np.random.rand(n) < 0.07  # 7% de NA
            df.loc[mask, col] = np.nan
        
        # 4. Injection d'Outliers sur income (1-2%) [cite: 75]
        outlier_indices = np.random.choice(n, size=int(n * 0.015), replace=False)
        df.loc[outlier_indices, "income"] = df.loc[outlier_indices, "income"] * np.random.uniform(5, 10, len(outlier_indices))
        
        return df

    def _gen_mv(self, n: int) -> pd.DataFrame:
        """
        TP3 : Génère 8 variables avec clusters et colinéarité.
        """
        # On simule 3 clusters via des centres
        # Cluster 0, 1, 2
        labels = np.random.choice([0, 1, 2], n)
        
        data = {}
        # Variables x1, x2, x3 dépendent du cluster (séparables)
        data["x1"] = np.random.normal(0, 1, n) + (labels * 5)
        data["x2"] = np.random.normal(0, 1, n) - (labels * 3)
        data["x3"] = np.random.normal(10, 2, n) + (labels * labels)
        
        # Variables x4, x6, x7, x8 : bruit ou faible signal
        data["x4"] = np.random.uniform(0, 100, n)
        data["x6"] = np.random.normal(50, 10, n)
        data["x7"] = np.random.exponential(1, n)
        data["x8"] = np.random.beta(2, 5, n)

        # Colinéarité : x5 est très corrélé à x1
        # Source: [cite: 102]
        data["x5"] = data["x1"] * 0.8 + np.random.normal(0, 0.5, n)

        df = pd.DataFrame(data)

        # Injection de NA faibles (2-5%)
        # Source: [cite: 103]
        for col in df.columns:
            mask = np.random.rand(n) < 0.03
            df.loc[mask, col] = np.nan
            
        return df

    def _gen_ml(self, n: int) -> pd.DataFrame:
        """
        TP4/TP5 : Génération Classification Binaire (Target 0/1)
        """
        # 1. Variables numériques x1..x6
        data = {
            "x1": np.random.normal(0, 1, n),
            "x2": np.random.uniform(0, 100, n),
            "x3": np.random.beta(2, 2, n),
            "x4": np.random.normal(50, 10, n), # Moyenne 50
            "x5": np.random.exponential(2, n),
            "x6": np.random.randint(1, 10, n),
            "segment": np.random.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])
        }
        
        # 2. Génération de la Target (Target = f(x1, segment) + bruit)
        # CORRECTION ICI : On centre x4 (x4 - 50) pour ne pas exploser le score
        score = 1.5 * data["x1"] + 0.1 * (data["x4"] - 50) 
        
        # Bonus pour segment A, Malus pour C
        score += np.where(data["segment"] == "A", 1.5, 0)
        score += np.where(data["segment"] == "C", -1.5, 0)
        
        # Ajout d'un bruit aléatoire pour ne pas avoir une séparation parfaite
        score += np.random.normal(0, 1, n)
        
        # Probabilité sigmoide
        proba = 1 / (1 + np.exp(-score))
        
        # Target (Seuil à 0.5)
        data["target"] = (proba > 0.5).astype(int)
        
        return pd.DataFrame(data)

generator = DataGenerator()