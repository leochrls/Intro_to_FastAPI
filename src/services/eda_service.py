import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.services.store import store

class EdaService:
    """
    Service pour les endpoints EDA (statistiques descriptives et graphiques)
    """
    
    def get_summary(self, dataset_id: str):
        """
        Génère des statistiques descriptives pour toutes les variables.
        Source: [cite: 77-78]
        """
        df = store.load_dataset(dataset_id)
        
        summary = {}
        
        # Pour les colonnes numériques
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            series = df[col].dropna()
            summary[col] = {
                "count": int(df[col].count()),
                "missing": int(df[col].isna().sum()),
                "missing_rate": float(df[col].isna().sum() / len(df)),
                "mean": float(series.mean()) if len(series) > 0 else None,
                "std": float(series.std()) if len(series) > 0 else None,
                "min": float(series.min()) if len(series) > 0 else None,
                "25%": float(series.quantile(0.25)) if len(series) > 0 else None,
                "50%": float(series.quantile(0.50)) if len(series) > 0 else None,
                "75%": float(series.quantile(0.75)) if len(series) > 0 else None,
                "max": float(series.max()) if len(series) > 0 else None,
            }
        
        # Pour les colonnes catégorielles
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        for col in cat_cols:
            summary[col] = {
                "count": int(df[col].count()),
                "missing": int(df[col].isna().sum()),
                "missing_rate": float(df[col].isna().sum() / len(df)),
                "unique": int(df[col].nunique()),
                "top": str(df[col].mode()[0]) if not df[col].mode().empty else None,
                "freq": int(df[col].value_counts().iloc[0]) if len(df[col]) > 0 else None
            }
        
        return {
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "summary": summary
        }
    
    def get_groupby(self, dataset_id: str, by: str, metrics: list):
        """
        Réalise des agrégations par groupe.
        Source: [cite: 79-81]
        """
        df = store.load_dataset(dataset_id)
        
        if by not in df.columns:
            raise ValueError(f"Colonne '{by}' introuvable dans le dataset")
        
        # Sélectionner uniquement les colonnes numériques pour l'agrégation
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # On initialise le DataFrame final à None
        final_df = None
        
        grouped = df.groupby(by)[numeric_cols]
        
        for metric in metrics:
            if metric == "mean":
                agg_df = grouped.mean()
            elif metric == "median":
                agg_df = grouped.median()
            elif metric == "std":
                agg_df = grouped.std()
            elif metric == "min":
                agg_df = grouped.min()
            elif metric == "max":
                agg_df = grouped.max()
            elif metric == "count":
                agg_df = grouped.count()
            else:
                continue
            
            # Ajouter la métrique au nom des colonnes (ex: age_mean)
            agg_df = agg_df.add_suffix(f"_{metric}")
            agg_df = agg_df.reset_index()
            
            # Fusionner avec le résultat global
            if final_df is None:
                final_df = agg_df
            else:
                final_df = final_df.merge(agg_df, on=by, how="outer")
        
        # Gestion du cas où aucune métrique valide n'a été trouvée
        if final_df is None:
            return {"grouped_by": by, "metrics": metrics, "results": []}

        return {
            "grouped_by": by,
            "metrics": metrics,
            "results": final_df.to_dict(orient="records")
        }
    
    
    def get_correlation(self, dataset_id: str, method: str = "pearson"):
        """
        Calcule la matrice de corrélation et identifie les top paires.
        Source: [cite: 82-83]
        """
        df = store.load_dataset(dataset_id)
        
        # Sélectionner uniquement les colonnes numériques
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            raise ValueError("Aucune colonne numérique dans le dataset")
        
        # Calculer la matrice de corrélation
        corr_matrix = numeric_df.corr(method=method)
        
        # Identifier les top paires corrélées
        # On prend la matrice triangulaire supérieure (sans la diagonale)
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1 = corr_matrix.columns[i]
                col2 = corr_matrix.columns[j]
                corr_value = corr_matrix.iloc[i, j]
                
                if not np.isnan(corr_value):
                    corr_pairs.append({
                        "var1": col1,
                        "var2": col2,
                        "correlation": float(corr_value),
                        "abs_correlation": float(abs(corr_value))
                    })
        
        # Trier par valeur absolue décroissante et garder le top 5
        corr_pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
        top_pairs = corr_pairs[:5]
        
        return {
            "method": method,
            "correlation_matrix": corr_matrix.to_dict(),
            "top_correlations": top_pairs
        }
    
    def generate_plots(self, dataset_id: str):
        """
        Génère des graphiques Plotly améliorés pour l'EDA.
        """
        df = store.load_dataset(dataset_id)
        artifacts = {}
        
        # 1. Distributions Univariées (Numériques)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # Histogramme avec Boxplot marginal et ligne de moyenne
            fig = px.histogram(
                df, x=col, 
                marginal="box", 
                title=f"Distribution : {col}",
                template="plotly_white",
                color_discrete_sequence=["#2c3e50"]
            )
            # Ajout ligne verticale Moyenne
            mean_val = df[col].mean()
            fig.add_vline(x=mean_val, line_dash="dash", line_color="red", annotation_text=f"Moy: {mean_val:.2f}")
            artifacts[f"dist_{col}"] = fig.to_json()
            
        # 2. Variables Catégorielles
        cat_cols = df.select_dtypes(exclude=[np.number]).columns
        for col in cat_cols:
            if df[col].nunique() < 50:
                counts = df[col].value_counts().reset_index()
                counts.columns = [col, "count"]
                fig = px.bar(
                    counts, x=col, y="count", 
                    title=f"Fréquence : {col}",
                    text="count",
                    template="plotly_white",
                    color_discrete_sequence=["#18bc9c"]
                )
                artifacts[f"bar_{col}"] = fig.to_json()

        # 3. Matrice de Corrélation
        if len(numeric_cols) > 1:
            corr = df[numeric_cols].corr()
            fig_corr = px.imshow(
                corr, 
                text_auto=".2f", 
                aspect="auto", 
                color_continuous_scale="RdBu_r", 
                zmin=-1, zmax=1,
                title="Matrice de Corrélation",
                template="plotly_white"
            )
            artifacts["corr_matrix"] = fig_corr.to_json()

        # 4. Pairplot / Scatter Matrix (Top 4 features + Target)
        # On limite aux 4 premières features numériques pour la lisibilité
        top_feats = numeric_cols[:4].tolist()
        if "target" in df.columns:
            color_col = "target"
        else:
            color_col = None
            
        if len(top_feats) > 1:
            fig_pair = px.scatter_matrix(
                df, 
                dimensions=top_feats, 
                color=color_col,
                title="Scatter Matrix (Top Features)",
                template="plotly_white",
                height=800
            )
            fig_pair.update_traces(diagonal_visible=False)
            artifacts["pairplot"] = fig_pair.to_json()

        return artifacts

# Instance unique
eda_service = EdaService()
