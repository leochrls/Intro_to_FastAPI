import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from src.services.store import store
import plotly.express as px
import plotly.graph_objects as go

class MultivariateService:
    
    def _prepare_data(self, dataset_id: str, scale: bool):
        """Helper pour charger, imputer et scaler les données."""
        df = store.load_dataset(dataset_id)
        
        # On ne garde que les numériques
        df_num = df.select_dtypes(include=[np.number])
        if df_num.empty:
            raise ValueError("Aucune donnée numérique disponible.")

        # 1. Imputation (Obligatoire pour Sklearn)
        imputer = SimpleImputer(strategy="mean")
        X = imputer.fit_transform(df_num)
        
        # 2. Scaling (Optionnel mais recommandé pour PCA/KMeans)
        if scale:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
            
        return X, df_num.columns.tolist()

    def generate_pca_plots(self, dataset_id: str, n_components: int = 5, scale: bool = True):
        X, features = self._prepare_data(dataset_id, scale)
        pca = PCA(n_components=min(n_components, len(features)))
        X_proj = pca.fit_transform(X)
        
        artifacts = {}
        
        # 1. Scree Plot
        exp_var_cum = np.cumsum(pca.explained_variance_ratio_)
        fig_scree = go.Figure()
        fig_scree.add_trace(go.Bar(
            x=[f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
            y=pca.explained_variance_ratio_,
            name="Variance Individuelle"
        ))
        fig_scree.add_trace(go.Scatter(
            x=[f"PC{i+1}" for i in range(len(exp_var_cum))],
            y=exp_var_cum,
            name="Variance Cumulée",
            mode="lines+markers"
        ))
        fig_scree.update_layout(title="Eboulis des Valeurs Propres (Scree Plot)", template="plotly_white")
        artifacts["scree_plot"] = fig_scree.to_json()
        
        # 2. Biplot (PC1 vs PC2)
        if hasattr(pca, 'components_') and pca.n_components_ >= 2:
            fig_biplot = px.scatter(
                x=X_proj[:, 0], y=X_proj[:, 1], 
                labels={'x': f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', 'y': f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'},
                title="Projection PCA (Biplot)",
                template="plotly_white",
                opacity=0.7
            )
            
            # Loadings (Flèches) - Top 5
            loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
            for i, feature in enumerate(features):
                # On filtre pour ne pas surcharger (seulement si contribution significative)
                if np.sqrt(loadings[i, 0]**2 + loadings[i, 1]**2) > 0.3:  # Seuil arbitraire
                    fig_biplot.add_annotation(
                        x=loadings[i, 0] * 3,  # Scaling factor for visibility
                        y=loadings[i, 1] * 3,
                        ax=0, ay=0,
                        text=feature,
                        showarrow=True,
                        arrowhead=2,
                        arrowsize=1,
                        arrowwidth=2,
                        arrowcolor="#e74c3c"
                    )
            artifacts["biplot"] = fig_biplot.to_json()

        return artifacts

    def generate_kmeans_plots(self, dataset_id: str, k_range: range = range(2, 10), scale: bool = True):
        X, features = self._prepare_data(dataset_id, scale)
        
        artifacts = {}
        
        # 1. Elbow Method
        inertias = []
        silhouettes = []
        K = list(k_range)
        
        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
            if k > 1:
                sil_score = silhouette_score(X, kmeans.labels_)
                silhouettes.append(sil_score)
            else:
                silhouettes.append(0)
        
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=K, y=inertias, mode='lines+markers', name='Inertia'))
        fig_elbow.update_layout(title="Méthode du Coude (Elbow Method)", xaxis_title="k", yaxis_title="Inertia", template="plotly_white")
        artifacts["elbow_plot"] = fig_elbow.to_json()
        
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Bar(x=K[1:], y=silhouettes[1:], name='Silhouette'))
        fig_sil.update_layout(title="Scores de Silhouette", xaxis_title="k", yaxis_title="Silhouette Score", template="plotly_white")
        artifacts["silhouette_plot"] = fig_sil.to_json()
        
        return artifacts

    def get_report(self, dataset_id: str):
        """
        Mini rapport interprétable (PCA rapide + structure).
        Source: [cite: 113-116]
        """
        # On lance une PCA par défaut pour analyser
        pca_res = self.fit_transform_pca(dataset_id, n_components=2, scale=True)
        
        # Trouver les top variables sur PC1 et PC2
        loadings = pd.DataFrame(pca_res["loadings"]).set_index("feature")
        
        # Top variables (en valeur absolue)
        top_pc1 = loadings["PC1"].abs().sort_values(ascending=False).head(3).index.tolist()
        top_pc2 = loadings["PC2"].abs().sort_values(ascending=False).head(3).index.tolist()
        
        return {
            "interpretation": {
                "PC1_driven_by": top_pc1,
                "PC2_driven_by": top_pc2,
                "explained_variance_2d": sum(pca_res["explained_variance_ratio"])
            }
        }

mv_service = MultivariateService()