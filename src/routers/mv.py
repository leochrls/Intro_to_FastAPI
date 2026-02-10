from fastapi import APIRouter, HTTPException
from src.schemas.base import StandardResponse, Meta
from src.schemas.mv_schema import PcaFitParams, KMeansParams
from src.services.multivariate import mv_service 

router = APIRouter(prefix="/mv", tags=["Multivariate"])

@router.post("/pca/fit_transform", response_model=StandardResponse)
def fit_transform_pca(params: PcaFitParams):
    """
    Projection PCA et analyse des composantes.
    """
    try:
        result = mv_service.fit_transform_pca(params.dataset_id, params.n_components, params.scale)
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/cluster/kmeans", response_model=StandardResponse)
def fit_kmeans(params: KMeansParams):
    """
    Clustering K-Means avec calcul de silhouette.
    """
    try:
        result = mv_service.fit_kmeans(params.dataset_id, params.k, params.scale)
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/pca/plots", response_model=StandardResponse)
def get_pca_plots(params: PcaFitParams):
    """
    Génère les graphiques PCA (Scree, Biplot).
    """
    try:
        artifacts = mv_service.generate_pca_plots(params.dataset_id, params.n_components, params.scale)
        return StandardResponse(
            meta=Meta(status="success"), 
            result={"message": "PCA Plots generated"}, 
            artifacts=artifacts
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/cluster/plots", response_model=StandardResponse)
def get_cluster_plots(params: KMeansParams):
    """
    Génère les graphiques Clustering (Elbow, Silhouette).
    """
    try:
        artifacts = mv_service.generate_kmeans_plots(params.dataset_id, range(2, params.k + 2), params.scale) # k=range max
        return StandardResponse(
            meta=Meta(status="success"), 
            result={"message": "Clustering Plots generated"}, 
            artifacts=artifacts
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/report/{dataset_id}", response_model=StandardResponse)
def get_mv_report(dataset_id: str):
    """
    Rapport interprétable des structures latentes.
    """
    try:
        result = mv_service.get_report(dataset_id)
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))