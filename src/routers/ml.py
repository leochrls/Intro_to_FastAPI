from fastapi import APIRouter, HTTPException
from src.schemas.base import StandardResponse, Meta
from src.schemas.ml_schema import TrainParams, PredictParams
from src.services.modeler import modeler_service

router = APIRouter(prefix="/ml", tags=["Machine Learning"])

@router.post("/train", response_model=StandardResponse)
def train_model(params: TrainParams):
    """
    Entraîne un modèle supervisé (LogReg ou RF).
    [cite_start]Source: [cite: 134-136]
    """
    try:
        result = modeler_service.train_model(
            params.dataset_id, 
            params.model_type, 
            params.test_size, 
            params.seed
        )
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/metrics/{model_id}", response_model=StandardResponse)
def get_metrics(model_id: str):
    """
    Retourne les métriques de performance.
    [cite_start]Source: [cite: 137-138]
    """
    try:
        info = modeler_service.get_model_info(model_id)
        return StandardResponse(meta=Meta(status="success"), result=info["metrics"])
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/predict", response_model=StandardResponse)
def predict(params: PredictParams):
    """
    Prédit sur de nouvelles données brutes.
    [cite_start]Source: [cite: 139-141]
    """
    try:
        predictions = modeler_service.predict(params.model_id, params.data)
        return StandardResponse(meta=Meta(status="success"), result=predictions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/model-info/{model_id}", response_model=StandardResponse)
def get_model_info(model_id: str):
    """
    Retourne les hyperparamètres et infos du modèle.
    [cite_start]Source: [cite: 142-143]
    """
    try:
        info = modeler_service.get_model_info(model_id)
        return StandardResponse(meta=Meta(status="success"), result=info)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/model-plots/{model_id}", response_model=StandardResponse)
def get_model_plots(model_id: str):
    """
    Génère les graphiques de performance (Confusion Matrix, ROC).
    """
    try:
        artifacts = modeler_service.generate_model_plots(model_id)
        return StandardResponse(
            meta=Meta(status="success"), 
            result={"message": "ML Plots generated"}, 
            artifacts=artifacts
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))