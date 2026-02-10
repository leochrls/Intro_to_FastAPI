from fastapi import APIRouter, HTTPException
from src.schemas.base import StandardResponse, Meta
from src.schemas.ml2_schema import TuneParams, ExplainInstanceParams
from src.services.modeler import modeler_service

router = APIRouter(prefix="/ml2", tags=["ML Avancé (Tuning & Explain)"])

@router.post("/tune", response_model=StandardResponse)
def tune_model(params: TuneParams):
    """
    Recherche les meilleurs hyperparamètres (GridSearch).
    """
    try:
        result = modeler_service.tune_model(
            params.dataset_id, 
            params.model_type, 
            params.search_method, 
            params.cv,
            params.metric
        )
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/feature-importance/{model_id}", response_model=StandardResponse)
def get_feature_importance(model_id: str):
    """
    Retourne l'importance globale des variables.

    """
    try:
        result = modeler_service.explain_global(model_id)
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/explain-instance", response_model=StandardResponse)
def explain_instance(params: ExplainInstanceParams):
    """
    Explique une prédiction spécifique (Contribution locale).
    """
    try:
        result = modeler_service.explain_local(params.model_id, params.data)
        return StandardResponse(meta=Meta(status="success"), result=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))