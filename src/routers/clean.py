from fastapi import APIRouter, HTTPException
from src.schemas.base import StandardResponse, Meta
from src.schemas.clean_schema import CleanFitParams, CleanTransformParams
from src.services.cleaner import cleaner_service

router = APIRouter(prefix="/clean", tags=["Clean"])

@router.post("/fit", response_model=StandardResponse)
def fit_cleaner(params: CleanFitParams):
    """
    Apprend un pipeline de nettoyage (moyennes, bornes outliers...)
    Source: [cite: 40-45]
    """
    try:
        result = cleaner_service.fit(
            params.dataset_id, 
            params.impute_strategy, 
            params.outlier_strategy, 
            params.categorical_strategy
        )
        return StandardResponse(
            meta=Meta(status="success"),
            result=result,
            report=result.get("initial_report")
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/transform", response_model=StandardResponse)
def transform_data(params: CleanTransformParams):
    """
    Applique le pipeline appris sur le dataset.
    Source: [cite: 46-48]
    """
    try:
        result = cleaner_service.transform(params.dataset_id, params.cleaner_id)
        return StandardResponse(
            meta=Meta(status="success"),
            result=result,
            report={"counters": result["counters"]}
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/report/{dataset_id}", response_model=StandardResponse)
def get_quality_report(dataset_id: str):
    """
    Génère un rapport qualité sans transformation.
    Source: [cite: 54]
    Retourne: missing rate, doublons, outliers, types détectés
    """
    try:
        result = cleaner_service.get_report(dataset_id)
        return StandardResponse(
            meta=Meta(dataset_id=dataset_id, status="success"),
            result=result
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))