from fastapi import APIRouter, HTTPException
from src.schemas.base import StandardResponse, Meta
from src.schemas.eda_schema import EdaSummaryParams, EdaGroupByParams, EdaCorrelationParams, EdaPlotsParams
from src.services.eda_service import eda_service

router = APIRouter(prefix="/eda", tags=["EDA"])

@router.post("/summary", response_model=StandardResponse)
def get_summary(params: EdaSummaryParams):
    """
    Retourne des statistiques descriptives pour toutes les variables.
    Source: [cite: 77-78]
    """
    try:
        result = eda_service.get_summary(params.dataset_id)
        return StandardResponse(
            meta=Meta(dataset_id=params.dataset_id, status="success"),
            result=result
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/groupby", response_model=StandardResponse)
def get_groupby(params: EdaGroupByParams):
    """
    Réalise des agrégations par groupe.
    Source: [cite: 79-81]
    """
    try:
        result = eda_service.get_groupby(
            params.dataset_id,
            params.by,
            params.metrics
        )
        return StandardResponse(
            meta=Meta(dataset_id=params.dataset_id, status="success"),
            result=result
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/correlation", response_model=StandardResponse)
def get_correlation(params: EdaCorrelationParams):
    """
    Calcule la matrice de corrélation et les top paires corrélées.
    Source: [cite: 82-83]
    """
    try:
        result = eda_service.get_correlation(
            params.dataset_id,
            params.method
        )
        return StandardResponse(
            meta=Meta(dataset_id=params.dataset_id, status="success"),
            result=result
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/plots", response_model=StandardResponse)
def get_plots(params: EdaPlotsParams):
    """
    Génère des graphiques Plotly (histogramme, boxplot, barplot).
    Source: [cite: 84-88]
    """
    try:
        artifacts = eda_service.generate_plots(params.dataset_id)
        return StandardResponse(
            meta=Meta(dataset_id=params.dataset_id, status="success"),
            result={"message": f"{len(artifacts)} graphiques générés"},
            artifacts=artifacts
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
