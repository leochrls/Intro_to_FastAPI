from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from src.services.data_generator import generator
from src.services.store import store
from src.schemas.base import StandardResponse, Meta

router = APIRouter(prefix="/dataset", tags=["Dataset"])

# Modèle d'entrée spécifique à la génération [cite: 38]
class GenerateParams(BaseModel):
    phase: str  # "clean", "eda", "mv", "ml", "ml2"
    seed: int = 42
    n: int = 1000

@router.post("/generate", response_model=StandardResponse)
def generate_dataset(params: GenerateParams):
    """
    Génère un dataset pour une phase donnée et le stocke.
    Source: 
    """
    try:
        # 1. Génération
        df = generator.generate(params.phase, params.seed, params.n)
        
        # 2. Sauvegarde (Persistence) -> renvoie un ID [cite: 11]
        dataset_id = store.save_dataset(df)
        
        # 3. Préparation de la réponse (Sample max 20 lignes) [cite: 39]
        sample = df.head(20).to_dict(orient="records")
        columns = list(df.columns)
        
        return StandardResponse(
            meta=Meta(dataset_id=dataset_id, status="success"),
            result={
                "dataset_id": dataset_id,
                "columns": columns,
                "total_rows": len(df),
                "sample": sample
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))