from pydantic import BaseModel
from typing import Literal, List, Dict, Any, Optional

class TrainParams(BaseModel):
    dataset_id: str
    model_type: Literal["logreg", "rf"] = "logreg"
    test_size: float = 0.2
    seed: int = 42

class PredictParams(BaseModel):
    model_id: str
    data: List[Dict[str, Any]]

class ModelInfo(BaseModel):
    model_id: str
    model_type: str
    dataset_id: str
    metrics: Dict[str, float]
    features: List[str]