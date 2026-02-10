from pydantic import BaseModel, Field
from typing import Literal, Dict, Any, List, Optional

class TuneParams(BaseModel):
    dataset_id: str
    model_type: Literal["logreg", "rf"] = "rf"
    search_method: Literal["grid", "random"] = "grid"
    cv: int = Field(3, ge=2, le=5)
    metric: str = "accuracy"

class ExplainInstanceParams(BaseModel):
    model_id: str
    data: Dict[str, Any]