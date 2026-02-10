from pydantic import BaseModel
from typing import List, Literal, Optional

class EdaSummaryParams(BaseModel):
    dataset_id: str

class EdaGroupByParams(BaseModel):
    dataset_id: str
    by: str  # Colonne de groupement (ex: "segment")
    metrics: List[Literal["mean", "median", "std", "min", "max", "count"]] = ["mean", "median"]

class EdaCorrelationParams(BaseModel):
    dataset_id: str
    method: Literal["pearson", "spearman"] = "pearson"

class EdaPlotsParams(BaseModel):
    dataset_id: str
