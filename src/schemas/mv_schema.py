from pydantic import BaseModel, Field, conint
from typing import Optional, List

class PcaFitParams(BaseModel):
    dataset_id: str
    n_components: int = Field(2, ge=2, le=5)
    scale: bool = True

class KMeansParams(BaseModel):
    dataset_id: str
    k: int = Field(3, ge=2, le=6)
    scale: bool = True