from pydantic import BaseModel, Field
from typing import Literal, Optional

class CleanFitParams(BaseModel):
    dataset_id: str
    impute_strategy: Literal["mean", "median", "most_frequent"] = "mean"
    outlier_strategy: Literal["clip", "remove", "none"] = "clip"
    categorical_strategy: Literal["one_hot", "ordinal"] = "one_hot"

class CleanTransformParams(BaseModel):
    dataset_id: str
    cleaner_id: str