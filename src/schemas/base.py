from pydantic import BaseModel
from typing import Any, Optional, List, Dict

# Méta-données
class Meta(BaseModel):
    dataset_id: Optional[str] = None
    schema_version: str = "1.0"
    status: str = "success"

# L'Enveloppe Standard 
class StandardResponse(BaseModel):
    meta: Meta
    result: Any = None
    report: Optional[Dict] = None
    artifacts: Optional[Dict] = None