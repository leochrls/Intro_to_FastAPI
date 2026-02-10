from fastapi import FastAPI
from src.schemas.base import StandardResponse, Meta
from src.routers import dataset, clean, eda, mv, ml, ml2


app = FastAPI(
    title="FastAPI ",
    description="Clean, EDA, MV, ML, ML2",
    version="1.0"
)

app.include_router(dataset.router)
app.include_router(clean.router)
app.include_router(eda.router)
app.include_router(mv.router)
app.include_router(ml.router)
app.include_router(ml2.router)

@app.get("/", response_model=StandardResponse)
def read_root():
    return StandardResponse(
        meta=Meta(status="online"),
        result="Bienvenue. Utilisez /dataset/generate pour commencer."
    )