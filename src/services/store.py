import os
import pandas as pd
import joblib
import uuid

DATA_DIR = "data"

class DataStore:
    """
    Gère la persistance des datasets et des modèles sur le disque.
    """
    def __init__(self):
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)

    def save_dataset(self, df: pd.DataFrame) -> str:
        """Sauvegarde un dataframe et retourne son ID unique."""
        dataset_id = str(uuid.uuid4())
        path = os.path.join(DATA_DIR, f"{dataset_id}.parquet")
        df.to_parquet(path)
        return dataset_id

    def load_dataset(self, dataset_id: str) -> pd.DataFrame:
        """Charge un dataframe par son ID."""
        path = os.path.join(DATA_DIR, f"{dataset_id}.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset {dataset_id} introuvable.")
        return pd.read_parquet(path)

    def save_model(self, model, metadata: dict = None) -> str:
        """Sauvegarde un modèle (sklearn) et retourne son ID."""
        model_id = str(uuid.uuid4())
        # On sauvegarde un dictionnaire contenant le modèle et ses métadonnées
        payload = {"model": model, "meta": metadata or {}}
        path = os.path.join(DATA_DIR, f"{model_id}.joblib")
        joblib.dump(payload, path)
        return model_id

    def load_model(self, model_id: str):
        """Charge un modèle complet."""
        path = os.path.join(DATA_DIR, f"{model_id}.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Modèle {model_id} introuvable.")
        return joblib.load(path)

# Instance unique à importer partout
store = DataStore()