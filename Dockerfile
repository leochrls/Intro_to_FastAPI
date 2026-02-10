# Image de base Python légère
FROM python:3.11-slim

# Répertoire de travail dans le conteneur
WORKDIR /app

# Installation des dépendances système (nécessaire parfois pour numpy/pandas)
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

# Copie des requirements et installation
COPY requirements.txt .
RUN pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org -r requirements.txt

# Copie de tout le code source
COPY . .

# Création du dossier data pour éviter les erreurs de permissions
RUN mkdir -p data

# Commande de lancement de l'API
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]