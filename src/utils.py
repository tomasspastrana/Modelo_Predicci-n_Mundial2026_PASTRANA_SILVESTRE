"""Helpers compartidos: seed, logging, detección de device y normalización de países."""
from __future__ import annotations

import logging
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np

RANDOM_SEED = 42

# Rutas base del proyecto
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# Codificación torneo -> importancia
IMPORTANCIA = {
    "Friendly": 1,
    "Qualification": 2,
    "Continental": 3,
    "World Cup": 4,
}


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fija las semillas globales para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger configurado de forma idempotente."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def get_xgb_device() -> str:
    """Detecta si hay GPU NVIDIA disponible; cae a CPU si no."""
    if shutil.which("nvidia-smi"):
        try:
            ok = subprocess.call(
                ["nvidia-smi"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if ok == 0:
                return "cuda"
        except Exception:
            pass
    return "cpu"


# ---------------------------------------------------------------------------
# Normalización de nombres de países
# ---------------------------------------------------------------------------
# Mapea variantes hacia un nombre canónico único. Ampliar según aparezcan
# inconsistencias en el dataset crudo.
COUNTRY_CANONICAL: dict[str, str] = {
    "USA": "United States",
    "United States of America": "United States",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Iran (Islamic Republic of)": "Iran",
    "Cote d'Ivoire": "Ivory Coast",
    "Côte d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Cape Verde": "Cape Verde Islands",
    "Cabo Verde": "Cape Verde Islands",
    "China PR": "China",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "North Macedonia": "Macedonia",
    "FYR Macedonia": "Macedonia",
    "DR Congo": "Congo DR",
    "Congo DR": "Congo DR",
    "Brunei Darussalam": "Brunei",
    "Curacao": "Curaçao",
    "Kyrgyz Republic": "Kyrgyzstan",
    "St Kitts and Nevis": "Saint Kitts and Nevis",
    "St Lucia": "Saint Lucia",
    "St Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Trinidad and Tobago": "Trinidad and Tobago",
    "UAE": "United Arab Emirates",
    "Tahiti": "Tahiti",
    "Chinese Taipei": "Taiwan",
}


def normalize_country(name: str) -> str:
    """Devuelve el nombre canónico de un país, recortando espacios."""
    if not isinstance(name, str):
        return name
    cleaned = name.strip()
    return COUNTRY_CANONICAL.get(cleaned, cleaned)
