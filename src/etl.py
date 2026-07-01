"""Fase 1 (limpieza) — Convierte el CSV crudo en el dataset canónico.

Schema de SALIDA (data/processed/matches_clean.csv):
    fecha | equipo_local | equipo_visitante | elo_local | elo_visitante |
    goles_local | goles_visitante | es_neutral | importancia

Reglas:
- Nombres de países canonizados (utils.normalize_country).
- Filas con goles nulos descartadas.
- Histórico desde 1990 (Elo más estable, fútbol moderno).
- Ordenado por fecha ASC (crítico para ventanas móviles sin leakage).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import (
    DATA_PROCESSED,
    DATA_RAW,
    IMPORTANCIA,
    get_logger,
    normalize_country,
)

logger = get_logger("etl")

MIN_YEAR = 1990

# Aliases tolerantes: distintos nombres crudos -> nombre canónico interno.
COLUMN_ALIASES: dict[str, str] = {
    "date": "fecha",
    "fecha": "fecha",
    "home": "equipo_local",
    "home_team": "equipo_local",
    "local": "equipo_local",
    "away": "equipo_visitante",
    "away_team": "equipo_visitante",
    "visitante": "equipo_visitante",
    "home_score": "goles_local",
    "goles_local": "goles_local",
    "score_home": "goles_local",
    "away_score": "goles_visitante",
    "goles_visitante": "goles_visitante",
    "score_away": "goles_visitante",
    "elo_home": "elo_local",
    "elo_local": "elo_local",
    "elo_away": "elo_visitante",
    "elo_visitante": "elo_visitante",
    "tournament": "torneo",
    "torneo": "torneo",
    "neutral": "es_neutral",
    "es_neutral": "es_neutral",
}

REQUIRED = [
    "fecha",
    "equipo_local",
    "equipo_visitante",
    "elo_local",
    "elo_visitante",
    "goles_local",
    "goles_visitante",
]


def _map_importancia(torneo: str) -> int:
    """Mapea el nombre del torneo a 1-4. Heurística por substring."""
    if not isinstance(torneo, str):
        return 1
    t = torneo.lower()
    if "world cup" in t and "qualif" not in t:
        return IMPORTANCIA["World Cup"]
    if "qualif" in t:
        return IMPORTANCIA["Qualification"]
    if any(k in t for k in ("euro", "copa am", "nations", "africa", "asian", "gold cup")):
        return IMPORTANCIA["Continental"]
    return IMPORTANCIA["Friendly"]


def apply_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra columnas crudas a nombres canónicos (idempotente)."""
    return df.rename(
        columns={c: COLUMN_ALIASES.get(c.lower(), c.lower()) for c in df.columns}
    )


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Carga el CSV crudo y renombra columnas según los aliases."""
    path = path or (DATA_RAW / "eloratings_raw.csv")
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Corré el scraper o colocá un CSV crudo ahí."
        )
    df = apply_aliases(pd.read_csv(path))
    logger.info("Crudo cargado: %d filas, columnas=%s", len(df), list(df.columns))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpieza completa y devuelve el dataset canónico."""
    df = apply_aliases(df)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas tras el aliasing: {missing}. "
            f"Revisá COLUMN_ALIASES contra el crudo."
        )

    df = df.copy()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df = df.dropna(subset=["fecha"])

    # Países canónicos
    df["equipo_local"] = df["equipo_local"].map(normalize_country)
    df["equipo_visitante"] = df["equipo_visitante"].map(normalize_country)

    # Goles válidos
    for col in ("goles_local", "goles_visitante"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["goles_local", "goles_visitante"])
    df[["goles_local", "goles_visitante"]] = df[
        ["goles_local", "goles_visitante"]
    ].astype(int)

    # Elo numérico
    for col in ("elo_local", "elo_visitante"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["elo_local", "elo_visitante"])

    # Neutral -> 0/1
    if "es_neutral" in df.columns:
        df["es_neutral"] = (
            df["es_neutral"].astype(str).str.lower().isin({"1", "true", "yes", "t"})
        ).astype(int)
    else:
        df["es_neutral"] = 0

    # Importancia
    if "torneo" in df.columns:
        df["importancia"] = df["torneo"].map(_map_importancia)
    else:
        df["importancia"] = 1

    # Filtro temporal y orden
    df = df[df["fecha"].dt.year >= MIN_YEAR]
    df = df.sort_values("fecha").reset_index(drop=True)

    out_cols = [
        "fecha",
        "equipo_local",
        "equipo_visitante",
        "elo_local",
        "elo_visitante",
        "goles_local",
        "goles_visitante",
        "es_neutral",
        "importancia",
    ]
    result = df[out_cols]
    logger.info("Limpieza completa: %d filas desde %s", len(result), MIN_YEAR)
    return result


def run(raw_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    """Pipeline Fase 1 completo: carga + limpieza + guardado."""
    out_path = out_path or (DATA_PROCESSED / "matches_clean.csv")
    df = clean(load_raw(raw_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Guardado en %s", out_path)
    return df


if __name__ == "__main__":
    run()
