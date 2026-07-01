"""Fase 2 — Ingeniería de características.

REGLA DE ORO: toda feature se calcula usando SOLO partidos anteriores a la
fecha del partido actual. Se logra con formato largo (una fila por equipo por
partido), orden temporal y rolling/expanding con shift(1).

Salida: data/processed/features.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import DATA_PROCESSED, get_logger

logger = get_logger("features")

WINDOW = 10


def _to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte match-level en team-level (2 filas por partido)."""
    df = df.reset_index().rename(columns={"index": "match_id"})

    home = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "fecha": df["fecha"],
            "equipo": df["equipo_local"],
            "oponente": df["equipo_visitante"],
            "elo": df["elo_local"],
            "gf": df["goles_local"],
            "gc": df["goles_visitante"],
            "is_home": 1,
        }
    )
    away = pd.DataFrame(
        {
            "match_id": df["match_id"],
            "fecha": df["fecha"],
            "equipo": df["equipo_visitante"],
            "oponente": df["equipo_local"],
            "elo": df["elo_visitante"],
            "gf": df["goles_visitante"],
            "gc": df["goles_local"],
            "is_home": 0,
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long["win"] = (long["gf"] > long["gc"]).astype(int)
    return long.sort_values(["equipo", "fecha"]).reset_index(drop=True)


def _rolling_team_features(long: pd.DataFrame) -> pd.DataFrame:
    """Rolling de los últimos WINDOW partidos por equipo, con shift(1)."""
    g = long.groupby("equipo", group_keys=False)

    # shift(1) excluye el partido actual -> sin leakage
    long["gf_avg_10"] = g["gf"].apply(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()
    )
    long["gc_avg_10"] = g["gc"].apply(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()
    )
    long["win_rate_10"] = g["win"].apply(
        lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()
    )
    # Pendiente de Elo: elo actual - elo de hace WINDOW partidos
    long["delta_elo_10"] = g["elo"].apply(lambda s: s - s.shift(WINDOW))
    return long


def _h2h_features(long: pd.DataFrame) -> pd.DataFrame:
    """Win rate y goles a favor históricos contra ESE oponente (expanding)."""
    long = long.sort_values(["equipo", "oponente", "fecha"])
    g = long.groupby(["equipo", "oponente"], group_keys=False)
    long["h2h_win_rate"] = g["win"].apply(lambda s: s.shift(1).expanding().mean())
    long["h2h_avg_gf"] = g["gf"].apply(lambda s: s.shift(1).expanding().mean())
    return long


def build(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Construye el dataset de features a nivel partido."""
    long = _to_long(df_clean)
    long = _rolling_team_features(long)
    long = _h2h_features(long)

    feat_cols = [
        "gf_avg_10",
        "gc_avg_10",
        "win_rate_10",
        "delta_elo_10",
        "h2h_win_rate",
        "h2h_avg_gf",
    ]

    # Separar perspectiva local y visitante y volver a match-level
    home = long[long["is_home"] == 1].set_index("match_id")[feat_cols]
    home = home.add_suffix("_home")
    away = long[long["is_home"] == 0].set_index("match_id")[feat_cols]
    away = away.add_suffix("_away")

    base = df_clean.reset_index().rename(columns={"index": "match_id"}).set_index(
        "match_id"
    )
    out = base.join(home).join(away)

    # Variable estrella y absolutos
    out["elo_diff"] = out["elo_local"] - out["elo_visitante"]

    # Imputar NaN iniciales (equipos sin historial suficiente) con 0
    out[home.columns.tolist() + away.columns.tolist()] = (
        out[home.columns.tolist() + away.columns.tolist()].fillna(0.0)
    )

    out = out.sort_values("fecha").reset_index(drop=True)
    logger.info("Features construidas: %d filas, %d columnas", len(out), out.shape[1])
    return out


def feature_columns() -> list[str]:
    """Lista canónica de columnas predictoras para los modelos."""
    cols = ["elo_diff", "elo_local", "elo_visitante", "es_neutral", "importancia"]
    for side in ("home", "away"):
        cols += [
            f"gf_avg_10_{side}",
            f"gc_avg_10_{side}",
            f"win_rate_10_{side}",
            f"delta_elo_10_{side}",
            f"h2h_win_rate_{side}",
            f"h2h_avg_gf_{side}",
        ]
    return cols


def run(clean_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    """Pipeline Fase 2 completo."""
    clean_path = clean_path or (DATA_PROCESSED / "matches_clean.csv")
    out_path = out_path or (DATA_PROCESSED / "features.csv")
    df_clean = pd.read_csv(clean_path, parse_dates=["fecha"])
    out = build(df_clean)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    logger.info("Guardado en %s", out_path)
    return out


if __name__ == "__main__":
    run()
