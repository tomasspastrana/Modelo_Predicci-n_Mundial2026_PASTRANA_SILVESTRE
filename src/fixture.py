"""Fixture de fase de grupos del Mundial 2026 con predicciones del modelo.

Genera los 72 partidos de grupos (6 por grupo x 12), carga la predicción del
modelo para cada uno y deja columnas vacías para el resultado real. Luego se
puede evaluar el acierto cuando se vayan jugando.

    python main.py fixture            # genera el CSV con predicciones
    python main.py fixture --score    # recalcula aciertos con resultados reales

Salida: data/processed/fixture_predictions.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .predict import load_artifacts, predict_match
import math
from .simulation import GROUPS_2026
from .utils import DATA_PROCESSED, get_logger

logger = get_logger("fixture")

HOSTS = {"Mexico", "United States", "Canada"}  # juegan de local en su país

# Emparejamientos round-robin por posición (método del círculo), con jornada.
ROUND_ROBIN = [
    (1, 0, 1), (1, 2, 3),   # Jornada 1
    (2, 0, 2), (2, 3, 1),   # Jornada 2
    (3, 0, 3), (3, 1, 2),   # Jornada 3
]

OUT_PATH = DATA_PROCESSED / "fixture_predictions.csv"


def _result_code(home_goals: int, away_goals: int) -> str:
    """1 = gana local, X = empate, 2 = gana visitante."""
    if home_goals > away_goals:
        return "1"
    if home_goals == away_goals:
        return "X"
    return "2"


def _best_consistent_scoreline(
    scorelines: list[dict], outcome_code: str
) -> dict:
    """Devuelve el marcador más probable que sea coherente con el resultado.

    Si el modelo predice victoria local ('1'), busca el marcador de mayor
    probabilidad donde home > away. Si predice empate ('X'), home == away.
    Si predice victoria visitante ('2'), away > home.
    En caso de no encontrar ninguno (muy improbable), devuelve el primero.
    """
    def matches(s: dict) -> bool:
        if outcome_code == "1":
            return s["home"] > s["away"]
        if outcome_code == "2":
            return s["away"] > s["home"]
        return s["home"] == s["away"]  # "X"

    for s in scorelines:  # ya vienen ordenados por prob desc
        if matches(s):
            return s
    return scorelines[0]  # fallback (no debería ocurrir)


def generate() -> pd.DataFrame:
    """Construye el fixture de grupos con predicciones del modelo."""
    load_artifacts()  # precarga/caché
    rows = []

    for group, teams in GROUPS_2026.items():
        for matchday, i, j in ROUND_ROBIN:
            a, b = teams[i], teams[j]
            # Si un anfitrión juega, va de local (con ventaja); si no, neutral.
            if a in HOSTS or b in HOSTS:
                home, away = (a, b) if a in HOSTS else (b, a)
                neutral = False
            else:
                home, away = a, b
                neutral = True

            pred = predict_match(home, away, neutral=neutral, top_scores=20)
            p = pred["probabilities"]
            xg = pred["expected_goals"]
            # Resultado 1X2 desde las probabilidades (no desde el marcador-moda)
            code = max(
                ("1", "X", "2"),
                key=lambda k: p[{"1": "home_win", "X": "draw", "2": "away_win"}[k]],
            )
            # Marcador más probable CONSISTENTE con el resultado predicho
            best = _best_consistent_scoreline(pred["top_scorelines"], code)
            rows.append(
                {
                    "grupo": group,
                    "jornada": matchday,
                    "local": home,
                    "visitante": away,
                    "neutral": int(neutral),
                    "p_local": round(p["home_win"], 3),
                    "p_empate": round(p["draw"], 3),
                    "p_visitante": round(p["away_win"], 3),
                    "favorito": {"1": home, "X": "Empate", "2": away}[code],
                    "xg_local": xg["home"],
                    "xg_visitante": xg["away"],
                    "pred_resultado": code,
                    "pred_marcador": f"{best['home']}-{best['away']}",  # coherente con pred_resultado
                    # A completar a mano cuando se juegue:
                    "real_local": "",
                    "real_visitante": "",
                    "real_resultado": "",
                    "acierto_1x2": "",
                    "acierto_exacto": "",
                }
            )

    df = pd.DataFrame(rows).sort_values(["jornada", "grupo"]).reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    logger.info("Fixture generado: %d partidos -> %s", len(df), OUT_PATH)
    return df


def score() -> pd.DataFrame:
    """Recalcula los aciertos a partir de los resultados reales cargados."""
    if not OUT_PATH.exists():
        raise FileNotFoundError("No existe el fixture. Corré 'python main.py fixture' primero.")
    df = pd.read_csv(OUT_PATH, dtype=str).fillna("")

    played = 0
    hit_1x2 = 0
    hit_exact = 0
    for idx, r in df.iterrows():
        rl, rv = r["real_local"].strip(), r["real_visitante"].strip()
        if rl == "" or rv == "":
            df.at[idx, "real_resultado"] = ""
            df.at[idx, "acierto_1x2"] = ""
            df.at[idx, "acierto_exacto"] = ""
            continue
        gl, gv = int(rl), int(rv)
        real_code = _result_code(gl, gv)
        df.at[idx, "real_resultado"] = real_code
        ok_1x2 = int(real_code == r["pred_resultado"])
        ok_exact = int(f"{gl}-{gv}" == r["pred_marcador"])
        df.at[idx, "acierto_1x2"] = ok_1x2
        df.at[idx, "acierto_exacto"] = ok_exact
        played += 1
        hit_1x2 += ok_1x2
        hit_exact += ok_exact

    df.to_csv(OUT_PATH, index=False)
    if played:
        logger.info(
            "Jugados: %d | Acierto 1X2: %d/%d (%.1f%%) | Marcador exacto: %d/%d (%.1f%%)",
            played, hit_1x2, played, 100 * hit_1x2 / played,
            hit_exact, played, 100 * hit_exact / played,
        )
    else:
        logger.info("Todavía no hay resultados reales cargados en %s", OUT_PATH)
    return df
