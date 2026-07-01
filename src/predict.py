"""Predicción de partidos individuales + explicabilidad SHAP.

Lógica compartida entre la API (Fase 5) y el CLI. Carga el modelo final y el
estado de equipos una sola vez y expone:
  - predict_match: probabilidades 1X2, goles esperados y marcadores top.
  - explain_match: top features que más pesaron (SHAP, solo XGBoost).
"""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from .models import outcome_probs, score_matrix
from .simulation import build_match_features, build_team_state
from .utils import DATA_PROCESSED, MODELS_DIR, get_logger

logger = get_logger("predict")


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[object, dict]:
    """Carga (modelo final, estado de equipos). Cacheado en memoria."""
    candidates = list(MODELS_DIR.glob("*_final.pkl"))
    if not candidates:
        raise FileNotFoundError("No hay modelo entrenado. Corré 'python main.py train'.")
    model = pickle.load(open(candidates[0], "rb"))
    df = pd.read_csv(DATA_PROCESSED / "features.csv", parse_dates=["fecha"])
    state = build_team_state(df)
    logger.info("Artefactos cargados: %s, %d equipos", candidates[0].name, len(state))
    return model, state


def available_teams(state: dict) -> list[str]:
    """Lista ordenada de equipos disponibles para predecir."""
    return sorted(state.keys())


def _match_lambdas(model, state, team_a, team_b, neutral) -> tuple[float, float]:
    """Goles esperados (a, b). En neutral promedia ambas orientaciones para
    eliminar el sesgo residual de 'local' que da el modelo al primer equipo."""
    feats = build_match_features(team_a, team_b, state, es_neutral=int(neutral))
    lam_h, lam_a = model.predict_lambdas(feats)
    if not neutral:
        return float(lam_h[0]), float(lam_a[0])
    # Orientación inversa
    feats_r = build_match_features(team_b, team_a, state, es_neutral=1)
    lam_h_r, lam_a_r = model.predict_lambdas(feats_r)
    # a: local en la 1ra, visitante en la 2da; b al revés
    lam_a_final = (lam_h[0] + lam_a_r[0]) / 2
    lam_b_final = (lam_a[0] + lam_h_r[0]) / 2
    return float(lam_a_final), float(lam_b_final)


def predict_match(
    team_a: str, team_b: str, neutral: bool = True, top_scores: int = 5
) -> dict:
    """Predice un partido. team_a es el 'local' salvo que neutral=True.

    Devuelve probabilidades 1X2, goles esperados y los marcadores más probables.
    """
    model, state = load_artifacts()
    for t in (team_a, team_b):
        if t not in state:
            raise KeyError(f"Equipo desconocido: {t!r}")

    lam_h0, lam_a0 = _match_lambdas(model, state, team_a, team_b, neutral)
    lam_h, lam_a = np.array([lam_h0]), np.array([lam_a0])
    matrix = score_matrix(lam_h[0], lam_a[0], model.rho)
    p_home, p_draw, p_away = outcome_probs(matrix)

    flat_idx = np.argsort(matrix.ravel())[::-1][:top_scores]
    scorelines = []
    for idx in flat_idx:
        h, a = np.unravel_index(idx, matrix.shape)
        scorelines.append(
            {"home": int(h), "away": int(a), "prob": round(float(matrix[h, a]), 4)}
        )

    return {
        "home_team": team_a,
        "away_team": team_b,
        "neutral": neutral,
        "elo_home": int(state[team_a]["elo"]),
        "elo_away": int(state[team_b]["elo"]),
        "expected_goals": {"home": round(float(lam_h[0]), 2), "away": round(float(lam_a[0]), 2)},
        "probabilities": {
            "home_win": round(float(p_home), 4),
            "draw": round(float(p_draw), 4),
            "away_win": round(float(p_away), 4),
        },
        "top_scorelines": scorelines,
    }


def explain_match(team_a: str, team_b: str, neutral: bool = True, top_k: int = 5) -> dict:
    """SHAP: features que más influyeron en los goles esperados de cada equipo.

    Solo disponible para el modelo XGBoost (TreeExplainer).
    """
    import shap

    model, state = load_artifacts()
    if not hasattr(model, "model_home") or model.model_home.__class__.__name__ != "XGBRegressor":
        return {"available": False, "reason": "SHAP solo soportado para XGBoost."}

    feats = build_match_features(team_a, team_b, state, es_neutral=int(neutral))

    def top_contributions(xgb_model) -> list[dict]:
        explainer = shap.TreeExplainer(xgb_model)
        vals = explainer.shap_values(feats)[0]
        order = np.argsort(np.abs(vals))[::-1][:top_k]
        return [
            {
                "feature": feats.columns[i],
                "value": round(float(feats.iloc[0, i]), 3),
                "shap": round(float(vals[i]), 4),
            }
            for i in order
        ]

    return {
        "available": True,
        "home_goals_drivers": top_contributions(model.model_home),
        "away_goals_drivers": top_contributions(model.model_away),
    }
