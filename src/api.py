"""Fase 5 — API REST (FastAPI) para servir el modelo del Mundial 2026.

Sirve a la vez la API JSON (bajo el prefijo ``/api``) y el frontend React
compilado (``frontend/dist``) desde un único proceso uvicorn.

Endpoints JSON:
  GET  /api/health           -> info y health check
  GET  /api/teams            -> lista de equipos disponibles
  GET  /api/ranking?top=20   -> ranking Elo de selecciones
  GET  /api/groups           -> 12 grupos + 72 partidos con predicción 1X2
  POST /api/predict          -> probabilidades 1X2 + goles + marcadores
  POST /api/explain          -> SHAP: features que más pesaron
  GET  /api/simulate         -> tabla de probabilidades del torneo (Monte Carlo)

Levantar:
    uvicorn src.api:app --reload
o:
    python main.py serve
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import predict as P
from .simulation import GROUPS_2026
from .utils import DATA_PROCESSED, get_logger

logger = get_logger("api")

# Raíz del repo -> frontend/dist (build de Vite). Puede no existir todavía.
REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

app = FastAPI(
    title="Mundial 2026 — Modelo Predictivo",
    description="Predicción de partidos y simulación del torneo (XGBoost + Monte Carlo).",
    version="1.0.0",
)

# CORS para el dev server de Vite (npm run dev en :5173).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MatchRequest(BaseModel):
    home_team: str = Field(..., examples=["Spain"])
    away_team: str = Field(..., examples=["Argentina"])
    neutral: bool = Field(True, description="False si el primer equipo juega de local.")


# ---------------------------------------------------------------------------
# Endpoints JSON (prefijo /api)
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    """Info del servicio y artefactos disponibles."""
    model_loaded = True
    model_name = None
    try:
        model, _ = P.load_artifacts()
        model_name = type(model).__name__
    except Exception:  # noqa: BLE001 — sin modelo entrenado todavía
        model_loaded = False
    return {
        "service": "Mundial 2026 Predictor",
        "model_loaded": model_loaded,
        "model": model_name,
        "fixture_ready": (DATA_PROCESSED / "fixture_predictions.csv").exists(),
        "simulation_ready": (DATA_PROCESSED / "tournament_probabilities.csv").exists(),
    }


@app.get("/api/teams")
def teams() -> dict:
    _, state = P.load_artifacts()
    names = P.available_teams(state)
    return {"count": len(names), "teams": names}


@app.get("/api/ranking")
def ranking(top: int = Query(20, ge=1, le=400)) -> list[dict]:
    """Ranking de selecciones por su último Elo conocido."""
    _, state = P.load_artifacts()
    rows = sorted(state.items(), key=lambda kv: kv[1]["elo"], reverse=True)
    return [
        {"rank": i + 1, "team": team, "elo": int(round(info["elo"]))}
        for i, (team, info) in enumerate(rows[:top])
    ]


@app.get("/api/groups")
def groups() -> dict:
    """Los 12 grupos del Mundial 2026 + los 72 partidos con predicción 1X2."""
    path = DATA_PROCESSED / "fixture_predictions.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Fixture no generado. Corré 'python main.py fixture' primero.",
        )
    df = pd.read_csv(path, dtype=str).fillna("")
    matches: list[dict] = []
    for _, r in df.iterrows():
        played = r["real_local"] != "" and r["real_visitante"] != ""
        matches.append(
            {
                "group": r["grupo"],
                "jornada": int(r["jornada"]) if r["jornada"] else None,
                "home_team": r["local"],
                "away_team": r["visitante"],
                "p_home_win": float(r["p_local"]),
                "p_draw": float(r["p_empate"]),
                "p_away_win": float(r["p_visitante"]),
                "pred_marcador": r.get("pred_marcador", ""),
                "played": played,
                "score": f"{r['real_local']}-{r['real_visitante']}" if played else None,
            }
        )
    return {"groups": GROUPS_2026, "matches": matches}


@app.post("/api/predict")
def predict_match(req: MatchRequest) -> dict:
    try:
        return P.predict_match(req.home_team, req.away_team, neutral=req.neutral)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/explain")
def explain_match(req: MatchRequest) -> dict:
    try:
        prediction = P.predict_match(req.home_team, req.away_team, neutral=req.neutral)
        explanation = P.explain_match(req.home_team, req.away_team, neutral=req.neutral)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"prediction": prediction, "explanation": explanation}


@app.get("/api/simulate")
def simulate_tournament() -> list[dict]:
    """Devuelve la tabla de probabilidades ya calculada (Fase 4)."""
    path: Path = DATA_PROCESSED / "tournament_probabilities.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Tabla no generada. Corré 'python main.py simulate' primero.",
        )
    table = pd.read_csv(path)
    return table.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Frontend compilado (Vite) — se monta al final para no tapar /api/*.
# ---------------------------------------------------------------------------
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
    logger.info("Frontend servido desde %s", FRONTEND_DIST)
else:
    logger.warning(
        "frontend/dist no existe — corré 'npm run build' en frontend/. "
        "Mientras tanto la API responde en /api/* y /docs."
    )

    @app.get("/")
    def root() -> dict:
        return {
            "service": "Mundial 2026 Predictor",
            "frontend": "no compilado (corré 'npm run build' en frontend/)",
            "api": ["/api/health", "/api/teams", "/api/ranking", "/api/groups",
                    "/api/predict", "/api/explain", "/api/simulate"],
            "docs": "/docs",
        }
