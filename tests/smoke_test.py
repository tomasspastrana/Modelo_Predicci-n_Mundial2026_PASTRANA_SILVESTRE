"""Smoke test end-to-end con datos sintéticos (sin scraper ni datos reales).

Genera un histórico ficticio de partidos, lo pasa por ETL -> features ->
modelos -> simulación, y verifica que cada etapa produce salidas coherentes.
No valida calidad predictiva, solo que la maquinaria corre sin romperse.

    python tests/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import etl, features, models, simulation  # noqa: E402
from src.utils import set_seed  # noqa: E402

TEAMS = [
    "Argentina", "Brazil", "France", "Spain", "England", "Germany",
    "Portugal", "Netherlands", "Italy", "Croatia", "Uruguay", "Mexico",
    "United States", "Japan", "Senegal", "Morocco",
]


def make_synthetic(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Crea partidos ficticios con Elo y goles correlacionados al Elo."""
    rng = np.random.default_rng(seed)
    base_elo = {t: rng.uniform(1700, 2100) for t in TEAMS}
    dates = pd.date_range("2008-01-01", "2023-12-01", periods=n)

    rows = []
    for d in dates:
        a, b = rng.choice(TEAMS, size=2, replace=False)
        elo_a = base_elo[a] + rng.normal(0, 30)
        elo_b = base_elo[b] + rng.normal(0, 30)
        lam_a = np.exp(0.2 + (elo_a - elo_b) / 400)
        lam_b = np.exp(0.2 + (elo_b - elo_a) / 400)
        rows.append(
            {
                "date": d,
                "home_team": a,
                "away_team": b,
                "elo_home": round(elo_a, 1),
                "elo_away": round(elo_b, 1),
                "home_score": rng.poisson(lam_a),
                "away_score": rng.poisson(lam_b),
                "tournament": rng.choice(
                    ["Friendly", "Qualification", "World Cup"], p=[0.5, 0.4, 0.1]
                ),
                "neutral": rng.choice([0, 1], p=[0.7, 0.3]),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    set_seed()
    print(">> Generando datos sintéticos...")
    raw = make_synthetic()

    print(">> Fase 1: ETL clean...")
    clean = etl.clean(raw)
    assert not clean.empty, "ETL devolvió vacío"
    assert clean["fecha"].is_monotonic_increasing, "No quedó ordenado por fecha"
    print(f"   clean: {len(clean)} filas")

    print(">> Fase 2: Features...")
    feats = features.build(clean)
    expected = features.feature_columns()
    missing = [c for c in expected if c not in feats.columns]
    assert not missing, f"Faltan features: {missing}"
    assert not feats[expected].isna().any().any(), "Hay NaN en features"
    print(f"   features: {len(feats)} filas, {len(expected)} predictoras")

    print(">> Fase 3: Poisson + walk-forward (subset rápido)...")
    # Recortamos las ventanas WF a fechas presentes en el sintético
    models.WC_WINDOWS = {2022: ("2022-06-01", "2022-09-01")}
    pm = models.PoissonModel().fit(feats)
    lam_h, lam_a = pm.predict_lambdas(feats.head(5))
    assert (lam_h > 0).all() and (lam_a > 0).all(), "Lambdas no positivas"

    # Verificación de las métricas
    probs = models.outcome_probs(models.score_matrix(1.5, 1.2, pm.rho))
    assert abs(sum(probs) - 1.0) < 1e-6, "Probabilidades 1X2 no suman 1"
    r = models.rps((0.6, 0.25, 0.15), 0)
    assert 0 <= r <= 1, "RPS fuera de rango"
    print(f"   rho={pm.rho:.4f}  probs1X2={tuple(round(p,3) for p in probs)}  RPS_ok")

    print(">> Fase 3: XGBoost fit...")
    xm = models.XGBoostModel(params={"n_estimators": 50}).fit(feats)
    lh, la = xm.predict_lambdas(feats.head(3))
    assert (lh > 0).all(), "XGBoost lambdas no positivas"
    print("   XGBoost OK")

    print(">> Fase 4: Simulación Monte Carlo (n=200, grupos reducidos)...")
    state = simulation.build_team_state(feats)
    # Grupos sintéticos con equipos que existen en el state
    simulation.GROUPS_2026 = {
        "A": ["Argentina", "Brazil", "France", "Spain"],
        "B": ["England", "Germany", "Portugal", "Netherlands"],
        "C": ["Italy", "Croatia", "Uruguay", "Mexico"],
        "D": ["United States", "Japan", "Senegal", "Morocco"],
    }
    # 4 grupos x top-2 = 8 clasificados (sin terceros) -> bracket potencia de 2
    table = simulation.simulate_tournament(pm, state, n=200, seed=1, n_best_thirds=0)
    assert len(table) == 16, "Tabla no tiene 16 equipos"
    assert abs(table["p_campeon"].sum() - 1.0) < 0.05, "p_campeon no suma ~1"
    assert (table["p_grupos"] >= table["p_campeon"]).all(), "p_grupos < p_campeon"
    print(table.to_string(index=False))

    print("\n[OK] SMOKE TEST OK - pipeline completo corre end-to-end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
