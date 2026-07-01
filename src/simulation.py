"""Fase 4 — Motor de simulación Monte Carlo (Mundial 2026, 48 equipos).

Formato:
- 12 grupos de 4. Round-robin.
- Clasifican: 2 primeros de cada grupo (24) + 8 mejores terceros = 32.
- Bracket de eliminación directa: 32 -> 16 -> 8 -> 4 -> 2 -> campeón.

NOTA: GROUPS_2026 contiene los 12 grupos. Reemplazar por el sorteo oficial
de la FIFA cuando esté confirmado. Los equipos deben existir en el team_state
(derivado de las features) para tener Elo y forma reciente.
"""
from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .features import feature_columns
from .models import score_matrix
from .utils import DATA_PROCESSED, MODELS_DIR, get_logger, set_seed

logger = get_logger("simulation")

# --- Sorteo OFICIAL Mundial 2026 (final draw, 5-dic-2025, Washington DC) ------
# Nombres normalizados a como aparecen en el dataset de eloratings.net.
GROUPS_2026: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia-Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curaçao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde Islands", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "Congo DR", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}


# ---------------------------------------------------------------------------
# Estado de cada equipo (último Elo y forma reciente conocidos)
# ---------------------------------------------------------------------------
def build_team_state(df_features: pd.DataFrame) -> dict[str, dict]:
    """Para cada equipo, toma su fila más reciente como local o visitante."""
    state: dict[str, dict] = {}
    df = df_features.sort_values("fecha")

    for _, row in df.iterrows():
        for side in ("local", "visitante"):
            team = row[f"equipo_{side}"]
            suffix = "home" if side == "local" else "away"
            state[team] = {
                "elo": row[f"elo_{side}"],
                "gf_avg_10": row[f"gf_avg_10_{suffix}"],
                "gc_avg_10": row[f"gc_avg_10_{suffix}"],
                "win_rate_10": row[f"win_rate_10_{suffix}"],
                "delta_elo_10": row[f"delta_elo_10_{suffix}"],
                "h2h_win_rate": row[f"h2h_win_rate_{suffix}"],
                "h2h_avg_gf": row[f"h2h_avg_gf_{suffix}"],
            }
    logger.info("Estado construido para %d equipos", len(state))
    return state


def build_match_features(
    team_a: str, team_b: str, state: dict[str, dict], es_neutral: int = 1
) -> pd.DataFrame:
    """Construye la fila de features para un cruce hipotético A vs B."""
    a, b = state[team_a], state[team_b]
    row = {
        "elo_diff": a["elo"] - b["elo"],
        "elo_local": a["elo"],
        "elo_visitante": b["elo"],
        "es_neutral": es_neutral,
        "importancia": 4,  # Mundial
    }
    for side, st in (("home", a), ("away", b)):
        row[f"gf_avg_10_{side}"] = st["gf_avg_10"]
        row[f"gc_avg_10_{side}"] = st["gc_avg_10"]
        row[f"win_rate_10_{side}"] = st["win_rate_10"]
        row[f"delta_elo_10_{side}"] = st["delta_elo_10"]
        row[f"h2h_win_rate_{side}"] = st["h2h_win_rate"]
        row[f"h2h_avg_gf_{side}"] = st["h2h_avg_gf"]
    return pd.DataFrame([row])[feature_columns()]


# ---------------------------------------------------------------------------
# Simulación de partidos
# ---------------------------------------------------------------------------
def _sample_scoreline(matrix: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    """Muestrea un resultado exacto de la matriz de probabilidades."""
    flat = matrix.ravel()
    idx = rng.choice(len(flat), p=flat / flat.sum())
    return divmod(idx, matrix.shape[1])


def precompute_matchups(
    teams: list[str], model, state: dict
) -> dict[tuple[str, str], np.ndarray]:
    """Precomputa la matriz de resultados de TODOS los pares ordenados.

    Como en el Mundial todos los cruces son en cancha neutral, los lambdas de
    A vs B no dependen de la ronda: se calculan una sola vez (batch) y se
    cachean. Esto convierte ~1M de predicciones por simulación en ~2k.
    """
    pairs = [(a, b) for a in teams for b in teams if a != b]
    feats = pd.concat(
        [build_match_features(a, b, state) for a, b in pairs], ignore_index=True
    )
    lam_h, lam_a = model.predict_lambdas(feats)
    lam_home = {(a, b): lam_h[k] for k, (a, b) in enumerate(pairs)}
    lam_away = {(a, b): lam_a[k] for k, (a, b) in enumerate(pairs)}

    # Simetrizar: en cancha neutral el orden no debe dar ventaja. Promediar
    # los goles esperados de A entre 'A de local' y 'A de visitante'.
    cache: dict[tuple[str, str], np.ndarray] = {}
    for a, b in pairs:
        lam_a_sym = (lam_home[(a, b)] + lam_away[(b, a)]) / 2
        lam_b_sym = (lam_away[(a, b)] + lam_home[(b, a)]) / 2
        cache[(a, b)] = score_matrix(lam_a_sym, lam_b_sym, model.rho)
    logger.info("Matrices precomputadas (simétricas) para %d pares", len(cache))
    return cache


def simulate_match(
    team_a: str,
    team_b: str,
    cache: dict,
    rng: np.random.Generator,
    knockout: bool = False,
) -> tuple[int, int, str]:
    """Simula un partido desde la matriz cacheada. Empate de knockout = penales.

    Devuelve (goles_a, goles_b, ganador) — ganador relevante en knockout.
    """
    ga, gb = _sample_scoreline(cache[(team_a, team_b)], rng)
    winner = team_a if ga > gb else team_b if gb > ga else None
    if knockout and winner is None:
        winner = team_a if rng.random() < 0.5 else team_b  # penales ~ Bernoulli(0.5)
    return ga, gb, winner


# ---------------------------------------------------------------------------
# Fase de grupos
# ---------------------------------------------------------------------------
def simulate_group(
    teams: list[str], cache: dict, rng: np.random.Generator
) -> list[tuple[str, int, int]]:
    """Round-robin. Devuelve [(equipo, puntos, dif_goles)] ordenado."""
    pts = dict.fromkeys(teams, 0)
    gd = dict.fromkeys(teams, 0)
    gf = dict.fromkeys(teams, 0)

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            ga, gb, _ = simulate_match(a, b, cache, rng, knockout=False)
            gd[a] += ga - gb
            gd[b] += gb - ga
            gf[a] += ga
            gf[b] += gb
            if ga > gb:
                pts[a] += 3
            elif gb > ga:
                pts[b] += 3
            else:
                pts[a] += 1
                pts[b] += 1

    # Orden: puntos, dif de goles, goles a favor
    ranked = sorted(teams, key=lambda t: (pts[t], gd[t], gf[t]), reverse=True)
    return [(t, pts[t], gd[t]) for t in ranked]


def select_best_thirds(
    thirds: list[tuple[str, int, int]], n: int = 8
) -> list[str]:
    """Elige los n mejores terceros por (puntos, dif de goles)."""
    ranked = sorted(thirds, key=lambda x: (x[1], x[2]), reverse=True)
    return [t[0] for t in ranked[:n]]


def _bracket_seed_positions(n: int) -> list[int] | None:
    """Orden de sembrado estándar (0-indexed). None si n no es potencia de 2.

    Devuelve los índices de seed de modo que emparejar posiciones adyacentes
    cruce al mejor con el peor (1vN, 2v(N-1)...) y los cabezas de serie solo
    puedan encontrarse en rondas avanzadas.
    """
    if n < 2 or (n & (n - 1)) != 0:  # no es potencia de 2
        return None
    seeds = [1]
    while len(seeds) < n:
        m = len(seeds) * 2
        seeds = [x for s in seeds for x in (s, m + 1 - s)]
    return [s - 1 for s in seeds]  # a 0-indexed


# ---------------------------------------------------------------------------
# Eliminatorias
# ---------------------------------------------------------------------------
def simulate_knockout(
    qualified: list[str], cache: dict, rng: np.random.Generator
) -> dict[str, str]:
    """Eliminación directa. Registra hasta qué fase llegó cada equipo.

    Bracket simplificado: emparejamiento secuencial de la lista sembrada.
    Para fidelidad total, reemplazar por el template oficial de cruces R32.

    El nombre de cada ronda se deduce del tamaño de 'current': cuando quedan
    16 equipos los ganadores llegan a 'cuartos', con 8 a 'semis', etc. Esto
    hace el bracket robusto ante cualquier cantidad inicial (con byes si es
    impar), no solo 32.
    """
    # tamaño restante -> etiqueta de la fase que alcanzan los ganadores
    size_to_stage = {32: "octavos", 16: "cuartos", 8: "semis", 4: "final", 2: "campeon"}
    reached: dict[str, str] = {t: "grupos" for t in qualified}
    current = qualified[:]

    while len(current) > 1:
        stage = size_to_stage.get(len(current), "octavos")
        next_round = []
        # Bye para el primer equipo si la ronda es impar (robustez)
        if len(current) % 2 == 1:
            next_round.append(current[0])
            current = current[1:]
        for k in range(0, len(current), 2):
            a, b = current[k], current[k + 1]
            _, _, winner = simulate_match(a, b, cache, rng, knockout=True)
            next_round.append(winner)
        for t in next_round:
            reached[t] = stage
        current = next_round

    if current:
        reached[current[0]] = "campeon"
    return reached


# ---------------------------------------------------------------------------
# Bucle Monte Carlo
# ---------------------------------------------------------------------------
# 'fuera' = no superó la fase de grupos; 'grupos' = clasificó a eliminatorias.
STAGES = ["fuera", "grupos", "octavos", "cuartos", "semis", "final", "campeon"]
STAGE_RANK = {s: i for i, s in enumerate(STAGES)}
REPORT_STAGES = ["grupos", "octavos", "cuartos", "semis", "final", "campeon"]


def _run_one_tournament(cache, state, rng, n_best_thirds: int = 8) -> dict[str, str]:
    """Simula un torneo completo y devuelve la fase máxima por equipo."""
    qualified_top2: list[str] = []
    thirds: list[tuple[str, int, int]] = []

    for teams in GROUPS_2026.values():
        standings = simulate_group(teams, cache, rng)
        qualified_top2.append(standings[0][0])
        qualified_top2.append(standings[1][0])
        thirds.append(standings[2])

    best_thirds = select_best_thirds(thirds, n_best_thirds)
    qualified = qualified_top2 + best_thirds

    # Sembrado tipo bracket: ordenar por Elo y disponer 1vN, 2v(N-1)... para
    # que los mejores no se crucen en la primera ronda.
    by_elo = sorted(qualified, key=lambda t: state[t]["elo"], reverse=True)
    positions = _bracket_seed_positions(len(by_elo))
    seeded = [by_elo[i] for i in positions] if positions else by_elo
    reached = simulate_knockout(seeded, cache, rng)

    # Baseline: todos 'fuera'; los clasificados arrancan al menos en 'grupos'
    result = {t: "fuera" for grp in GROUPS_2026.values() for t in grp}
    result.update(reached)
    return result


def simulate_tournament(
    model, state: dict, n: int = 10_000, seed: int = 42, n_best_thirds: int = 8
) -> pd.DataFrame:
    """Corre n torneos y agrega probabilidades acumuladas por fase."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    counters: dict[str, Counter] = defaultdict(Counter)

    # Precomputar matrices de todos los cruces posibles (una sola vez)
    teams_all = sorted({t for grp in GROUPS_2026.values() for t in grp})
    cache = precompute_matchups(teams_all, model, state)

    for it in range(n):
        reached = _run_one_tournament(cache, state, rng, n_best_thirds)
        for team, stage in reached.items():
            # Acumulado: llegar a 'semis' implica haber pasado por las previas
            max_rank = STAGE_RANK[stage]
            for s in REPORT_STAGES:
                if STAGE_RANK[s] <= max_rank:
                    counters[team][s] += 1
        if (it + 1) % 1000 == 0:
            logger.info("Simulaciones: %d/%d", it + 1, n)

    rows = []
    for team in {t for grp in GROUPS_2026.values() for t in grp}:
        c = counters[team]
        rows.append(
            {"equipo": team, **{f"p_{s}": c[s] / n for s in REPORT_STAGES}}
        )
    table = (
        pd.DataFrame(rows)
        .sort_values("p_campeon", ascending=False)
        .reset_index(drop=True)
    )
    return table


def run(
    model_path: Path | None = None,
    features_path: Path | None = None,
    n: int = 10_000,
) -> pd.DataFrame:
    """Pipeline Fase 4 completo."""
    features_path = features_path or (DATA_PROCESSED / "features.csv")
    df = pd.read_csv(features_path, parse_dates=["fecha"])
    state = build_team_state(df)

    if model_path is None:
        candidates = list(MODELS_DIR.glob("*_final.pkl"))
        if not candidates:
            raise FileNotFoundError("No hay modelo entrenado. Corré la Fase 3 primero.")
        model_path = candidates[0]
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info("Modelo cargado: %s", model_path.name)

    table = simulate_tournament(model, state, n=n)
    out = DATA_PROCESSED / "tournament_probabilities.csv"
    table.to_csv(out, index=False)
    logger.info("Tabla de probabilidades guardada en %s", out)
    return table


if __name__ == "__main__":
    run()
