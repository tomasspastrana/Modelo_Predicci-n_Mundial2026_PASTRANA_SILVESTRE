"""Fase 1 (obtención) — Scraper REAL de eloratings.net.

Estructura del sitio (verificada):
- La web es un shell JS; los datos se cargan vía $.ajax('<page>.tsv').
- Diccionarios:
    en.teams.tsv        -> código (2 letras) -> nombre del país
    en.tournaments.tsv  -> código de torneo  -> nombre
- Partidos por equipo:
    <Nombre_Con_Guiones>.tsv  (ej. Brazil.tsv, United_States.tsv)
  Cada archivo tiene 16 columnas, una fila por partido del equipo:
    0:año 1:mes 2:día 3:cod_local 4:cod_visitante 5:goles_local 6:goles_visit
    7:cod_torneo 8:país_sede(neutral) 9:delta_elo(perspectiva local)
    10:elo_local_POST 11:elo_visitante_POST 12,13:cambios_rank 14,15:ranks

CLAVE — el Elo del TSV es POST-partido. Para evitar leakage se reconstruye
el Elo PRE-partido (zero-sum):
    elo_local_pre     = elo_local_post  - delta
    elo_visitante_pre = elo_visitante_post + delta

Cada partido aparece en los archivos de AMBOS equipos: se deduplica por
(fecha, local, visitante).

Salida: data/raw/eloratings_raw.csv con columnas que consume etl.py:
    date | home_team | away_team | home_score | away_score |
    elo_home | elo_away | tournament | neutral
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests

from .utils import DATA_RAW, get_logger

logger = get_logger("scraper")

BASE_URL = "https://www.eloratings.net"
HEADERS = {"User-Agent": "Mozilla/5.0 (academic-project; football-model)"}
N_COLS = 16


def _get_text(url: str, session: requests.Session) -> str | None:
    """GET con encoding UTF-8 forzado; None si falla o es una página HTML 404."""
    try:
        resp = session.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.debug("Fallo %s (%s)", url, exc)
        return None
    if resp.text.lstrip().startswith("<!DOCTYPE"):
        return None  # eloratings devuelve HTML para rutas inexistentes
    resp.encoding = "utf-8"
    return resp.text


def fetch_dictionaries(session: requests.Session) -> tuple[dict, dict]:
    """Descarga los diccionarios de equipos y torneos."""
    teams_txt = _get_text(f"{BASE_URL}/en.teams.tsv", session)
    tour_txt = _get_text(f"{BASE_URL}/en.tournaments.tsv", session)
    if teams_txt is None or tour_txt is None:
        raise RuntimeError("No se pudieron descargar los diccionarios base.")

    code2name = {}
    for ln in teams_txt.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2:
            code2name[parts[0]] = parts[1]

    tour2name = {"F": "Friendly"}  # 'F' no figura en el diccionario
    for ln in tour_txt.splitlines():
        parts = ln.split("\t")
        if len(parts) >= 2:
            tour2name[parts[0]] = parts[1]

    logger.info("Diccionarios: %d equipos, %d torneos", len(code2name), len(tour2name))
    return code2name, tour2name


def _route(name: str) -> str:
    """Nombre de equipo -> ruta del archivo TSV (espacios por guion bajo)."""
    return name.replace(" ", "_")


def fetch_team_matches(
    name: str, session: requests.Session, code2name: dict, tour2name: dict
) -> list[dict]:
    """Descarga y parsea los partidos de un equipo. Devuelve lista de dicts."""
    txt = _get_text(f"{BASE_URL}/{_route(name)}.tsv", session)
    if txt is None:
        return []

    rows = []
    for ln in txt.splitlines():
        c = ln.split("\t")
        if len(c) != N_COLS:
            continue
        try:
            year, month, day = c[0], c[1], c[2]
            home_code, away_code = c[3], c[4]
            home_goals, away_goals = c[5], c[6]
            tour_code = c[7]
            venue = c[8]
            delta = _to_int(c[9])
            elo_home_post = _to_int(c[10])
            elo_away_post = _to_int(c[11])
        except (IndexError, ValueError):
            continue
        if delta is None or elo_home_post is None or elo_away_post is None:
            continue

        rows.append(
            {
                "date": f"{year}-{month}-{day}",
                "home_team": code2name.get(home_code, home_code),
                "away_team": code2name.get(away_code, away_code),
                "home_score": home_goals,
                "away_score": away_goals,
                # Reconstrucción del Elo PRE-partido (ver docstring)
                "elo_home": elo_home_post - delta,
                "elo_away": elo_away_post + delta,
                "tournament": tour2name.get(tour_code, tour_code),
                "neutral": 1 if venue.strip() else 0,
            }
        )
    return rows


def _to_int(value: str) -> int | None:
    """Convierte texto a int tolerando el signo menos unicode (U+2212) y '+'."""
    if value is None:
        return None
    v = value.strip().replace("−", "-").replace("+", "")
    if v in ("", "-"):
        return None
    try:
        return int(v)
    except ValueError:
        return None


def scrape_all(
    start: int = 1990,
    end: int = 2025,
    out_path: Path | None = None,
    pause: float = 0.4,
    teams: list[str] | None = None,
) -> pd.DataFrame:
    """Itera todos los equipos, consolida y deduplica los partidos.

    Args:
        start/end: filtra por año del partido.
        teams: lista opcional de nombres a scrapear (default: todos los del dict).
    """
    out_path = out_path or (DATA_RAW / "eloratings_raw.csv")

    with requests.Session() as session:
        code2name, tour2name = fetch_dictionaries(session)
        team_names = teams or sorted(set(code2name.values()))
        logger.info("Scrapeando %d equipos...", len(team_names))

        all_rows: list[dict] = []
        for i, name in enumerate(team_names, 1):
            rows = fetch_team_matches(name, session, code2name, tour2name)
            all_rows.extend(rows)
            if i % 25 == 0:
                logger.info("  %d/%d equipos (%d filas crudas)", i, len(team_names), len(all_rows))
            time.sleep(pause)

    if not all_rows:
        raise RuntimeError("No se obtuvo ningún partido. ¿Cambió la estructura del sitio?")

    df = pd.DataFrame(all_rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Filtro de años y deduplicación (cada partido está en 2 archivos)
    df = df[(df["date"].dt.year >= start) & (df["date"].dt.year <= end)]
    before = len(df)
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"]).reset_index(drop=True)
    logger.info("Partidos: %d crudos -> %d tras deduplicar", before, len(df))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Guardado en %s (%d partidos)", out_path, len(df))
    return df


# Alias retrocompatible con main.py / CLAUDE.md
def scrape_range(start: int = 1990, end: int = 2025, **kwargs) -> pd.DataFrame:
    return scrape_all(start=start, end=end, **kwargs)


if __name__ == "__main__":
    scrape_all()
