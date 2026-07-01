# Proyecto Mundial 2026 — Modelo Predictivo (bundle completo)

Este archivo concatena todos los archivos importantes del proyecto para compartirlo con otra IA. Cada sección indica la ruta original.

## Índice de archivos

- `CLAUDE.md`
- `requirements.txt`
- `main.py`
- `src/__init__.py`
- `src/utils.py`
- `src/scraper.py`
- `src/etl.py`
- `src/features.py`
- `src/models.py`
- `src/simulation.py`
- `src/predict.py`
- `src/api.py`
- `src/fixture.py`
- `tests/smoke_test.py`


================================================================================
## CLAUDE.md
================================================================================

```markdown
# Mundial 2026 — Modelo Predictivo

Proyecto académico para predecir resultados del Mundial 2026 usando datos históricos de Elo y resultados internacionales. Orientado a presentación ante mesa examinadora.

## Stack técnico
- Python 3.11+
- pandas, numpy, scipy, statsmodels, xgboost, shap, scikit-learn, matplotlib/seaborn
- Consola primero — sin frontend web por ahora
- FastAPI reservada para Fase 5 (opcional)

## Fuente de datos única
**eloratings.net** — una sola fuente elimina el problema de name-matching.

### Estructura REAL del sitio (verificada, ver src/scraper.py)
La web es un shell JS que carga datos vía `$.ajax('<page>.tsv')`:
- `en.teams.tsv` — código (2 letras) -> nombre del país (331 equipos)
- `en.tournaments.tsv` — código de torneo -> nombre (la 'F' = Friendly no está, se agrega a mano)
- `<Nombre_Con_Guiones>.tsv` — partidos de ese equipo (ej. `United_States.tsv`)

Cada TSV de equipo: 16 columnas, una fila por partido:
```
0:año 1:mes 2:día 3:cod_local 4:cod_visit 5:goles_L 6:goles_V
7:cod_torneo 8:país_sede(neutral si != '') 9:delta_elo(persp. local)
10:elo_local_POST 11:elo_visit_POST 12,13:cambios_rank 14,15:ranks
```
Los números usan el signo menos unicode U+2212 (no '-') — normalizar.

### ⚠️ Elo es POST-partido — reconstruir PRE para evitar leakage
El scraper YA hace esta reconstrucción (zero-sum, verificada con Brasil 2014):
```
elo_local_pre  = elo_local_post  - delta
elo_visit_pre  = elo_visit_post  + delta
```
Cada partido aparece en los archivos de AMBOS equipos -> deduplicar por
(fecha, local, visitante). El scraper produce el CSV crudo ya con Elo PRE.

## Estructura de carpetas
```
mundial2026/
├── data/
│   ├── raw/          # CSV descargado de eloratings.net sin tocar
│   └── processed/    # Datasets limpios y con features
├── models/           # Modelos serializados (.pkl, .json)
├── notebooks/        # Exploración (opcional)
├── src/
│   ├── etl.py        # Fase 1: carga, limpieza, merge
│   ├── features.py   # Fase 2: ingeniería de características
│   ├── models.py     # Fase 3: Poisson, XGBoost, validación
│   ├── simulation.py # Fase 4: Monte Carlo + fixture 2026
│   └── utils.py      # Helpers compartidos
├── main.py           # Entry point consola
├── requirements.txt
└── CLAUDE.md
```

---

## Fase 1 — ETL

### Carga
- Leer CSV de `data/raw/` con pandas
- Parsear fechas correctamente (`parse_dates=['fecha']`)
- Ordenar por fecha ASC — crítico para ventanas móviles sin leakage

### Limpieza
- Estandarizar nombres de países a una lista canónica (definir diccionario de mapeo)
- Casos comunes: "USA" → "United States", "Korea Republic" → "South Korea", "IR Iran" → "Iran"
- Eliminar filas con goles nulos
- Filtrar partidos desde 1990 en adelante (Elo más estable y fútbol moderno)

### Codificación de torneo → importancia
```python
IMPORTANCIA = {
    "Friendly": 1,
    "Qualification": 2,
    "Continental": 3,
    "World Cup": 4,
}
```

### Output Fase 1
`data/processed/matches_clean.csv` con schema:
`fecha | equipo_local | equipo_visitante | elo_local | elo_visitante | goles_local | goles_visitante | es_neutral | importancia`

---

## Fase 2 — Feature Engineering

**Regla estricta: todas las features deben calcularse usando SOLO datos anteriores a la fecha del partido.**

### Variables derivadas por partido
| Feature | Descripción |
|---|---|
| `elo_diff` | `elo_local - elo_visitante` — variable más importante |
| `elo_local`, `elo_visitante` | Absolutos también como features |
| `es_neutral` | Bool: 0/1 |
| `importancia` | 1-4 según torneo |

### Ventanas móviles (últimos 10 partidos de cada equipo)
Calcular para local Y visitante por separado:
| Feature | Descripción |
|---|---|
| `gf_avg_10_{home/away}` | Goles a favor promedio últimos 10 |
| `gc_avg_10_{home/away}` | Goles en contra promedio últimos 10 |
| `win_rate_10_{home/away}` | Tasa de victorias últimos 10 |
| `delta_elo_10_{home/away}` | Pendiente del Elo últimos 10 (equipo en ascenso vs caída) |

### Head-to-head
| Feature | Descripción |
|---|---|
| `h2h_win_rate_home` | % victorias del local en historial directo |
| `h2h_avg_gf_home` | Goles promedio del local en historial directo |

### Target
- `goles_local` (int)
- `goles_visitante` (int)

### Output Fase 2
`data/processed/features.csv`

---

## Fase 3 — Modelado y Validación Temporal

### Modelo 1: Regresión de Poisson (baseline)
- Implementar con `statsmodels` (GLM con familia Poisson)
- Dos modelos separados: uno para goles_local, otro para goles_visitante
- **Corrección Dixon-Coles**: ajustar manualmente las probabilidades de resultados bajos (0-0, 1-0, 0-1, 1-1) ya que Poisson puro los subestima
  ```python
  def dixon_coles_correction(home_goals, away_goals, lambda_h, lambda_a, rho):
      # rho típico entre -0.1 y -0.2
  ```

### Modelo 2: XGBoost
- `objective='count:poisson'` — no usar MSE para conteos
- Detectar GPU automáticamente:
  ```python
  import subprocess, shutil
  def get_xgb_device():
      if shutil.which("nvidia-smi") and subprocess.call(
          ["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
      ) == 0:
          return "cuda"
      return "cpu"
  # Usar: XGBRegressor(tree_method="hist", device=get_xgb_device(), ...)
  ```
- Para este dataset (~50-80k filas) la diferencia CPU/GPU es mínima; la GPU aporta cuando Optuna corre >200 trials
- Predecir goles_local y goles_visitante con modelos separados
- Hyperparámetros a buscar: `n_estimators`, `max_depth`, `learning_rate`, `subsample`
- Usar `optuna` para búsqueda eficiente (no GridSearch)

### Walk-Forward Validation
Cortar estrictamente ANTES de cada Mundial:
```
Split 1: train < 2014-06-12, test = Mundial 2014
Split 2: train < 2018-06-14, test = Mundial 2018
Split 3: train < 2022-11-20, test = Mundial 2022
```
**No usar K-Fold — los datos son temporales.**

### Métrica de evaluación
- **Ranked Probability Score (RPS)** para resultado (local/empate/visitante) — no Brier Score (Brier es binario)
- **MAE** para goles exactos
- **Log-likelihood** para comparar distribuciones Poisson

Seleccionar modelo ganador basado en RPS promedio sobre los 3 Mundiales.

---

## Fase 4 — Simulación Monte Carlo

### Formato Mundial 2026 (48 equipos — DIFERENTE a ediciones anteriores)
- 12 grupos de 4 equipos
- Clasifican: 2 primeros de cada grupo + 8 mejores terceros = 32 equipos
- La lógica de selección de mejores terceros requiere comparar grupos distintos
- Luego bracket estándar: octavos → cuartos → semis → final

### Fixture
- Hardcodear los 12 grupos reales del Mundial 2026 en `simulation.py`
- Definir función `simular_partido(equipo_a, equipo_b, modelo)` → retorna `(goles_a, goles_b)`
- En fase de grupos usar Poisson para goles exactos (para clasificación por diferencia)
- En eliminatorias: si empate → simular penales como Bernoulli(0.5)

### Bucle Monte Carlo
```python
def simular_torneo(n=10_000, modelo=None):
    resultados = defaultdict(Counter)
    for _ in range(n):
        # simular fase de grupos
        # seleccionar mejores terceros
        # simular bracket eliminatorio
        # registrar campeón, finalistas, semis
    return calcular_probabilidades(resultados)
```

### Output
Tabla con columnas: `equipo | p_grupos | p_octavos | p_cuartos | p_semis | p_final | p_campeon`
Ordenada por `p_campeon` DESC.

---

## Fase 5 — API (opcional, post-presentación)

### FastAPI endpoints
- `POST /predict_match` — recibe `{equipo_a, equipo_b, es_neutral}`, devuelve probabilidades y SHAP values
- `GET /simulate_tournament` — devuelve tabla probabilística completa

### Explicabilidad
- SHAP `TreeExplainer` para XGBoost
- Devolver top-5 features que más influyeron en la predicción de ese partido específico

---

## Convenciones de código
- Type hints en todas las funciones públicas
- Un módulo por fase — no mezclar ETL con modelado
- `main.py` como CLI que ejecuta las fases en orden o individualmente
- Logs con `logging` estándar, no prints
- Semilla fija: `RANDOM_SEED = 42`

## Restricciones importantes
- **Nunca usar datos futuros al calcular features** — todas las ventanas móviles y H2H deben filtrarse por fecha < fecha del partido
- **No hacer K-Fold** — solo walk-forward temporal
- **XGBoost usa `count:poisson`** — no `reg:squarederror` para goles
- **Métrica principal es RPS**, no Brier Score ni accuracy

## Estado actual del proyecto
- [x] Estructura, requirements.txt, utils.py, main.py CLI
- [x] Fase 1: ETL (`src/etl.py` + `src/scraper.py`) — scraper VERIFICADO contra el sitio real
- [x] Fase 2: Feature Engineering (`src/features.py`)
- [x] Fase 3: Modelado y validación (`src/models.py`)
- [x] Fase 4: Simulación Monte Carlo (`src/simulation.py`)
- [x] Smoke test end-to-end con datos sintéticos (`tests/smoke_test.py`) — PASA
- [x] Datos REALES scrapeados: **32.580 partidos** (1990-2026) en data/raw/
- [x] Sorteo OFICIAL 2026 cargado en `GROUPS_2026` (verificado con Wikipedia)
- [x] **Corrida completa real**: XGBoost gana (RPS 0.1157). Campeón (cruces
      simétricos): España 11.5%, Argentina 9.5%, Francia 6.3%, Inglaterra 6.2%.
      Ver data/processed/tournament_probabilities.csv
- [x] **Predicción simétrica en cancha neutral**: `predict._match_lambdas` y
      `precompute_matchups` promedian ambas orientaciones para que el orden no dé
      ventaja de localía (clave: sin esto el favorito salía inflado a ~38%). Los
      hosts (MX/US/CA) sí juegan de local en fase de grupos.
- [x] Fixture de grupos con predicciones (`src/fixture.py`, 72 partidos):
      `python main.py fixture` genera el CSV; `--score` recalcula aciertos.
- [x] Fase 5: API FastAPI + SHAP (`src/api.py`, `src/predict.py`) — endpoints probados
- [ ] (Opcional) Frontend React; bracket oficial de cruces R32

## Pendientes conocidos / deuda técnica
- **Bracket eliminatorio simplificado**: usa sembrado por Elo (1vN, 2v(N-1)...)
  vía `_bracket_seed_positions`, NO el template oficial de cruces por posición de
  grupo. Las probabilidades de campeón son razonables; las de rondas intermedias
  tienen artefactos del bracket. Para fidelidad total, mapear el cruce oficial R32.
- **Warning XGBoost cuda/cpu**: benigno (datos en CPU, modelo en GPU). Para
  eliminarlo, convertir input a DMatrix en device, no es crítico.
- **Rendimiento simulación**: se precomputan las matrices de los 2256 pares una
  sola vez (`precompute_matchups`); 10.000 sims corren en ~10s.

## Cómo correr
```
python main.py scrape      # Fase 1a (requiere verificar scraper)
python main.py etl         # Fase 1b
python main.py features    # Fase 2
python main.py train       # Fase 3
python main.py simulate --n 10000   # Fase 4
python main.py all         # etl -> features -> train -> simulate
python main.py predict Mexico "South Africa" --local  # partido individual
python main.py serve       # Fase 5: API en http://127.0.0.1:8000 (/docs)
python tests/smoke_test.py # verificación end-to-end sin datos reales
```

## API (Fase 5) — endpoints
- `GET /teams` — equipos disponibles
- `POST /predict_match` — body: {home_team, away_team, neutral} -> probs 1X2 + goles + marcadores
- `POST /explain_match` — idem + SHAP (features que más pesaron)
- `GET /simulate_tournament` — tabla de probabilidades (lee el CSV de Fase 4)
- `GET /docs` — Swagger UI interactivo (ideal para la demo ante el jurado)
```

================================================================================
## requirements.txt
================================================================================

```text
# Core
pandas>=2.0
numpy>=1.24
scipy>=1.11

# Modeling
statsmodels>=0.14
xgboost>=2.0
scikit-learn>=1.3
optuna>=3.4
shap>=0.44

# Scraping / IO
requests>=2.31
beautifulsoup4>=4.12
lxml>=4.9

# Viz
matplotlib>=3.7
seaborn>=0.13

# API (Fase 5 - opcional)
fastapi>=0.110
uvicorn>=0.27

# Utils
tqdm>=4.66
```

================================================================================
## main.py
================================================================================

```python
"""CLI para ejecutar el pipeline del modelo Mundial 2026.

Uso:
    python main.py scrape      # Fase 1a: descarga eloratings.net -> data/raw/
    python main.py etl         # Fase 1b: limpieza -> matches_clean.csv
    python main.py features    # Fase 2: features.csv
    python main.py train       # Fase 3: validación + modelo final
    python main.py simulate    # Fase 4: tabla de probabilidades
    python main.py all         # etl -> features -> train -> simulate
    python main.py simulate --n 50000
"""
from __future__ import annotations

import argparse

from src import etl, features, models, simulation
from src.utils import get_logger, set_seed

logger = get_logger("main")


def cmd_scrape(args: argparse.Namespace) -> None:
    from src import scraper

    scraper.scrape_range(start=args.start, end=args.end)


def cmd_etl(args: argparse.Namespace) -> None:
    etl.run()


def cmd_features(args: argparse.Namespace) -> None:
    features.run()


def cmd_train(args: argparse.Namespace) -> None:
    _, best, _ = models.run()
    logger.info("Entrenamiento completo. Modelo ganador: %s", best)


def cmd_simulate(args: argparse.Namespace) -> None:
    table = simulation.run(n=args.n)
    print("\n=== Probabilidades Mundial 2026 (top 15) ===")
    print(table.head(15).to_string(index=False))


def cmd_all(args: argparse.Namespace) -> None:
    etl.run()
    features.run()
    models.run()
    cmd_simulate(args)


def cmd_predict(args: argparse.Namespace) -> None:
    from src import predict

    res = predict.predict_match(args.home, args.away, neutral=not args.local)
    p = res["probabilities"]
    print(f"\n{res['home_team']} (Elo {res['elo_home']}) vs "
          f"{res['away_team']} (Elo {res['elo_away']})"
          f"{'  [local]' if args.local else '  [neutral]'}")
    print(f"  Goles esperados: {res['expected_goals']['home']} - {res['expected_goals']['away']}")
    print(f"  Gana {res['home_team']}: {p['home_win']*100:.1f}%")
    print(f"  Empate:        {p['draw']*100:.1f}%")
    print(f"  Gana {res['away_team']}: {p['away_win']*100:.1f}%")
    print("  Marcadores probables:", end=" ")
    print(", ".join(f"{s['home']}-{s['away']} ({s['prob']*100:.0f}%)"
                    for s in res["top_scorelines"][:3]))


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("src.api:app", host=args.host, port=args.port, reload=args.reload)


def cmd_fixture(args: argparse.Namespace) -> None:
    from src import fixture

    if args.score:
        df = fixture.score()
        played = df[df["real_resultado"] != ""]
        print(f"\nPartidos cargados: {len(played)}/72")
        if len(played):
            print(played[["grupo", "local", "visitante", "pred_marcador",
                          "real_local", "real_visitante", "acierto_1x2"]].to_string(index=False))
    else:
        df = fixture.generate()
        print(f"\nFixture de grupos generado: {len(df)} partidos")
        print(df[["jornada", "grupo", "local", "visitante", "favorito",
                  "p_local", "p_empate", "p_visitante", "pred_marcador"]].head(12).to_string(index=False))
        print(f"\nCSV completo en: data/processed/fixture_predictions.csv")
        print("Cargá real_local y real_visitante a mano y corré: python main.py fixture --score")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Modelo predictivo Mundial 2026")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="Descargar datos de eloratings.net")
    p_scrape.add_argument("--start", type=int, default=1990)
    p_scrape.add_argument("--end", type=int, default=2025)
    p_scrape.set_defaults(func=cmd_scrape)

    sub.add_parser("etl", help="Limpieza Fase 1").set_defaults(func=cmd_etl)
    sub.add_parser("features", help="Feature engineering Fase 2").set_defaults(
        func=cmd_features
    )
    sub.add_parser("train", help="Validación y entrenamiento Fase 3").set_defaults(
        func=cmd_train
    )

    p_sim = sub.add_parser("simulate", help="Monte Carlo Fase 4")
    p_sim.add_argument("--n", type=int, default=10_000, help="Número de simulaciones")
    p_sim.set_defaults(func=cmd_simulate)

    p_all = sub.add_parser("all", help="Pipeline completo etl->features->train->simulate")
    p_all.add_argument("--n", type=int, default=10_000)
    p_all.set_defaults(func=cmd_all)

    p_pred = sub.add_parser("predict", help="Predecir un partido individual")
    p_pred.add_argument("home", help="Primer equipo")
    p_pred.add_argument("away", help="Segundo equipo")
    p_pred.add_argument("--local", action="store_true", help="El primer equipo juega de local (no neutral)")
    p_pred.set_defaults(func=cmd_predict)

    p_serve = sub.add_parser("serve", help="Levantar la API FastAPI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_fix = sub.add_parser("fixture", help="Generar fixture de grupos con predicciones")
    p_fix.add_argument("--score", action="store_true", help="Recalcular aciertos con resultados reales")
    p_fix.set_defaults(func=cmd_fixture)

    return parser


def main() -> None:
    set_seed()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
```

================================================================================
## src/__init__.py
================================================================================

```python

```

================================================================================
## src/utils.py
================================================================================

```python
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
```

================================================================================
## src/scraper.py
================================================================================

```python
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
```

================================================================================
## src/etl.py
================================================================================

```python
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
```

================================================================================
## src/features.py
================================================================================

```python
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
```

================================================================================
## src/models.py
================================================================================

```python
"""Fase 3 — Modelado y validación temporal.

Dos modelos predicen los goles esperados (lambda) de local y visitante:
  1. Poisson GLM (statsmodels) + corrección Dixon-Coles.
  2. XGBoost con objective='count:poisson'.

A partir de (lambda_local, lambda_visitante) se construye la matriz de
resultados y de ahí las probabilidades 1X2. Métrica principal: RPS.
Validación: walk-forward cortando antes de los Mundiales 2014/2018/2022.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from .features import feature_columns
from .utils import DATA_PROCESSED, MODELS_DIR, RANDOM_SEED, get_logger, get_xgb_device

logger = get_logger("models")

MAX_GOALS = 10
DEFAULT_RHO = -0.13

# Cortes walk-forward: (inicio_mundial, fin_mundial) por edición.
WC_WINDOWS = {
    2014: ("2014-06-12", "2014-07-13"),
    2018: ("2018-06-14", "2018-07-15"),
    2022: ("2022-11-20", "2022-12-18"),
}


# ---------------------------------------------------------------------------
# Dixon-Coles y probabilidades de resultado
# ---------------------------------------------------------------------------
def dixon_coles_tau(h: int, a: int, lam_h: float, lam_a: float, rho: float) -> float:
    """Factor de corrección DC para resultados bajos."""
    if h == 0 and a == 0:
        return 1.0 - lam_h * lam_a * rho
    if h == 0 and a == 1:
        return 1.0 + lam_h * rho
    if h == 1 and a == 0:
        return 1.0 + lam_a * rho
    if h == 1 and a == 1:
        return 1.0 - rho
    return 1.0


def score_matrix(
    lam_h: float, lam_a: float, rho: float = DEFAULT_RHO, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """Matriz (max_goals+1)^2 de probabilidades de cada resultado exacto."""
    h_probs = poisson.pmf(np.arange(max_goals + 1), lam_h)
    a_probs = poisson.pmf(np.arange(max_goals + 1), lam_a)
    matrix = np.outer(h_probs, a_probs)

    # Corrección DC en las 4 celdas bajas
    for h in (0, 1):
        for a in (0, 1):
            matrix[h, a] *= dixon_coles_tau(h, a, lam_h, lam_a, rho)

    total = matrix.sum()
    return matrix / total if total > 0 else matrix


def outcome_probs(matrix: np.ndarray) -> tuple[float, float, float]:
    """De la matriz a (p_local, p_empate, p_visitante)."""
    p_home = np.tril(matrix, -1).sum()  # local marca más
    p_draw = np.trace(matrix)
    p_away = np.triu(matrix, 1).sum()
    return float(p_home), float(p_draw), float(p_away)


def rps(probs: tuple[float, float, float], outcome_idx: int) -> float:
    """Ranked Probability Score para 3 categorías ordenadas [local, empate, visit]."""
    cum_p = np.cumsum(probs)
    actual = np.zeros(3)
    actual[outcome_idx] = 1.0
    cum_a = np.cumsum(actual)
    return float(np.sum((cum_p[:-1] - cum_a[:-1]) ** 2) / (len(probs) - 1))


def actual_outcome(goles_local: int, goles_visitante: int) -> int:
    """0=local, 1=empate, 2=visitante."""
    if goles_local > goles_visitante:
        return 0
    if goles_local == goles_visitante:
        return 1
    return 2


def fit_rho(
    train: pd.DataFrame, lam_h: np.ndarray, lam_a: np.ndarray
) -> float:
    """Estima rho por MLE sobre el set de entrenamiento."""

    def neg_ll(rho: float) -> float:
        total = 0.0
        for i in range(len(train)):
            h = int(train["goles_local"].iat[i])
            a = int(train["goles_visitante"].iat[i])
            if h <= 1 and a <= 1:
                tau = dixon_coles_tau(h, a, lam_h[i], lam_a[i], rho)
                if tau > 0:
                    total += np.log(tau)
        return -total

    res = minimize_scalar(neg_ll, bounds=(-0.2, 0.0), method="bounded")
    return float(res.x) if res.success else DEFAULT_RHO


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
@dataclass
class PoissonModel:
    """Poisson GLM bivariado con corrección Dixon-Coles."""

    features: list[str] = field(default_factory=feature_columns)
    rho: float = DEFAULT_RHO
    model_home: sm.GLM = None
    model_away: sm.GLM = None

    def fit(self, train: pd.DataFrame) -> "PoissonModel":
        X = sm.add_constant(train[self.features], has_constant="add")
        self.model_home = sm.GLM(
            train["goles_local"], X, family=sm.families.Poisson()
        ).fit()
        self.model_away = sm.GLM(
            train["goles_visitante"], X, family=sm.families.Poisson()
        ).fit()
        lam_h = self.model_home.predict(X).to_numpy()
        lam_a = self.model_away.predict(X).to_numpy()
        self.rho = fit_rho(train.reset_index(drop=True), lam_h, lam_a)
        logger.info("Poisson ajustado | rho=%.4f", self.rho)
        return self

    def predict_lambdas(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = sm.add_constant(df[self.features], has_constant="add")
        return self.model_home.predict(X).to_numpy(), self.model_away.predict(X).to_numpy()


@dataclass
class XGBoostModel:
    """Dos regresores XGBoost con pérdida Poisson."""

    features: list[str] = field(default_factory=feature_columns)
    rho: float = DEFAULT_RHO
    params: dict = field(default_factory=dict)
    model_home: xgb.XGBRegressor = None
    model_away: xgb.XGBRegressor = None

    def _make(self) -> xgb.XGBRegressor:
        base = dict(
            objective="count:poisson",
            tree_method="hist",
            device=get_xgb_device(),
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
        )
        base.update(self.params)
        return xgb.XGBRegressor(**base)

    def fit(self, train: pd.DataFrame) -> "XGBoostModel":
        X = train[self.features]
        self.model_home = self._make().fit(X, train["goles_local"])
        self.model_away = self._make().fit(X, train["goles_visitante"])
        lam_h = self.model_home.predict(X)
        lam_a = self.model_away.predict(X)
        self.rho = fit_rho(train.reset_index(drop=True), lam_h, lam_a)
        logger.info("XGBoost ajustado | device=%s | rho=%.4f", get_xgb_device(), self.rho)
        return self

    def predict_lambdas(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df[self.features]
        return self.model_home.predict(X), self.model_away.predict(X)


# ---------------------------------------------------------------------------
# Evaluación y walk-forward
# ---------------------------------------------------------------------------
def evaluate(model, test: pd.DataFrame) -> dict[str, float]:
    """Calcula RPS medio, MAE de goles y log-loss de resultado en el test."""
    lam_h, lam_a = model.predict_lambdas(test)
    rps_vals, ll_vals = [], []
    mae_h, mae_a = [], []

    for i in range(len(test)):
        gl = int(test["goles_local"].iat[i])
        gv = int(test["goles_visitante"].iat[i])
        probs = outcome_probs(score_matrix(lam_h[i], lam_a[i], model.rho))
        oc = actual_outcome(gl, gv)
        rps_vals.append(rps(probs, oc))
        ll_vals.append(-np.log(max(probs[oc], 1e-12)))
        mae_h.append(abs(lam_h[i] - gl))
        mae_a.append(abs(lam_a[i] - gv))

    return {
        "rps": float(np.mean(rps_vals)),
        "log_loss": float(np.mean(ll_vals)),
        "mae_goles": float(np.mean(mae_h + mae_a)),
        "n_test": len(test),
    }


def walk_forward(df: pd.DataFrame, model_factory) -> pd.DataFrame:
    """Valida sobre los Mundiales 2014/2018/2022 entrenando solo con el pasado."""
    rows = []
    for year, (start, end) in WC_WINDOWS.items():
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        train = df[df["fecha"] < start_ts]
        test = df[(df["fecha"] >= start_ts) & (df["fecha"] <= end_ts)]
        if test.empty:
            logger.warning("Sin partidos de test para %s; ¿faltan datos del Mundial?", year)
            continue
        model = model_factory().fit(train)
        metrics = evaluate(model, test)
        metrics["mundial"] = year
        rows.append(metrics)
        logger.info(
            "WF %s | RPS=%.4f | logloss=%.4f | MAE=%.3f | n=%d",
            year, metrics["rps"], metrics["log_loss"], metrics["mae_goles"], metrics["n_test"],
        )
    return pd.DataFrame(rows)


def select_best(df_features: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Corre walk-forward para ambos modelos y elige por RPS medio."""
    results = {}
    for name, factory in (("poisson", PoissonModel), ("xgboost", XGBoostModel)):
        logger.info("=== Walk-forward: %s ===", name)
        wf = walk_forward(df_features, factory)
        results[name] = wf
        logger.info("%s | RPS medio = %.4f", name, wf["rps"].mean())

    best = min(results, key=lambda k: results[k]["rps"].mean())
    logger.info("Modelo ganador: %s", best)
    summary = pd.concat(
        [r.assign(modelo=n) for n, r in results.items()], ignore_index=True
    )
    return best, summary


def train_final(df_features: pd.DataFrame, model_name: str):
    """Reentrena el modelo ganador con TODO el histórico y lo serializa."""
    factory = {"poisson": PoissonModel, "xgboost": XGBoostModel}[model_name]
    model = factory().fit(df_features)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{model_name}_final.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Modelo final guardado en %s", path)
    return model


def run(features_path: Path | None = None):
    """Pipeline Fase 3 completo: validación, selección y entrenamiento final."""
    features_path = features_path or (DATA_PROCESSED / "features.csv")
    df = pd.read_csv(features_path, parse_dates=["fecha"])
    best, summary = select_best(df)
    summary.to_csv(DATA_PROCESSED / "validation_results.csv", index=False)
    model = train_final(df, best)
    return model, best, summary


if __name__ == "__main__":
    run()
```

================================================================================
## src/simulation.py
================================================================================

```python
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
```

================================================================================
## src/predict.py
================================================================================

```python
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
```

================================================================================
## src/api.py
================================================================================

```python
"""Fase 5 — API REST (FastAPI) para servir el modelo del Mundial 2026.

Endpoints:
  GET  /                      -> info y health check
  GET  /teams                 -> lista de equipos disponibles
  POST /predict_match         -> probabilidades 1X2 + goles + marcadores
  POST /explain_match         -> SHAP: features que más pesaron
  GET  /simulate_tournament   -> tabla de probabilidades del torneo

Levantar:
    uvicorn src.api:app --reload
o:
    python main.py serve
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import predict as P
from .utils import DATA_PROCESSED, get_logger

logger = get_logger("api")

app = FastAPI(
    title="Mundial 2026 — Modelo Predictivo",
    description="Predicción de partidos y simulación del torneo (XGBoost + Monte Carlo).",
    version="1.0.0",
)


class MatchRequest(BaseModel):
    home_team: str = Field(..., examples=["Mexico"])
    away_team: str = Field(..., examples=["South Africa"])
    neutral: bool = Field(True, description="False si el primer equipo juega de local.")


@app.get("/")
def root() -> dict:
    return {
        "service": "Mundial 2026 Predictor",
        "endpoints": ["/fixture", "/teams", "/predict_match", "/explain_match", "/simulate_tournament"],
        "vista_fixture": "/fixture",
        "docs": "/docs",
    }


@app.get("/fixture", response_class=HTMLResponse)
def fixture_view() -> str:
    """Vista web del fixture de grupos con predicciones y resultados reales."""
    path = DATA_PROCESSED / "fixture_predictions.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Fixture no generado. Corré 'python main.py fixture' primero.",
        )
    df = pd.read_csv(path, dtype=str).fillna("")
    return _render_fixture_html(df)


def _render_fixture_html(df: pd.DataFrame) -> str:
    """Construye una página HTML simple con el fixture agrupado por grupo."""
    def bar(p_local, p_empate, p_visit) -> str:
        l, e, v = (float(p_local) * 100, float(p_empate) * 100, float(p_visit) * 100)
        return (
            f'<div class="bar">'
            f'<span class="l" style="width:{l:.0f}%">{l:.0f}</span>'
            f'<span class="e" style="width:{e:.0f}%">{e:.0f}</span>'
            f'<span class="v" style="width:{v:.0f}%">{v:.0f}</span>'
            f"</div>"
        )

    sections = []
    for group in sorted(df["grupo"].unique()):
        g = df[df["grupo"] == group]
        rows = []
        for _, r in g.iterrows():
            real = ""
            if r["real_local"] != "" and r["real_visitante"] != "":
                hit = "✅" if str(r["acierto_1x2"]) == "1" else "❌"
                real = f'{r["real_local"]}-{r["real_visitante"]} {hit}'
            xg = ""
            if "xg_local" in r and r["xg_local"] != "":
                xg = f"{float(r['xg_local']):.1f}–{float(r['xg_visitante']):.1f}"
            # Resultado esperado en texto (Gana X / Empate)
            res_txt = {"1": f"Gana {r['local']}", "X": "Empate", "2": f"Gana {r['visitante']}"}.get(
                str(r["pred_resultado"]), ""
            )
            rows.append(
                f"<tr><td class='jor'>J{r['jornada']}</td>"
                f"<td class='team'>{r['local']}</td>"
                f"<td class='vs'>{xg}</td>"
                f"<td class='team'>{r['visitante']}</td>"
                f"<td>{bar(r['p_local'], r['p_empate'], r['p_visitante'])}</td>"
                f"<td class='res'>{res_txt}</td>"
                f"<td class='marc'>{r['pred_marcador']}</td>"
                f"<td class='real'>{real}</td></tr>"
            )
        sections.append(
            f"<h2>Grupo {group}</h2><table>"
            f"<tr><th>Jor</th><th>Local</th><th>Goles esp.</th><th>Visitante</th>"
            f"<th>Prob (L/E/V)</th><th>Resultado esperado</th><th>Marcador</th><th>Real</th></tr>"
            + "".join(rows) + "</table>"
        )

    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Fixture Mundial 2026 — Predicciones</title>
<style>
 body{{font-family:system-ui,Arial,sans-serif;margin:24px;background:#0f172a;color:#e2e8f0}}
 h1{{color:#38bdf8}} h2{{color:#fbbf24;margin-top:28px;border-bottom:1px solid #334155;padding-bottom:4px}}
 table{{border-collapse:collapse;width:100%;margin-bottom:8px}}
 th,td{{padding:6px 10px;text-align:center;font-size:14px}}
 th{{color:#94a3b8;font-weight:600;border-bottom:1px solid #334155}}
 tr:nth-child(even){{background:#1e293b}}
 .team{{font-weight:600;min-width:120px}} .vs{{color:#fbbf24;font-weight:700}}
 .jor{{color:#64748b}} .res{{color:#4ade80;font-weight:600}} .marc{{color:#fbbf24;font-weight:700}}
 .bar{{display:flex;height:18px;border-radius:4px;overflow:hidden;min-width:160px;font-size:11px;color:#0f172a}}
 .bar span{{display:flex;align-items:center;justify-content:center}}
 .bar .l{{background:#38bdf8}} .bar .e{{background:#94a3b8}} .bar .v{{background:#f472b6}}
 .real{{font-weight:700;min-width:80px}}
 .note{{color:#64748b;font-size:13px;margin-top:4px}}
</style></head><body>
<h1>🏆 Fixture Mundial 2026 — Predicciones del modelo</h1>
<p class="note">Barras: probabilidad de victoria Local / Empate / Visitante.
Cargá los resultados reales en el CSV y corré <code>python main.py fixture --score</code> para ver los aciertos (✅/❌).</p>
{"".join(sections)}
</body></html>"""


@app.get("/teams")
def teams() -> dict:
    _, state = P.load_artifacts()
    names = P.available_teams(state)
    return {"count": len(names), "teams": names}


@app.post("/predict_match")
def predict_match(req: MatchRequest) -> dict:
    try:
        return P.predict_match(req.home_team, req.away_team, neutral=req.neutral)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/explain_match")
def explain_match(req: MatchRequest) -> dict:
    try:
        prediction = P.predict_match(req.home_team, req.away_team, neutral=req.neutral)
        explanation = P.explain_match(req.home_team, req.away_team, neutral=req.neutral)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"prediction": prediction, "explanation": explanation}


@app.get("/simulate_tournament")
def simulate_tournament() -> dict:
    """Devuelve la tabla de probabilidades ya calculada (Fase 4)."""
    path: Path = DATA_PROCESSED / "tournament_probabilities.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Tabla no generada. Corré 'python main.py simulate' primero.",
        )
    table = pd.read_csv(path)
    return {"n_teams": len(table), "probabilities": table.to_dict(orient="records")}
```

================================================================================
## src/fixture.py
================================================================================

```python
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
```

================================================================================
## tests/smoke_test.py
================================================================================

```python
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
```