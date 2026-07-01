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
- [x] **Frontend web React + Vite** (`frontend/`): 4 pestañas (Ranking, Grupos,
      Monte Carlo, Predictor con SHAP). Endpoints renombrados bajo `/api/*`; un
      único uvicorn sirve API + `frontend/dist`. Build y end-to-end verificados.
- [ ] (Opcional) Bracket oficial de cruces R32; deploy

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
python main.py serve       # Fase 5: API + web React en http://127.0.0.1:8000 (/docs)
python tests/smoke_test.py # verificación end-to-end sin datos reales

# Frontend (una vez): cd frontend && npm install && npm run build
```

## API (Fase 5) — endpoints (prefijo `/api`)
- `GET /api/health` — estado del servicio y artefactos disponibles
- `GET /api/teams` — equipos disponibles
- `GET /api/ranking?top=N` — ranking Elo de selecciones (alimenta la pestaña Ranking)
- `GET /api/groups` — 12 grupos + 72 partidos con predicción 1X2 (lee `fixture_predictions.csv`)
- `POST /api/predict` — body: {home_team, away_team, neutral} -> probs 1X2 + goles + marcadores
- `POST /api/explain` — idem + SHAP (features que más pesaron)
- `GET /api/simulate` — tabla de probabilidades del torneo (lee el CSV de Fase 4)
- `GET /docs` — Swagger UI interactivo (ideal para la demo ante el jurado)

## Frontend web (React + Vite) — `frontend/`
Stack: React 18 + Vite 5 + CSS puro + fetch nativo (sin TypeScript, sin Tailwind).
Un único `uvicorn` sirve la API (`/api/*`) y el frontend compilado (`frontend/dist`).
Reemplaza la antigua vista HTML inline (`/fixture`, ya eliminada de `src/api.py`).

Cuatro pestañas (`frontend/src/components/`):
- `Ranking.jsx` — ranking Elo con barras (`GET /api/ranking`)
- `Groups.jsx` — 12 grupos + barras G/E/P de los 72 partidos (`GET /api/groups`)
- `MonteCarlo.jsx` — probabilidad por ronda y favoritos al título (`GET /api/simulate`)
- `Predictor.jsx` — predice un partido + drivers SHAP (`POST /api/predict` y `/api/explain`)

Build y ejecución:
```
cd frontend && npm install && npm run build && cd ..   # genera frontend/dist
python main.py serve            # un solo proceso: API + web en http://127.0.0.1:8000
# Desarrollo (hot reload, 2 terminales):
python main.py serve --reload   # backend :8000
cd frontend && npm run dev       # Vite :5173 (proxy /api -> :8000)
```
Si `frontend/dist` no existe, la API sigue respondiendo y `/` informa cómo compilar.
