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
