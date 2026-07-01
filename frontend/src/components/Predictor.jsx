import { useEffect, useMemo, useState } from "react";
import { getTeams, explainMatch } from "../api.js";
import { ProbBar, TriBar } from "./ProbBar.jsx";

// Barra SHAP centrada: verde a la derecha (empuja goles arriba), rojo a la izq.
function ShapRow({ d, maxAbs }) {
  const frac = maxAbs > 0 ? Math.abs(d.shap) / maxAbs : 0;
  const pos = d.shap >= 0;
  return (
    <div className="shap-row">
      <span title={`valor: ${d.value}`}>{d.feature}</span>
      <div className="shap-track">
        <div className="shap-mid" />
        <div
          className={`shap-fill ${pos ? "pos" : "neg"}`}
          style={{ width: `${frac * 50}%` }}
        />
      </div>
      <span className="muted">{d.shap > 0 ? "+" : ""}{d.shap.toFixed(3)}</span>
    </div>
  );
}

function ShapBlock({ title, drivers }) {
  const maxAbs = Math.max(...drivers.map((d) => Math.abs(d.shap)), 1e-9);
  return (
    <div>
      <h4 style={{ margin: "0.4rem 0" }}>{title}</h4>
      {drivers.map((d) => (
        <ShapRow key={d.feature} d={d} maxAbs={maxAbs} />
      ))}
    </div>
  );
}

// Vista 4: predicción de un partido individual + explicabilidad SHAP.
export default function Predictor() {
  const [teams, setTeams] = useState([]);
  const [home, setHome] = useState("Spain");
  const [away, setAway] = useState("Argentina");
  const [neutral, setNeutral] = useState(true);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getTeams()
      .then((d) => setTeams(d.teams))
      .catch((e) => setError(e.message));
  }, []);

  const run = () => {
    if (home === away) {
      setError("Elegí dos selecciones distintas.");
      return;
    }
    setLoading(true);
    setError(null);
    explainMatch(home, away, neutral)
      .then(setResult)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  const pred = result?.prediction;
  const exp = result?.explanation;
  const topScores = useMemo(() => pred?.top_scorelines ?? [], [pred]);

  return (
    <section>
      <h2>🔮 Predictor de partido</h2>
      <p className="muted">
        Elegí dos selecciones y el modelo estima goles esperados, probabilidades
        1X2 y los marcadores más probables. Con XGBoost se muestran además las
        features que más pesaron (SHAP).
      </p>

      <div className="predict-form">
        <label>
          Local
          <select value={home} onChange={(e) => setHome(e.target.value)}>
            {teams.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </label>
        <span className="vs">vs</span>
        <label>
          Visitante
          <select value={away} onChange={(e) => setAway(e.target.value)}>
            {teams.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </label>
        <label style={{ flexDirection: "row", alignItems: "center", gap: "0.4rem" }}>
          <input
            type="checkbox"
            checked={neutral}
            onChange={(e) => setNeutral(e.target.checked)}
          />
          Cancha neutral
        </label>
        <button className="btn" onClick={run} disabled={loading || !teams.length}>
          {loading ? "Calculando…" : "▶ Predecir"}
        </button>
      </div>

      {error && <p className="error">⚠️ {error}</p>}

      {pred && (
        <div className="predict-result">
          <div className="scoreline-head">
            <span className="team-name">{pred.home_team}</span>
            <span className="xg">
              {pred.expected_goals.home} – {pred.expected_goals.away}
            </span>
            <span className="team-name">{pred.away_team}</span>
          </div>

          <div className="bar-wrap" style={{ maxWidth: 520, margin: "0 auto" }}>
            <TriBar
              home={pred.probabilities.home_win}
              draw={pred.probabilities.draw}
              away={pred.probabilities.away_win}
            />
          </div>
          <p className="muted small" style={{ textAlign: "center" }}>
            Elo {pred.elo_home} vs {pred.elo_away} · goles esperados (λ) del modelo
          </p>

          <h4>Marcadores más probables</h4>
          <div className="chips">
            {topScores.map((s, i) => (
              <span key={i} className="chip">
                {s.home}-{s.away} <strong>{(s.prob * 100).toFixed(1)}%</strong>
              </span>
            ))}
          </div>

          <h3 style={{ marginTop: "1.4rem" }}>¿Por qué? (SHAP)</h3>
          {exp?.available ? (
            <div className="two-col">
              <ShapBlock
                title={`Goles de ${pred.home_team}`}
                drivers={exp.home_goals_drivers}
              />
              <ShapBlock
                title={`Goles de ${pred.away_team}`}
                drivers={exp.away_goals_drivers}
              />
            </div>
          ) : (
            <p className="muted">
              {exp?.reason || "Explicabilidad SHAP no disponible para este modelo."}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
