import { useEffect, useMemo, useState } from "react";
import { getGroups } from "../api.js";
import { TriBar } from "./ProbBar.jsx";

// Una fila de partido: jornada, equipos y barra de probabilidad G/E/P.
function MatchCard({ m }) {
  const winner =
    m.p_home_win >= m.p_draw && m.p_home_win >= m.p_away_win
      ? "home"
      : m.p_away_win >= m.p_draw
      ? "away"
      : "draw";
  return (
    <div className={`match ${m.played ? "played" : ""}`}>
      <div className="match-date">
        {m.jornada ? `Jornada ${m.jornada}` : ""}
        {m.played && <span className="score-badge">{m.score}</span>}
        {!m.played && m.pred_marcador && (
          <span className="muted">pronóstico {m.pred_marcador}</span>
        )}
      </div>
      <div className="match-body">
        <span className={`team home ${winner === "home" ? "fav" : ""}`}>
          {m.home_team}
        </span>
        <div className="bar-wrap">
          <TriBar home={m.p_home_win} draw={m.p_draw} away={m.p_away_win} />
        </div>
        <span className={`team away ${winner === "away" ? "fav" : ""}`}>
          {m.away_team}
        </span>
      </div>
    </div>
  );
}

// Vista 2: los 12 grupos y la predicción G/E/P de los 72 partidos.
export default function Groups() {
  const [data, setData] = useState(null);
  const [sel, setSel] = useState("Todos");
  const [error, setError] = useState(null);

  useEffect(() => {
    getGroups().then(setData).catch((e) => setError(e.message));
  }, []);

  const labels = useMemo(() => (data ? Object.keys(data.groups) : []), [data]);

  if (error) return <p className="error">⚠️ {error}</p>;
  if (!data) return <p className="muted">Cargando grupos…</p>;

  const chosen = sel === "Todos" ? labels : [sel];

  return (
    <section>
      <h2>📋 Grupos y predicción de los 72 partidos</h2>
      <p className="muted">
        Sorteo oficial del Mundial 2026 (12 grupos de 4). Cada barra muestra
        Gana / Empata / Pierde desde la perspectiva del local; los anfitriones
        (México, EE. UU., Canadá) juegan de local en su grupo.
      </p>

      <div className="controls">
        <label>
          Grupo:
          <select value={sel} onChange={(e) => setSel(e.target.value)}>
            <option value="Todos">Todos</option>
            {labels.map((g) => (
              <option key={g} value={g}>
                Grupo {g}
              </option>
            ))}
          </select>
        </label>
        <span className="legend">
          <i style={{ background: "#16a34a" }} /> Gana local
          <i style={{ background: "#9ca3af" }} /> Empate
          <i style={{ background: "#dc2626" }} /> Gana visitante
        </span>
      </div>

      <div className="groups-wrap">
        {chosen.map((g) => (
          <div key={g} className="group-card">
            <div className="group-head">
              <h3>Grupo {g}</h3>
              <span className="muted small">{data.groups[g].join(" · ")}</span>
            </div>
            {data.matches
              .filter((m) => m.group === g)
              .map((m, i) => (
                <MatchCard key={i} m={m} />
              ))}
          </div>
        ))}
      </div>
    </section>
  );
}
