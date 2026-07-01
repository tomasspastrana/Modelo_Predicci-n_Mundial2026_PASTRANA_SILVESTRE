import { useEffect, useMemo, useState } from "react";
import { getSimulate } from "../api.js";
import { ProbBar } from "./ProbBar.jsx";

// Columnas de fase de tournament_probabilities.csv (acumulativas).
const PHASES = [
  { key: "p_octavos", label: "Octavos", color: "#2563eb" },
  { key: "p_cuartos", label: "Cuartos", color: "#0891b2" },
  { key: "p_semis", label: "Semis", color: "#7c3aed" },
  { key: "p_final", label: "Final", color: "#db2777" },
  { key: "p_campeon", label: "Campeón", color: "#d97706" },
];

// Vista 3: simulación Monte Carlo (probabilidad de alcanzar cada ronda).
export default function MonteCarlo() {
  const [data, setData] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    getSimulate().then(setData).catch((e) => setError(e.message));
  }, []);

  const ranked = useMemo(
    () => [...data].sort((a, b) => b.p_campeon - a.p_campeon),
    [data]
  );
  const topChamp = ranked.slice(0, 12);

  if (error) return <p className="error">⚠️ {error}</p>;
  if (!data.length) return <p className="muted">Cargando simulación…</p>;

  return (
    <section>
      <h2>🎲 Simulación Monte Carlo del torneo</h2>
      <p className="muted">
        Probabilidad de cada selección de alcanzar cada ronda, estimada simulando
        el torneo miles de veces (avanzan los 2 primeros de cada grupo + los 8
        mejores terceros; bracket sembrado por Elo). Tabla precalculada con
        semilla fija 42.
      </p>

      <div className="two-col">
        <div>
          <table className="grid">
            <thead>
              <tr>
                <th>Selección</th>
                {PHASES.map((p) => (
                  <th key={p.key} style={{ width: "15%" }}>
                    {p.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ranked.map((r) => (
                <tr key={r.equipo}>
                  <td>{r.equipo}</td>
                  {PHASES.map((p) => (
                    <td key={p.key}>
                      <ProbBar value={r[p.key]} color={p.color} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div>
          <h3>Favoritos al título</h3>
          <table className="grid">
            <tbody>
              {topChamp.map((r) => (
                <tr key={r.equipo}>
                  <td style={{ width: "8rem" }}>{r.equipo}</td>
                  <td>
                    <ProbBar value={r.p_campeon} color="#d97706" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            Probabilidad de ser campeón · cruces simétricos en cancha neutral.
          </p>
        </div>
      </div>
    </section>
  );
}
