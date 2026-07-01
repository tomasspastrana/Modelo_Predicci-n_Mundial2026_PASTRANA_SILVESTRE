import { useEffect, useMemo, useState } from "react";
import { getRanking } from "../api.js";
import { ProbBar } from "./ProbBar.jsx";

// Vista 1: Ranking Elo (tabla + barras), con slider de top N y buscador.
export default function Ranking() {
  const [topN, setTopN] = useState(15);
  const [search, setSearch] = useState("");
  const [data, setData] = useState([]);
  const [error, setError] = useState(null);

  // Traemos un margen amplio y filtramos en el cliente.
  useEffect(() => {
    getRanking(300).then(setData).catch((e) => setError(e.message));
  }, []);

  const maxElo = data.length ? data[0].elo : 1;
  const minElo = data.length ? data[data.length - 1].elo : 0;

  const view = useMemo(() => {
    if (search.trim()) {
      const q = search.toLowerCase();
      return data.filter((r) => r.team.toLowerCase().includes(q));
    }
    return data.slice(0, topN);
  }, [data, topN, search]);

  if (error) return <p className="error">⚠️ {error}</p>;

  return (
    <section>
      <h2>🏆 Ranking Elo de selecciones</h2>
      <p className="muted">
        Último rating Elo conocido de cada selección (fuente eloratings.net). El
        top debería verse tipo España, Argentina, Francia, Inglaterra, Brasil.
      </p>

      <div className="controls">
        <label>
          Mostrar top: <strong>{topN}</strong>
          <input
            type="range"
            min="5"
            max="50"
            step="5"
            value={topN}
            disabled={!!search.trim()}
            onChange={(e) => setTopN(Number(e.target.value))}
          />
        </label>
        <input
          type="text"
          placeholder="Buscar selección…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      <table className="grid">
        <thead>
          <tr>
            <th style={{ width: "3rem" }}>#</th>
            <th>Selección</th>
            <th style={{ width: "6rem" }}>Elo</th>
            <th style={{ width: "45%" }}>Fuerza relativa</th>
          </tr>
        </thead>
        <tbody>
          {view.map((r) => {
            const norm =
              maxElo > minElo ? (r.elo - minElo) / (maxElo - minElo) : 1;
            return (
              <tr key={r.team}>
                <td>{r.rank}</td>
                <td>{r.team}</td>
                <td>{r.elo}</td>
                <td>
                  <ProbBar value={Math.max(0.02, norm)} color="#7c3aed" />
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
