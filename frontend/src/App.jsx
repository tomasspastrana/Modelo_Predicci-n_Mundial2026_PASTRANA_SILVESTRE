import { useEffect, useState } from "react";
import { getHealth } from "./api.js";
import Ranking from "./components/Ranking.jsx";
import Groups from "./components/Groups.jsx";
import MonteCarlo from "./components/MonteCarlo.jsx";
import Predictor from "./components/Predictor.jsx";

const TABS = [
  { id: "ranking", label: "🏆 Ranking Elo", view: Ranking },
  { id: "groups", label: "📋 Grupos y predicción", view: Groups },
  { id: "mc", label: "🎲 Monte Carlo", view: MonteCarlo },
  { id: "predict", label: "🔮 Predictor", view: Predictor },
];

export default function App() {
  const [tab, setTab] = useState("ranking");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  const ActiveView = TABS.find((t) => t.id === tab).view;

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>⚽ Predictor del Mundial 2026</h1>
          <p className="subtitle">
            Sistemas Inteligentes · Elo (eloratings.net) + XGBoost/Poisson +
            Monte Carlo · explicabilidad SHAP
          </p>
        </div>
        <div className="topbar-right">
          {health && (
            <span className="badge" title="Modelo cargado en memoria">
              modelo: {health.model_loaded ? health.model || "ok" : "sin entrenar"}
            </span>
          )}
        </div>
      </header>

      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <main className="content">
        <ActiveView />
      </main>
    </div>
  );
}
