// Barras de probabilidad reutilizables.

// Barra simple 0-100% con etiqueta de porcentaje.
export function ProbBar({ value, color = "#2563eb" }) {
  const pct = Math.round(value * 1000) / 10;
  return (
    <div className="probbar">
      <div
        className="probbar-fill"
        style={{ width: `${value * 100}%`, background: color }}
      />
      <span className="probbar-label">{pct}%</span>
    </div>
  );
}

// Barra apilada de tres segmentos: Gana / Empata / Pierde (local).
export function TriBar({ home, draw, away }) {
  const seg = (v, color, title) => (
    <div
      className="tribar-seg"
      style={{ width: `${v * 100}%`, background: color }}
      title={`${title}: ${(v * 100).toFixed(1)}%`}
    >
      {v > 0.12 ? `${Math.round(v * 100)}%` : ""}
    </div>
  );
  return (
    <div className="tribar">
      {seg(home, "#16a34a", "Gana local")}
      {seg(draw, "#9ca3af", "Empate")}
      {seg(away, "#dc2626", "Gana visitante")}
    </div>
  );
}
