// Helpers para hablar con el backend FastAPI (endpoints /api/*).

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `Error ${res.status} en ${url}`);
  }
  return res.json();
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `Error ${res.status} en ${url}`);
  }
  return res.json();
}

export const getHealth = () => getJSON("/api/health");
export const getTeams = () => getJSON("/api/teams");
export const getRanking = (top = 20) => getJSON(`/api/ranking?top=${top}`);
export const getGroups = () => getJSON("/api/groups");
export const getSimulate = () => getJSON("/api/simulate");

export const predictMatch = (home_team, away_team, neutral = true) =>
  postJSON("/api/predict", { home_team, away_team, neutral });

export const explainMatch = (home_team, away_team, neutral = true) =>
  postJSON("/api/explain", { home_team, away_team, neutral });
