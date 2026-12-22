const BASE = "http://localhost:8000/api";

async function get(path, params = {}) {
  const url = new URL(BASE + path);
  Object.entries(params).forEach(([k, v]) => {
    if (v !== null && v !== undefined && v !== "") url.searchParams.set(k, v);
  });
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${path} failed (${res.status})`);
  return res.json();
}

export const getSummary = () => get("/summary");
export const getThemes = () => get("/themes");
export const getBreakdown = () => get("/breakdown");
export const getTrend = (themeId) => get("/trend", { theme_id: themeId });
export const getRequests = (params) => get("/requests", params);

export async function analyze(text) {
  const res = await fetch(`${BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(`analyze failed (${res.status})`);
  return (await res.json()).results;
}
export async function analyzeCsv(csv, column = null) {
  const res = await fetch(`${BASE}/analyze_csv`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv, column }),
  });
  if (!res.ok) {
    let msg = `Upload failed (${res.status})`;
    try {
      msg = (await res.json()).detail || msg;
    } catch {
      /* keep default message */
    }
    throw new Error(msg);
  }
  return res.json();
}