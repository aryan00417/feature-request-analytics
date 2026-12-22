import { useState } from "react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";
import { analyzeCsv } from "./api";

const SHOW_ROWS = 50;

function themeOf(r) {
  return r.new_theme ? "New / unlisted request" : r.theme;
}

function toCsv(items) {
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const header = ["review_number", "request", "theme", "confidence"];
  const rows = items.map((r) => [r.review, r.sentence, themeOf(r), r.p_request]);
  return "\uFEFF" + [header, ...rows].map((row) => row.map(esc).join(",")).join("\r\n");
}

function download(items, name) {
  const blob = new Blob([toCsv(items)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export default function BulkAnalyzer() {
  const [fileName, setFileName] = useState("");
  const [csvText, setCsvText] = useState("");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const run = async (text, col) => {
    setLoading(true);
    setError(null);
    try {
      setData(await analyzeCsv(text, col));
    } catch (e) {
      setError(e.message);
      setData(null);
    } finally {
      setLoading(false);
    }
  };

  const onFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setFileName(file.name);
    setCsvText(text);
    setData(null);
    e.target.value = "";
    run(text, null);
  };

  return (
    <div>
      <h2>Bulk analysis: upload a CSV</h2>
      <p className="sub">
        Upload a CSV of reviews, tickets or survey answers. The app finds every feature request and its theme, and you
        can download the results.
      </p>

      <div className="drop">
        <div>{fileName ? `Selected: ${fileName}` : "Choose a .csv file with a header row (up to 2,000 rows are analyzed)"}</div>
        <input type="file" accept=".csv,text/csv" onChange={onFile} disabled={loading} />
      </div>

      {loading && (
        <p className="sub" style={{ marginTop: 12 }}>
          Analyzing... this takes about a minute per 2,000 reviews, and the first run also loads the AI model.
        </p>
      )}
      {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

      {data && (
        <>
          <div className="kpis">
            <div className="kpi"><b>{data.reviews.toLocaleString()}</b><span>rows analyzed</span></div>
            <div className="kpi"><b>{data.sentences.toLocaleString()}</b><span>sentences</span></div>
            <div className="kpi"><b>{data.requests.toLocaleString()}</b><span>feature requests</span></div>
            <div className="kpi">
              <b>{data.sentences ? ((100 * data.requests) / data.sentences).toFixed(1) : 0}%</b>
              <span>of sentences</span>
            </div>
          </div>

          <div className="actions" style={{ marginTop: 0 }}>
            <label style={{ fontSize: 13, color: "var(--muted)" }}>
              Text column:{" "}
              <select value={data.column} onChange={(e) => run(csvText, e.target.value)} disabled={loading}>
                {data.columns.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
            <button
              className="btn"
              disabled={data.items.length === 0}
              onClick={() => download(data.items, "feature_requests.csv")}
            >
              Download results (CSV)
            </button>
          </div>
          {data.truncated && (
            <p className="sub" style={{ marginTop: 10 }}>Only the first 2,000 rows were analyzed.</p>
          )}

          {data.requests === 0 ? (
            <p className="sub" style={{ marginTop: 14 }}>No feature requests were found in this file.</p>
          ) : (
            <>
              <h2 style={{ marginTop: 20 }}>Themes in this file</h2>
              <ResponsiveContainer width="100%" height={Math.max(120, data.themes.length * 34)}>
                <BarChart data={data.themes} layout="vertical" margin={{ left: 10, right: 20 }}>
                  <CartesianGrid horizontal={false} stroke="var(--border)" />
                  <XAxis type="number" allowDecimals={false} tick={{ fill: "var(--muted)", fontSize: 12 }} />
                  <YAxis type="category" dataKey="theme" width={210} tick={{ fill: "var(--text)", fontSize: 12 }} />
                  <Tooltip
                    cursor={{ fill: "var(--accent-soft)" }}
                    contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, color: "var(--text)" }}
                    formatter={(v) => [v, "Requests"]}
                  />
                  <Bar dataKey="count" fill="var(--accent)" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>

              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Request</th>
                    <th>Theme</th>
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.slice(0, SHOW_ROWS).map((r, i) => (
                    <tr key={i}>
                      <td>{r.review}</td>
                      <td>{r.sentence}</td>
                      <td>
                        <span className={r.new_theme ? "chip new" : "chip"} title={`theme similarity ${r.similarity}`}>
                          {themeOf(r)}
                        </span>
                      </td>
                      <td>
                        <div className="bar" title={`${Math.round(r.p_request * 100)}%`}>
                          <div style={{ width: `${r.p_request * 100}%` }} />
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {data.items.length > SHOW_ROWS && (
                <p className="sub" style={{ marginTop: 10 }}>
                  Showing the {SHOW_ROWS} most confident of {data.items.length}. Download the CSV for all of them.
                </p>
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}