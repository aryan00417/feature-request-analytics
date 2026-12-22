import { useEffect, useMemo, useState } from "react";
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell,
  LineChart, Line, CartesianGrid, PieChart, Pie, Legend,
} from "recharts";
import { getSummary, getThemes, getBreakdown, getTrend } from "./api";
import Analyzer from "./Analyzer";
import RequestsTable from "./RequestsTable";
import BulkAnalyzer from "./BulkAnalyzer";

const PIE_COLORS = {
  feature_request: "#5b5bd6",
  bug_report: "#e5484d",
  complaint: "#f5a524",
  praise: "#30a46c",
  other: "#8b93a7",
};
const PIE_LABELS = {
  feature_request: "Feature requests",
  bug_report: "Bug reports",
  complaint: "Complaints",
  praise: "Praise",
  other: "Other",
};

const tooltipStyle = {
  background: "var(--card)",
  border: "1px solid var(--border)",
  borderRadius: 8,
  color: "var(--text)",
};
const axisTick = { fill: "var(--muted)", fontSize: 12 };

function StatCard({ label, value, hint }) {
  return (
    <div className="card span-3">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export default function App() {
  const [summary, setSummary] = useState(null);
  const [themes, setThemes] = useState([]);
  const [breakdown, setBreakdown] = useState([]);
  const [trend, setTrend] = useState([]);
  const [selected, setSelected] = useState(null);
  const [mode, setMode] = useState("count");
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([getSummary(), getThemes(), getBreakdown()])
      .then(([s, t, b]) => {
        setSummary(s);
        setThemes(t);
        setBreakdown(b);
      })
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    getTrend(selected)
      .then(setTrend)
      .catch((e) => setError(e.message));
  }, [selected]);

  const selectedTheme = themes.find((t) => t.theme_id === selected) || null;

  const trendData = useMemo(
    () =>
      trend.map((t) => ({
        month: t.month,
        value:
          mode === "count"
            ? t.requests
            : Number(((100 * t.requests) / Math.max(t.total_sentences, 1)).toFixed(2)),
      })),
    [trend, mode]
  );

  const pieData = breakdown.map((b) => ({ ...b, name: PIE_LABELS[b.category] || b.category }));

  const toggle = (d) => {
    const id = d?.payload?.theme_id ?? d?.theme_id;
    if (id === undefined) return;
    setSelected((prev) => (prev === id ? null : id));
  };

  if (error) {
    return (
      <div className="container">
        <div className="error">
          Could not load data: {error}. Is the backend running? Start it with{" "}
          <code>uvicorn backend.main:app --reload --port 8000</code> in the project folder.
        </div>
      </div>
    );
  }
  if (!summary) return <div className="container">Loading...</div>;

  return (
    <div className="container">
      <div className="header">
        <h1>Customer Feature Request Dashboard</h1>
        <p>
          {summary.total_sentences.toLocaleString()} sentences from Spotify app reviews
          {summary.date_from ? ` (${summary.date_from} to ${summary.date_to})` : ""}. Click a bar to focus on one theme.
        </p>
      </div>

      <div className="grid">
        <StatCard label="Sentences analyzed" value={summary.total_sentences.toLocaleString()} />
        <StatCard
          label="Feature requests found"
          value={summary.total_requests.toLocaleString()}
          hint={`${(summary.request_share * 100).toFixed(1)}% of all sentences`}
        />
        <StatCard label="Themes" value={summary.n_themes} hint="groups of similar requests" />
        <StatCard label="Confidence cut-off" value={summary.threshold} hint="higher = fewer, cleaner results" />

        <div className="card span-7">
          <h2>Most requested features</h2>
          <p className="sub">Number of detected requests per theme</p>
          <ResponsiveContainer width="100%" height={Math.max(320, themes.length * 36)}>
            <BarChart data={themes} layout="vertical" margin={{ left: 10, right: 20 }}>
              <CartesianGrid horizontal={false} stroke="var(--border)" />
              <XAxis type="number" tick={axisTick} />
              <YAxis type="category" dataKey="theme" width={210} tick={{ fill: "var(--text)", fontSize: 12 }} />
              <Tooltip cursor={{ fill: "var(--accent-soft)" }} contentStyle={tooltipStyle} formatter={(v) => [v, "Requests"]} />
              <Bar dataKey="count" radius={[0, 6, 6, 0]} onClick={toggle} cursor="pointer">
                {themes.map((t) => (
                  <Cell
                    key={t.theme_id}
                    fill={selected === null || selected === t.theme_id ? "var(--accent)" : "var(--accent-faded)"}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card span-5">
          <h2>Feedback breakdown</h2>
          <p className="sub">Approximate split of all sentences</p>
          <ResponsiveContainer width="100%" height={300}>
            <PieChart>
              <Pie data={pieData} dataKey="count" nameKey="name" innerRadius={60} outerRadius={95} paddingAngle={2}>
                {pieData.map((d) => (
                  <Cell key={d.category} fill={PIE_COLORS[d.category] || "#999"} />
                ))}
              </Pie>
              <Tooltip contentStyle={tooltipStyle} />
              <Legend formatter={(v) => <span style={{ color: "var(--text)" }}>{v}</span>} />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="card span-12">
          <div className="toolbar">
            <div>
              <h2>Requests over time{selectedTheme ? `: ${selectedTheme.theme}` : ""}</h2>
              <p className="sub">By month of the review</p>
            </div>
            <div className="seg">
              <button className={mode === "count" ? "on" : ""} onClick={() => setMode("count")}>Count</button>
              <button className={mode === "share" ? "on" : ""} onClick={() => setMode("share")}>% of feedback</button>
            </div>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={trendData} margin={{ left: 0, right: 16, top: 8 }}>
              <CartesianGrid vertical={false} stroke="var(--border)" />
              <XAxis dataKey="month" tick={axisTick} />
              <YAxis tick={axisTick} unit={mode === "share" ? "%" : ""} />
              <Tooltip contentStyle={tooltipStyle} />
              <Line
                type="monotone"
                dataKey="value"
                name={mode === "count" ? "Requests" : "Share of feedback (%)"}
                stroke="var(--accent)"
                strokeWidth={2.5}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {selectedTheme && (
          <div className="card span-12">
            <div className="filter-banner">
              <div>
                <strong>Focused on: {selectedTheme.theme}</strong> ({selectedTheme.count} requests)
                <ul className="examples">
                  {selectedTheme.examples.map((e, i) => (
                    <li key={i}>{e}</li>
                  ))}
                </ul>
              </div>
              <button onClick={() => setSelected(null)}>Clear filter</button>
            </div>
          </div>
        )}

        <div className="card span-12">
          <RequestsTable themeId={selected} themeName={selectedTheme?.theme} />
        </div>

        <div className="card span-12">
          <Analyzer />
        </div>
         <div className="card span-12">
          <BulkAnalyzer />
        </div>
      </div>

      <p className="note">
        Method: sentences are split from reviews, embedded with a sentence-transformer model, and classified as
        feature requests by a logistic-regression model trained on a hand-labeled sample. Requests are grouped
        into themes with KMeans clustering. The feedback breakdown is approximate (non-request categories come from
        keyword rules).
      </p>
    </div>
  );
}