import { useEffect, useState } from "react";
import { getRequests } from "./api";

const PAGE = 12;

export default function RequestsTable({ themeId, themeName }) {
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const [data, setData] = useState({ total: 0, items: [] });
  const [error, setError] = useState(null);

  useEffect(() => {
    setPage(0);
  }, [themeId, q]);

  useEffect(() => {
    const t = setTimeout(() => {
      getRequests({ theme_id: themeId, q, limit: PAGE, offset: page * PAGE })
        .then((d) => {
          setData(d);
          setError(null);
        })
        .catch((e) => setError(e.message));
    }, 250);
    return () => clearTimeout(t);
  }, [themeId, q, page]);

  const pages = Math.max(1, Math.ceil(data.total / PAGE));

  return (
    <div>
      <div className="toolbar">
        <div>
          <h2>Detected requests</h2>
          <p className="sub">
            {data.total.toLocaleString()} sentences{themeName ? ` in "${themeName}"` : ""}, most confident first
          </p>
        </div>
        <div style={{ minWidth: 240 }}>
          <input type="text" placeholder="Search requests (e.g. widget, offline)..." value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
      </div>

      {error && <div className="error">{error}</div>}

      <table>
        <thead>
          <tr>
            <th>Request</th>
            <th>Theme</th>
            <th>Date</th>
            <th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {data.items.map((r) => (
            <tr key={r.row_id}>
              <td>{r.sentence}</td>
              <td><span className="chip">{r.theme}</span></td>
              <td style={{ whiteSpace: "nowrap" }}>{r.date || "-"}</td>
              <td>
                <div className="bar" title={`${Math.round(r.p_request * 100)}%`}>
                  <div style={{ width: `${r.p_request * 100}%` }} />
                </div>
              </td>
            </tr>
          ))}
          {data.items.length === 0 && (
            <tr><td colSpan={4} style={{ color: "var(--muted)" }}>No requests match.</td></tr>
          )}
        </tbody>
      </table>

      <div className="pager">
        <span>Page {page + 1} of {pages}</span>
        <span>
          <button disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</button>
          <button disabled={page + 1 >= pages} onClick={() => setPage((p) => p + 1)}>Next</button>
        </span>
      </div>
    </div>
  );
}