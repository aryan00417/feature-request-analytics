import { useState } from "react";
import { analyze } from "./api";

// A request whose similarity to every known theme is below this is shown as "New / unlisted".
// Hover over a theme chip to see the similarity value, then tune this number.
const NEW_THEME_SIM = 0.4;

const SAMPLE =
  "I use this app every day and the sound quality is great. Please add a sleep timer that fades the volume out slowly. " +
  "The widget crashes my phone after the latest update. It would be nice to have a way to hide AI generated songs. " +
  "Why can't I sort my podcast episodes by newest first?";

export default function Analyzer() {
  const [text, setText] = useState("");
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const run = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResults(await analyze(text));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const found = results ? results.filter((r) => r.is_request).length : 0;

  return (
    <div>
      <h2>Analyze new feedback</h2>
      <p className="sub">Paste any customer feedback. The model finds the feature requests and matches each to a theme.</p>
      <textarea rows={5} placeholder="Paste reviews, support tickets or survey comments here..." value={text} onChange={(e) => setText(e.target.value)} />
      <div className="actions">
        <button className="btn" onClick={run} disabled={loading || !text.trim()}>
          {loading ? "Analyzing..." : "Analyze"}
        </button>
        <button className="btn ghost" onClick={() => setText(SAMPLE)}>Use sample text</button>
        {loading && <span style={{ color: "var(--muted)", fontSize: 13 }}>The first run loads the AI model and takes a few seconds.</span>}
      </div>

      {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

      {results && (
        <>
          <div className="summary-line">
            {found} of {results.length} sentences {found === 1 ? "is a feature request" : "are feature requests"}
          </div>
          {results.map((r, i) => {
            const isNew = r.is_request && r.similarity !== undefined && r.similarity < NEW_THEME_SIM;
            return (
              <div className="result" key={i}>
                <div className="meta">
                  {r.is_request ? (
                    <span className={isNew ? "chip new" : "chip"} title={`theme similarity ${r.similarity}`}>
                      {isNew ? "New / unlisted request" : r.theme}
                    </span>
                  ) : (
                    <span className="chip no">Not a request</span>
                  )}
                  <div className="bar" title={`${Math.round(r.p_request * 100)}% confidence`}>
                    <div style={{ width: `${r.p_request * 100}%` }} />
                  </div>
                </div>
                <div className="text">{r.sentence}</div>
              </div>
            );
          })}
        </>
      )}
    </div>
  );
}