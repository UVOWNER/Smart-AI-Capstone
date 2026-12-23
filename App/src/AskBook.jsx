import { useEffect, useState } from "react";
import { API } from "./api";
import MathText from "./MathText";

const SAMPLE_QUESTIONS = [
  { lang: "en", q: "State Newton's second law of motion and write its vector equation." },
  { lang: "ar", q: "ما هي معادلة طاقة الحركة وكيف تحسب؟" },
  { lang: "en", q: "How does a buffer solution resist changes in pH?" },
  { lang: "en", q: "Who won the 2022 FIFA World Cup?" }, // Out-of-scope demo!
];

export default function AskBook({ active, incoming }) {
  const [question, setQuestion] = useState("");
  const [lang, setLang] = useState("en");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState("");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    if (!active) return;
    fetch(`${API}/api/rag/health`)
      .then(r => r.json())
      .then(setHealth)
      .catch(() => setHealth({ ok: false, rag_loaded: false }));
  }, [active]);

  const runAsk = async (qText, qLang) => {
    if (!qText.trim() || busy) return;
    setBusy(true);
    setErr("");
    setRes(null);
    try {
      const r = await fetch(`${API}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: qText.trim(), lang: qLang }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || d.error || `Error ${r.status}`);
      setRes(d);
    } catch (e2) {
      setErr(e2.message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (incoming?.text && incoming?.stamp) {
      setQuestion(incoming.text);
      const nextLang = incoming.lang === "ar" ? "ar" : "en";
      setLang(nextLang);
      runAsk(incoming.text, nextLang);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incoming?.stamp]);

  return (
    <div>
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">Ask the Textbook — Hybrid STEM Tutor</h2>
            <p className="card-sub">
              Answers strictly from your indexed STEM textbooks &amp; Learning Outcomes with Dense + BM25 + Neural Cross-Encoder reranking and inline page citations.
            </p>
          </div>
          {health && (
            <span className={`badge ${health.rag_loaded ? "badge-ok" : "badge-warn"}`}>
              {health.rag_loaded
                ? `${health.num_chunks.toLocaleString()} chunks • ${(health.books || []).length} books`
                : "Index offline"}
            </span>
          )}
        </div>

        {/* Quick Demo Chips (including Out-of-Scope abstention test) */}
        <div className="row-wrap" style={{ marginBottom: 12 }}>
          <span style={{ fontSize: 12, color: "var(--text-muted)", fontWeight: 600 }}>Try:</span>
          {SAMPLE_QUESTIONS.map((s, idx) => (
            <button
              key={idx}
              type="button"
              className="chip-btn"
              onClick={() => { setLang(s.lang); setQuestion(s.q); runAsk(s.q, s.lang); }}
            >
              {s.q}
            </button>
          ))}
        </div>

        <form onSubmit={e => { e.preventDefault(); runAsk(question, lang); }}>
          <div className="row-between" style={{ marginBottom: 8 }}>
            <label className="field-label" style={{ margin: 0 }}>Your STEM Question</label>
            <select className="select-compact" value={lang} onChange={e => setLang(e.target.value)}>
              <option value="en">Answer in English</option>
              <option value="ar">الإجابة بالعربية (Cross-Lingual)</option>
            </select>
          </div>
          <textarea
            className="textarea"
            rows={3}
            dir={lang === "ar" ? "auto" : "ltr"}
            placeholder={lang === "ar" ? "اكتب سؤالك في الفيزياء أو الكيمياء أو الرياضيات أو الميكانيكا..." : "Ask any Physics, Chemistry, Calculus, or Mechanics question..."}
            value={question}
            onChange={e => setQuestion(e.target.value)}
          />
          <div className="mt-8">
            <button className="btn btn-emerald" type="submit" disabled={busy || !question.trim()}>
              {busy ? "Searching 44,634 textbook passages..." : "Ask Textbook"}
            </button>
          </div>
        </form>

        {err && <div className="alert alert-err">{err}</div>}
      </div>

      {res && (
        <div className="card">
          <div className="row-between" style={{ marginBottom: 10 }}>
            <span className={`badge ${res.abstained ? "badge-warn" : "badge-ok"}`}>
              {res.abstained ? "Out-of-Scope — Safely Abstained (Zero Hallucination)" : "Grounded in STEM Textbooks ✓"}
            </span>
            <span className="badge badge-info">
              {Math.round(res.latency_ms)} ms{res.from_cache ? " (cached)" : ""}
            </span>
          </div>

          <div
            dir={lang === "ar" ? "rtl" : "ltr"}
            style={{ lineHeight: 1.78, fontSize: 15.5, color: "var(--text-strong)" }}
          >
            <MathText text={res.answer} />
          </div>

          {res.sources?.length > 0 && (
            <div style={{ marginTop: 16, borderTop: "1px solid var(--border)", paddingTop: 12 }}>
              <div style={{ fontWeight: 700, fontSize: 13.5, color: "var(--text-strong)", marginBottom: 8 }}>
                Verified Textbook Citations ({res.sources.length})
              </div>
              <div style={{ display: "grid", gap: 8 }}>
                {res.sources.map(s => (
                  <div key={s.ref} style={{ padding: "10px 12px", borderRadius: 10, background: "var(--surface-alt)", border: "1px solid var(--border)" }}>
                    <div className="row-between">
                      <b style={{ color: "var(--text-strong)", fontSize: 13.5 }}>[{s.ref}] {s.book} — p. {s.page}</b>
                      <span style={{ fontSize: 11.5, color: "var(--text-muted)", fontFamily: "var(--mono)" }}>
                        dense {s.dense_score} • bm25 {s.bm25_score}{s.rerank_score != null ? ` • rerank ${s.rerank_score}` : ""}
                      </span>
                    </div>
                    <div style={{ fontSize: 12.5, color: "var(--text-muted)", marginTop: 4 }}>{s.snippet}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
