import { useEffect, useState } from "react";
import { API } from "./api";
import MathText from "./MathText";

const SAMPLE_QUESTIONS = [
  { lang: "en", q: "State Newton's second law of motion and write its vector equation." },
  { lang: "ar", q: "ما طاقة حركة جسم كتلته ٢ كجم يتحرك بسرعة ٣ م/ث؟" },
  { lang: "en", q: "How does a buffer solution resist changes in pH?" },
  { lang: "en", q: "How do guard cells control the opening and closing of stomata?" },
  { lang: "en", q: "Who won the 2022 FIFA World Cup?" }, // Out-of-scope demo!
];

export default function AskBook({ active, incoming }) {
  const [question, setQuestion] = useState("");
  const [lang, setLang] = useState("en");
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState(null);
  const [copied, setCopied] = useState(false);
  const [err, setErr] = useState("");
  const [health, setHealth] = useState(null);

  useEffect(() => {
    if (!active) return;
    const controller=new AbortController();
    const refresh=()=>fetch(`${API}/api/rag/health`,{signal:controller.signal})
      .then(r => r.json())
      .then(setHealth)
      .catch(() => {if(!controller.signal.aborted)setHealth({ ok: false, rag_loaded: false });});
    refresh();const id=setInterval(refresh,6000);
    return ()=>{clearInterval(id);controller.abort();};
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
            <h2 className="card-title">Ask the Textbook</h2>
            <p className="card-sub">
              Local textbook search with numbered excerpts. Check the highlighted reference numbers against each claim.
            </p>
          </div>
          {health && (
            <span className={`badge ${health.search_ready ? "badge-ok" : "badge-warn"}`}>
              {health.rag_loaded
                ? (health.search_ready ? `${health.num_chunks.toLocaleString()} passages • ${(health.books || []).length} sources` : 'Search warming up…')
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
              disabled={busy} onClick={() => { setLang(s.lang); setQuestion(s.q); runAsk(s.q, s.lang); }}
            >
              {s.q}
            </button>
          ))}
        </div>

        <form onSubmit={e => { e.preventDefault(); runAsk(question, lang); }}>
          <div className="row-between" style={{ marginBottom: 8 }}>
            <label className="field-label" style={{ margin: 0 }}>Your STEM Question</label>
            <select className="select-compact" disabled={busy} value={lang} onChange={e => {setRes(null);setLang(e.target.value);}}>
              <option value="en">Answer in English</option>
              <option value="ar">الإجابة بالعربية (Cross-Lingual)</option>
            </select>
          </div>
          <textarea
            className="textarea"
            rows={3}
            dir={lang === "ar" ? "auto" : "ltr"}
            placeholder={lang === "ar" ? "اكتب سؤالك في الأحياء أو الفيزياء أو الكيمياء أو الرياضيات أو الميكانيكا..." : "Ask a biology, physics, chemistry, calculus or mechanics question…"}
            value={question}
            disabled={busy} onChange={e => {setRes(null);setQuestion(e.target.value);}}
          />
          <div className="mt-8">
            <button className="btn btn-emerald" type="submit" disabled={busy || !question.trim()}>
              {busy ? "Searching textbooks…" : "Ask Textbook"}
            </button>
          </div>
        </form>

        {err && <div className="alert alert-err">{err}</div>}
      </div>

      {busy && (
        <div className="card">
          <div className="row-between">
            <span className="badge badge-info">Hybrid Dense + BM25 + Cross-Encoder Retrieval...</span>
            <span style={{ fontSize: 12, color: "var(--text-muted)" }}>Searching {health?.num_chunks?.toLocaleString()} STEM passages</span>
          </div>
          <div className="skeleton-stack">
            <div className="skeleton-line" style={{ width: "88%" }} />
            <div className="skeleton-line" style={{ width: "74%" }} />
            <div className="skeleton-line" style={{ width: "62%" }} />
          </div>
        </div>
      )}

      {res && (
        <div className="card">
          <div className="row-between" style={{ marginBottom: 10 }}>
            <div className="row-wrap">
              <span className={`badge ${res.abstained ? "badge-warn" : "badge-ok"}`}>
                {res.abstained ? "Insufficient textbook evidence" : "Textbook answer · check sources"}
              </span>
              {res.route && <span className="badge badge-info">{res.route.model}</span>}
              {res.think_mode && <span className="badge badge-info">Deep Thinking</span>}
              {res.pal_verified && <span className="badge badge-ok">Calculator output</span>}
            </div>
            <div className="row-wrap">
              <span className="badge badge-info">
                {Math.round(res.latency_ms)} ms{res.from_cache ? " (cached)" : ""}
              </span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => {
                  const txt = res.abstained && res.general_answer
                    ? `${res.out_of_scope_warning || ""}\n\n${res.general_answer}`
                    : (res.answer || "");
                  navigator.clipboard?.writeText(txt).catch(() => {});
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1600);
                }}
              >
                {copied ? "Copied ✓" : "Copy"}
              </button>
            </div>
          </div>

          {res.abstained ? (
            <div>
              <div
                dir={lang === "ar" ? "rtl" : "ltr"}
                style={{
                  padding: "12px 14px",
                  borderRadius: 10,
                  background: "rgba(245, 158, 11, 0.12)",
                  border: "1px solid rgba(245, 158, 11, 0.45)",
                  color: "var(--amber, #f59e0b)",
                  fontWeight: 600,
                  fontSize: 13.5,
                  lineHeight: 1.6,
                  marginBottom: 14,
                }}
              >
                ⚠ {res.out_of_scope_warning || (lang === "ar"
                  ? "تنبيه: هذا السؤال خارج المراجع والكتب المفهرسة في النظام. الإجابة التالية من المعرفة العامة للنموذج فقط وليست موثّقة من المنهج."
                  : "Warning: This question is outside your indexed STEM textbooks & Learning Outcomes. The answer below comes from general AI model knowledge, NOT from your curriculum references.")}
              </div>

              {res.general_answer ? (
                <div
                  dir={lang === "ar" ? "rtl" : "ltr"}
                  style={{
                    padding: "14px 16px",
                    borderRadius: 10,
                    background: "var(--surface-alt)",
                    border: "1px solid var(--border)",
                    lineHeight: 1.78,
                    fontSize: 15.5,
                    color: "var(--text-strong)",
                  }}
                >
                  <div style={{ fontSize: 11.5, fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", color: "var(--text-muted)", marginBottom: 8 }}>
                    {lang === "ar" ? "إجابة النموذج العامة (غير موثّقة من المراجع)" : "General AI Model Answer (Unverified / Outside References)"}
                  </div>
                  <MathText text={res.general_answer} />
                </div>
              ) : (
                null
              )}
            </div>
          ) : (
            <div
              dir={lang === "ar" ? "rtl" : "ltr"}
              style={{ lineHeight: 1.78, fontSize: 15.5, color: "var(--text-strong)" }}
            >
              <MathText text={res.answer} />
            </div>
          )}

          {res.sources?.length > 0 && (
            <div style={{ marginTop: 16, borderTop: "1px solid var(--border)", paddingTop: 12 }}>
              <div style={{ fontWeight: 700, fontSize: 13.5, color: "var(--text-strong)", marginBottom: 8 }}>
                Retrieved passages · cited: {res.citation_ids?.map(n=>`[${n}]`).join(" ")}
              </div>
              <div style={{ display: "grid", gap: 8 }}>
                {res.sources.map(s => (
                  <div key={s.ref} style={{ padding: "10px 12px", borderRadius: 10, background: "var(--surface-alt)", border: res.citation_ids?.includes(s.ref) ? "1px solid var(--emerald)" : "1px solid var(--border)" }}>
                    <div className="row-between">
                      <b style={{ color: "var(--text-strong)", fontSize: 13.5 }}>[{s.ref}] {s.book} — PDF p. {s.page}</b>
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
