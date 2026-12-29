import { useState } from "react";
import { API } from "./api";
import MathText from "./MathText";

const TOPIC_PRESETS = [
  "Conservation of Momentum",
  "Newton's Laws of Motion",
  "Acid-Base Titration & Buffers",
  "Equilibrium of Rigid Bodies (Statics)",
];

export default function QuizGen({ role = "student" }) {
  const [topic, setTopic] = useState("");
  const [lang, setLang] = useState("en");
  const [count, setCount] = useState(1);
  const [busy, setBusy] = useState(false);
  const [quiz, setQuiz] = useState(null);
  const [answers, setAnswers] = useState({});
  const [err, setErr] = useState("");

  const generate = async (e, overrideTopic) => {
    e?.preventDefault();
    const t = (overrideTopic ?? topic).trim();
    if (!t || busy) return;
    setBusy(true);
    setErr("");
    setQuiz(null);
    setAnswers({});
    try {
      const r = await fetch(`${API}/api/quiz`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: t, lang, num_questions: count }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || d.error || `Error ${r.status}`);
      setQuiz(d);
    } catch (e2) {
      setErr(e2.message);
    } finally {
      setBusy(false);
    }
  };

  const score = quiz?.questions?.reduce((acc, q, i) => acc + (answers[i] === q.correct_letter ? 1 : 0), 0) ?? 0;
  const answeredCount = Object.keys(answers).length;
  const isTeacher = role === "teacher";

  return (
    <div>
      <div className="card">
        <h2 className="card-title">{isTeacher ? "Curriculum Quiz Builder" : "Self-Quiz Practice"}</h2>
        <p className="card-sub">
          Draft practice questions from textbook passages. Check that only one option is correct before using a question for assessment.
        </p>

        <div className="row-wrap" style={{ marginBottom: 12 }}>
          <span style={{ fontSize: 12, color: "var(--text-muted)", fontWeight: 600 }}>Quick topics:</span>
          {TOPIC_PRESETS.map(p => (
            <button key={p} type="button" className="chip-btn" disabled={busy} onClick={() => { setTopic(p); generate(null, p); }}>
              {p}
            </button>
          ))}
        </div>

        <form onSubmit={generate}>
          <div className="row-wrap" style={{ marginBottom: 10 }}>
            <select className="select-compact" disabled={busy} value={lang} onChange={e => {setQuiz(null);setLang(e.target.value);}}>
              <option value="en">Language: English</option>
              <option value="ar">Language: Arabic</option>
            </select>
            <select className="select-compact" disabled={busy} value={count} onChange={e => {setQuiz(null);setCount(Number(e.target.value));}}>
              {[1, 2, 3, 4, 5].map(n => <option key={n} value={n}>{n} {n===1?'Question':'Questions'}</option>)}
            </select>
          </div>

          <div className="row-wrap">
            <input
              className="input"
              style={{ flex: 1, minWidth: 240 }}
              dir="auto"
              placeholder="Enter any STEM topic or Learning Outcome (e.g., PH.3.01, Work-Energy Theorem)..."
              value={topic}
              disabled={busy} onChange={e => {setQuiz(null);setTopic(e.target.value);}}
            />
            <button className={`btn ${isTeacher ? "btn-primary" : "btn-emerald"}`} type="submit" disabled={busy || !topic.trim()}>
              {busy ? "Generating..." : "Generate Quiz"}
            </button>
          </div>
        </form>

        {err && <div className="alert alert-err">{err}</div>}
      </div>

      {busy && (
        <div className="card">
          <div className="row-between">
            <span className="badge badge-info">Generating grounded STEM questions from indexed textbooks...</span>
          </div>
          <div className="skeleton-stack">
            <div className="skeleton-line" style={{ width: "90%" }} />
            <div className="skeleton-line" style={{ width: "72%" }} />
            <div className="skeleton-line" style={{ width: "64%" }} />
          </div>
        </div>
      )}

      {quiz && (
        <div>
          <div className="kpi-card row-between" style={{ marginBottom: 14 }}>
            <div>
              <div className="kpi-label">Live Practice Score</div>
              <div className="kpi-val">{score} / {quiz.questions?.length ?? 0} <span style={{ fontSize: 14, fontWeight: 500, color: "var(--text-muted)" }}>({answeredCount} answered)</span></div>
            </div>
            <span className="badge badge-info">{Math.round(quiz.latency_ms)} ms</span>
          </div>

          {(quiz.questions || []).map((q, i) => {
            const chosen = answers[i];
            const src = (quiz.sources || []).find(s => s.ref === q.source_ref);
            return (
              <div key={i} className="card" dir={quiz.lang === "ar" ? "rtl" : "ltr"}>
                <div style={{ fontWeight: 700, fontSize: 15.5, color: "var(--text-strong)", marginBottom: 12 }}>
                  {i + 1}. <MathText text={q.question} inline />
                </div>
                <div style={{ display: "grid", gap: 8 }}>
                  {["A", "B", "C", "D"].map(letter => {
                    const isChosen = chosen === letter;
                    const isRight = letter === q.correct_letter;
                    let cls = "btn";
                    let extra = { justifyContent: "flex-start", textAlign: quiz.lang === "ar" ? "right" : "left", padding: "10px 14px" };
                    if (chosen) {
                      if (isRight) extra = { ...extra, background: "var(--emerald-soft)", borderColor: "var(--emerald)", color: "var(--emerald)" };
                      else if (isChosen) extra = { ...extra, background: "var(--danger-soft)", borderColor: "var(--danger)", color: "var(--danger)" };
                    }
                    return (
                      <button
                        key={letter}
                        type="button"
                        className={cls}
                        onClick={() => !chosen && setAnswers(a => ({ ...a, [i]: letter }))}
                        style={extra}
                      >
                        <b>{letter})</b> <MathText text={q[letter]} inline />
                      </button>
                    );
                  })}
                </div>
                {chosen && (
                  <div className={`alert ${chosen === q.correct_letter ? "alert-ok" : "alert-err"}`} style={{ marginTop: 12 }}>
                    <div><b>{chosen === q.correct_letter ? "Correct ✓" : `Incorrect — Answer is ${q.correct_letter}`}</b>: <MathText text={q.explanation} inline /></div>
                    {src && <div style={{ fontSize: 12, marginTop: 4, opacity: 0.85 }}>Reference [{src.ref}]: {src.book}, p. {src.page}</div>}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
