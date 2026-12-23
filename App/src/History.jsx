import { useCallback, useEffect, useState } from "react";
import { API } from "./api";
import MathText from "./MathText";

function Row({ s, onChanged }) {
  const [open, setOpen] = useState(false);
  const [final, setFinal] = useState(s.final);
  const [reviewed, setReviewed] = useState(s.reviewed);
  const [msg, setMsg] = useState("");
  const dir = s.lang === "ar" ? "rtl" : "ltr";

  const save = async () => {
    const r = await fetch(`${API}/api/submissions/${s.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ final, reviewed }),
    });
    setMsg(r.ok ? "Saved ✓" : "Save failed");
    if (r.ok) onChanged();
  };

  const del = async () => {
    if (!confirm("Delete this submission and its images?")) return;
    await fetch(`${API}/api/submissions/${s.id}`, { method: "DELETE" });
    onChanged();
  };

  const pct = Math.round((s.final.score / Math.max(1, s.maxScore)) * 100);

  return (
    <div className="card" style={{ padding: "14px 16px" }}>
      <div onClick={() => setOpen(o => !o)} className="row-between" style={{ cursor: "pointer" }}>
        <div>
          <b style={{ color: "var(--text-strong)", fontSize: 15 }}>{s.studentName}</b>
          <span style={{ color: "var(--text-muted)", marginLeft: 8 }}>{s.assignmentTitle}</span>
          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 2 }}>
            {new Date(s.createdAt).toLocaleString()}
          </div>
        </div>
        <div className="row-wrap">
          <span className={`badge ${pct >= 60 ? "badge-ok" : "badge-err"}`}>{s.final.score} / {s.maxScore} ({pct}%)</span>
          <span className={`badge ${s.reviewed ? "badge-info" : "badge-warn"}`}>
            {s.reviewed ? "Reviewed ✓" : "Pending Review"}
          </span>
        </div>
      </div>

      {open && (
        <div className="mt-12" style={{ borderTop: "1px solid var(--border)", paddingTop: 12 }}>
          {s.pages.map(f => (
            <img key={f} src={`${API}/images/${f}`} alt="page"
              style={{ maxWidth: "100%", maxHeight: 460, objectFit: "contain", borderRadius: 8, marginBottom: 8, border: "1px solid var(--border)" }} />
          ))}
          <label className="field-label">Recognized Handwriting</label>
          <div dir={dir} style={{ background: "var(--surface-alt)", padding: 12, borderRadius: 8, border: "1px solid var(--border)", fontSize: 14, lineHeight: 1.65 }}>
            <MathText text={s.text} dir={dir} />
          </div>

          {(s.ai?.strengths?.length > 0 || s.ai?.improvements?.length > 0) && (
            <div className="grid-2 mt-12">
              {s.ai.strengths?.length > 0 && (
                <div style={{ padding: "8px 12px", borderRadius: 8, background: "var(--emerald-soft)", border: "1px solid color-mix(in srgb, var(--emerald) 28%, transparent)" }}>
                  <div style={{ fontWeight: 700, fontSize: 12, color: "var(--emerald)", marginBottom: 4 }}>Strengths</div>
                  <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5 }}>
                    {s.ai.strengths.map((st, idx) => <li key={idx}><MathText text={st} inline /></li>)}
                  </ul>
                </div>
              )}
              {s.ai.improvements?.length > 0 && (
                <div style={{ padding: "8px 12px", borderRadius: 8, background: "var(--amber-soft)", border: "1px solid color-mix(in srgb, var(--amber) 28%, transparent)" }}>
                  <div style={{ fontWeight: 700, fontSize: 12, color: "var(--amber)", marginBottom: 4 }}>To Improve</div>
                  <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5 }}>
                    {s.ai.improvements.map((im, idx) => <li key={idx}><MathText text={im} inline /></li>)}
                  </ul>
                </div>
              )}
            </div>
          )}

          <div className="row-wrap mt-12">
            <label className="field-label" style={{ margin: 0 }}>Score:</label>
            <input className="input" type="number" min="0" max={s.maxScore} step="0.5" value={final.score}
              onChange={e => setFinal({ ...final, score: e.target.value })} style={{ width: 90 }} />
            <span>/ {s.maxScore}</span>
            {s.ai && <span className="badge badge-info">AI Suggested: {s.ai.score}/{s.maxScore}</span>}
          </div>

          <textarea className="textarea mt-8" rows={3} value={final.feedback} dir={dir}
            onChange={e => setFinal({ ...final, feedback: e.target.value })} />
          {final.feedback?.trim() && (
            <div className="mt-8" style={{ padding: "8px 12px", borderRadius: 8, background: "var(--surface-alt)", border: "1px solid var(--border)", fontSize: 13.5 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", marginBottom: 3 }}>
                Formatted Feedback Preview
              </div>
              <MathText text={final.feedback} dir={dir} />
            </div>
          )}

          <div className="row-between mt-12">
            <label style={{ fontSize: 13.5, display: "inline-flex", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={reviewed} onChange={e => setReviewed(e.target.checked)} />
              Reviewed &amp; Approved
            </label>
            <div className="row-wrap">
              <button className="btn btn-primary btn-sm" onClick={save}>Save Changes</button>
              <button className="btn btn-sm" onClick={() => window.open(`${API}/report/${s.id}`, "_blank")}>Print / PDF Report</button>
              <button className="btn btn-danger btn-sm" onClick={del}>Delete</button>
            </div>
          </div>
          {msg && <div className="alert alert-ok">{msg}</div>}
        </div>
      )}
    </div>
  );
}

export default function History({ active, stamp }) {
  const [students, setStudents] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [studentId, setStudentId] = useState("");
  const [assignmentId, setAssignmentId] = useState("");
  const [rows, setRows] = useState([]);
  const [err, setErr] = useState("");

  const params = new URLSearchParams();
  if (studentId) params.set("studentId", studentId);
  if (assignmentId) params.set("assignmentId", assignmentId);
  const qs = params.toString();

  const load = useCallback(async () => {
    try {
      const [st, as, rs] = await Promise.all([
        fetch(`${API}/api/students`).then(r => r.json()),
        fetch(`${API}/api/assignments`).then(r => r.json()),
        fetch(`${API}/api/submissions?${qs}`).then(r => r.json()),
      ]);
      setStudents(st); setAssignments(as); setRows(rs); setErr("");
    } catch { setErr("Cannot reach the server"); }
  }, [qs]);

  useEffect(() => { if (active) load(); }, [active, stamp, load]);

  const avg = rows.length
    ? Math.round((rows.reduce((a, s) => a + s.final.score / Math.max(1, s.maxScore), 0) / rows.length) * 100)
    : null;
  const revCount = rows.filter(r => r.reviewed).length;

  return (
    <div>
      <div className="grid-3" style={{ marginBottom: 16 }}>
        <div className="kpi-card">
          <div className="kpi-label">Total Submissions</div>
          <div className="kpi-val">{rows.length}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Class Average</div>
          <div className="kpi-val">{avg !== null ? `${avg}%` : "—"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Teacher Reviewed</div>
          <div className="kpi-val">{revCount} / {rows.length}</div>
        </div>
      </div>

      <div className="card">
        <div className="row-between">
          <div className="row-wrap">
            <select className="select-compact" value={studentId} onChange={e => setStudentId(e.target.value)}>
              <option value="">All students</option>
              {students.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
            <select className="select-compact" value={assignmentId} onChange={e => setAssignmentId(e.target.value)}>
              <option value="">All assignments</option>
              {assignments.map(a => <option key={a.id} value={a.id}>{a.title}</option>)}
            </select>
          </div>
          <a href={`${API}/api/export.csv?${qs}`} className="btn btn-primary btn-sm">Export Grades CSV</a>
        </div>
        {err && <div className="alert alert-err">{err}</div>}
      </div>

      {rows.length === 0 ? (
        <div className="card" style={{ textAlign: "center", color: "var(--text-muted)" }}>
          No graded submissions yet. Scan and save a student paper in <b>Smart Scanner &amp; Grading</b>.
        </div>
      ) : (
        rows.map(s => <Row key={s.id} s={s} onChanged={load} />)
      )}
    </div>
  );
}
