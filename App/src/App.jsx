import { useEffect, useMemo, useState } from "react";
import { API } from "./api";
import Grade from "./Grade";
import History from "./History";
import TurnerPanel from "./TurnerPanel";
import AskBook from "./AskBook";
import QuizGen from "./QuizGen";
import Benchmarks from "./Benchmarks";
import CommandPalette from "./CommandPalette";

const Icons = {
  scan: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 7V5a2 2 0 0 1 2-2h2" /><path d="M17 3h2a2 2 0 0 1 2 2v2" /><path d="M21 17v2a2 2 0 0 1-2 2h-2" /><path d="M7 21H5a2 2 0 0 1-2-2v-2" /><line x1="7" y1="12" x2="17" y2="12" />
    </svg>
  ),
  chart: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 3v18h18" /><path d="m19 9-5 5-4-4-3 3" />
    </svg>
  ),
  quiz: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9 11l3 3L22 4" /><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />
    </svg>
  ),
  cpu: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="4" y="4" width="16" height="16" rx="2" /><rect x="9" y="9" width="6" height="6" /><path d="M15 2v2" /><path d="M15 20v2" /><path d="M2 15h2" /><path d="M2 9h2" /><path d="M20 15h2" /><path d="M20 9h2" /><path d="M9 2v2" /><path d="M9 20v2" />
    </svg>
  ),
  gauge: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="m12 14 4-4" /><path d="M3.34 19a10 10 0 1 1 17.32 0" />
    </svg>
  ),
  book: (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
    </svg>
  ),
  teacher: (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M22 10v6M2 10l10-5 10 5-10 5z" /><path d="M6 12v5c3 3 9 3 12 0v-5" />
    </svg>
  ),
  student: (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2" /><circle cx="12" cy="7" r="4" />
    </svg>
  ),
  sun: (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="4" /><path d="M12 2v2" /><path d="M12 20v2" /><path d="m4.93 4.93 1.41 1.41" /><path d="m17.66 17.66 1.41 1.41" /><path d="M2 12h2" /><path d="M20 12h2" /><path d="m6.34 17.66-1.41 1.41" /><path d="m19.07 4.93-1.41 1.41" />
    </svg>
  ),
  moon: (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />
    </svg>
  ),
};

export default function App() {
  const [role, setRole] = useState("teacher"); // "teacher" | "student"
  const [teacherTab, setTeacherTab] = useState("grade"); // "grade" | "history" | "quiz" | "hardware" | "benchmarks"
  const [studentTab, setStudentTab] = useState("ask"); // "ask" | "scan" | "quiz"
  const [stamp, setStamp] = useState(0);
  const [askIncoming, setAskIncoming] = useState(null);
  const [cmdkOpen, setCmdkOpen] = useState(false);
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("theme") || "dark"; } catch { return "dark"; }
  });
  const [engine, setEngine] = useState(null);
  const [health, setHealth] = useState(null);
  const [switchingEngine, setSwitchingEngine] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("theme", theme); } catch {}
  }, [theme]);

  useEffect(() => {
    const onKey = e => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdkOpen(v => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const refreshStatus = () => {
    fetch(`${API}/api/rag/health`).then(r => r.json()).then(d => {
      setHealth(d);
      if (d?.engine) setEngine(d.engine);
    }).catch(() => {});
  };

  useEffect(() => {
    refreshStatus();
  }, []);

  // Auto-poll every 3s until RAG index (44,634 passages) finishes loading on boot
  useEffect(() => {
    if (health?.rag_loaded) return;
    const id = setInterval(refreshStatus, 3000);
    return () => clearInterval(id);
  }, [health?.rag_loaded]);

  const switchEngine = async nextProfile => {
    setSwitchingEngine(true);
    try {
      const r = await fetch(`${API}/api/engine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile: nextProfile }),
      });
      if (r.ok) {
        const d = await r.json();
        setEngine(d);
      }
    } finally {
      setSwitchingEngine(false);
    }
  };

  const toggleThinkMode = async () => {
    setSwitchingEngine(true);
    try {
      const nextThink = !engine?.think_mode;
      const r = await fetch(`${API}/api/engine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ think: nextThink }),
      });
      if (r.ok) {
        const d = await r.json();
        setEngine(d);
      }
    } finally {
      setSwitchingEngine(false);
    }
  };

  const handleAskFromPhoto = (text, lang) => {
    setAskIncoming({ text, lang, stamp: Date.now() });
    setRole("student");
    setStudentTab("ask");
  };

  const cmdActions = useMemo(() => [
    { id: "t-grade", group: "Teacher Portal", label: "Smart Scanner & Automated Grading", hint: "Teacher", keywords: "camscanner ocr grade", run: () => { setRole("teacher"); setTeacherTab("grade"); } },
    { id: "t-history", group: "Teacher Portal", label: "Submissions & Analytics", hint: "Teacher", keywords: "grades csv history", run: () => { setRole("teacher"); setTeacherTab("history"); } },
    { id: "t-quiz", group: "Teacher Portal", label: "Curriculum Quiz Builder", hint: "Teacher", keywords: "mcq exam test", run: () => { setRole("teacher"); setTeacherTab("quiz"); } },
    { id: "t-hw", group: "Teacher Portal", label: "Hardware & Sensor Calibration", hint: "ESP32 / Pico", keywords: "turner servo motor calibration", run: () => { setRole("teacher"); setTeacherTab("hardware"); } },
    { id: "t-bench", group: "Teacher Portal", label: "Benchmarks & Live Judge Demo", hint: "9 Charts", keywords: "accuracy graphs exhibition demo quality", run: () => { setRole("teacher"); setTeacherTab("benchmarks"); } },
    { id: "s-ask", group: "Student Portal", label: "Ask the Textbook (Hybrid STEM Tutor)", hint: "Student", keywords: "rag physics math arabic katex", run: () => { setRole("student"); setStudentTab("ask"); } },
    { id: "s-scan", group: "Student Portal", label: "Scan Handwritten Notes & Graphs", hint: "Student", keywords: "chartqa ocr photo", run: () => { setRole("student"); setStudentTab("scan"); } },
    { id: "s-quiz", group: "Student Portal", label: "Self-Quiz Practice", hint: "Student", keywords: "practice learning", run: () => { setRole("student"); setStudentTab("quiz"); } },
    { id: "e-edge", group: "Inference Engine", label: "Edge-First Hybrid (100% GPU 9B+4B+Nuqta → Cloud)", hint: "Default", keywords: "offline gpu rtx hybrid nuqta 9b", run: () => switchEngine("edge_primary") },
    { id: "e-fast", group: "Inference Engine", label: "Edge Fast (100% GPU • Qwen3.5 4B 0.87s + Nuqta 4B)", hint: "0.87s OCR", keywords: "fast 4b qwen3.5 nuqta", run: () => switchEngine("edge_fast") },
    { id: "e-only", group: "Inference Engine", label: "100% Offline Edge Only (Zero Cloud • 9B+4B+Nuqta)", hint: "Zero Net", keywords: "strict offline nuqta 9b local only", run: () => switchEngine("edge_only") },
    { id: "e-cloud", group: "Inference Engine", label: "Cloud Precision (4-Key → Best Local Backup)", hint: "Max Acc", keywords: "cloud precision arabic", run: () => switchEngine("cloud_primary") },
    { id: "e-think", group: "Inference Engine", label: `${engine?.think_mode ? "Disable" : "Enable"} Deep Thinking Mode (Qwen3.5 Chain-of-Thought)`, hint: engine?.think_mode ? "ON" : "OFF", keywords: "think deep reasoning cot 9b", run: () => toggleThinkMode() },
    { id: "theme", group: "Appearance", label: `Switch to ${theme === "dark" ? "Alabaster Light" : "Obsidian Dark"} Theme`, hint: "UI", keywords: "dark light mode", run: () => setTheme(t => (t === "dark" ? "light" : "dark")) },
    // eslint-disable-next-line react-hooks/exhaustive-deps
  ], [theme, engine?.think_mode]);

  const isTeacher = role === "teacher";

  return (
    <div className={`app-shell ${!isTeacher ? "student-mode" : ""}`}>
      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">SS</div>
            <div>
              <h1 className="brand-title">
                Smart Study AI
                <span className="badge badge-info" style={{ fontSize: 10, padding: "1px 7px" }}>EDGE HYBRID</span>
              </h1>
              <div className="brand-sub">
                <span className={`status-dot ${health?.rag_loaded ? "" : "offline"}`} />
                {health?.rag_loaded
                  ? `${health.num_chunks.toLocaleString()} curriculum passages • ${(health.books || []).length} STEM sources`
                  : "Edge Vision + Hybrid STEM RAG Platform"}
              </div>
            </div>
          </div>

          <div className="role-switch" role="tablist" aria-label="User Portal">
            <button
              className={`role-btn ${isTeacher ? "active" : ""}`}
              onClick={() => setRole("teacher")}
            >
              {Icons.teacher}
              Teacher Portal
            </button>
            <button
              className={`role-btn student ${!isTeacher ? "active" : ""}`}
              onClick={() => setRole("student")}
            >
              {Icons.student}
              Student Portal
            </button>
          </div>

          <div className="header-controls">
            <button
              type="button"
              className="kbd-trigger"
              onClick={() => setCmdkOpen(true)}
              title="Open Quick Command Palette (Ctrl+K)"
            >
              <span>Quick Jump</span>
              <span className="kbd-chip">Ctrl K</span>
            </button>

            <select
              className="select-compact"
              title="Inference Engine Mode"
              disabled={switchingEngine}
              value={engine?.profile || "edge_primary"}
              onChange={e => switchEngine(e.target.value)}
            >
              <option value="edge_primary">Edge-First Hybrid (100% GPU 9B+4B+Nuqta → Cloud)</option>
              <option value="edge_fast">Edge Fast (100% GPU • Qwen3.5 4B 0.87s)</option>
              <option value="edge_only">100% Offline Edge Only (Zero Cloud • 9B+4B+Nuqta)</option>
              <option value="cloud_primary">Cloud Precision (4-Key → Local Backup)</option>
            </select>

            <button
              type="button"
              className={`btn btn-sm ${engine?.think_mode ? "btn-primary" : "btn-ghost"}`}
              style={{ height: 32, padding: "0 11px", fontWeight: 700, whiteSpace: "nowrap" }}
              disabled={switchingEngine}
              onClick={toggleThinkMode}
              title="Experimental Deep Thinking Mode (slower; can help standalone multi-step physics derivations, while Fast Mode is default and scored higher on full ChartQA and AR RAG benchmarks)"
            >
              {engine?.think_mode ? "Deep Think (Exp): ON" : "Deep Think (Exp): OFF"}
            </button>

            <button
              className="btn btn-ghost btn-sm"
              style={{ height: 32, padding: "0 10px" }}
              onClick={() => setTheme(t => (t === "dark" ? "light" : "dark"))}
              title="Toggle Obsidian Dark / Alabaster Light Theme"
              aria-label="Toggle Theme"
            >
              {theme === "dark" ? Icons.sun : Icons.moon}
            </button>
          </div>
        </div>
      </header>

      <main className="main-wrap">
        {isTeacher ? (
          <nav className="nav-pills" aria-label="Teacher sections">
            <button className={`nav-pill ${teacherTab === "grade" ? "active" : ""}`} onClick={() => setTeacherTab("grade")}>
              {Icons.scan} Smart Scanner &amp; Grading
            </button>
            <button className={`nav-pill ${teacherTab === "history" ? "active" : ""}`} onClick={() => setTeacherTab("history")}>
              {Icons.chart} Submissions &amp; Analytics
            </button>
            <button className={`nav-pill ${teacherTab === "quiz" ? "active" : ""}`} onClick={() => setTeacherTab("quiz")}>
              {Icons.quiz} Quiz Builder
            </button>
            <button className={`nav-pill ${teacherTab === "hardware" ? "active" : ""}`} onClick={() => setTeacherTab("hardware")}>
              {Icons.cpu} Hardware &amp; Calibration
            </button>
            <button className={`nav-pill ${teacherTab === "benchmarks" ? "active" : ""}`} onClick={() => setTeacherTab("benchmarks")}>
              {Icons.gauge} Benchmarks &amp; Live Demo
            </button>
          </nav>
        ) : (
          <nav className="nav-pills" aria-label="Student sections">
            <button className={`nav-pill student ${studentTab === "ask" ? "active" : ""}`} onClick={() => setStudentTab("ask")}>
              {Icons.book} Ask the Textbook
            </button>
            <button className={`nav-pill student ${studentTab === "scan" ? "active" : ""}`} onClick={() => setStudentTab("scan")}>
              {Icons.scan} Scan Notes &amp; Graphs
            </button>
            <button className={`nav-pill student ${studentTab === "quiz" ? "active" : ""}`} onClick={() => setStudentTab("quiz")}>
              {Icons.quiz} Self-Quiz Practice
            </button>
          </nav>
        )}

        {isTeacher && (
          <>
            <div hidden={teacherTab !== "grade"}>
              <Grade mode="teacher" onSaved={() => setStamp(s => s + 1)} onAskTextbook={handleAskFromPhoto} />
            </div>
            <div hidden={teacherTab !== "history"}>
              <History active={isTeacher && teacherTab === "history"} stamp={stamp} />
            </div>
            <div hidden={teacherTab !== "quiz"}>
              <QuizGen role="teacher" />
            </div>
            <div hidden={teacherTab !== "hardware"}>
              <TurnerPanel active={isTeacher && teacherTab === "hardware"} />
            </div>
            <div hidden={teacherTab !== "benchmarks"}>
              <Benchmarks active={isTeacher && teacherTab === "benchmarks"} />
            </div>
          </>
        )}

        {!isTeacher && (
          <>
            <div hidden={studentTab !== "ask"}>
              <AskBook active={!isTeacher && studentTab === "ask"} incoming={askIncoming} />
            </div>
            <div hidden={studentTab !== "scan"}>
              <Grade mode="student" onAskTextbook={handleAskFromPhoto} />
            </div>
            <div hidden={studentTab !== "quiz"}>
              <QuizGen role="student" />
            </div>
          </>
        )}
      </main>

      <footer className="app-footer">
        <div className="footer-inner">
          <span>Smart Study AI • Egypt STEM Grade 12 Capstone (Pathway B — Educational Environment)</span>
          <span style={{ fontFamily: "var(--mono)", fontSize: 11 }}>
            100% Offline KaTeX • Edge-First GPU + 4-Key Cloud Failover • Press Ctrl+K for Quick Jump
          </span>
        </div>
      </footer>

      <CommandPalette open={cmdkOpen} onClose={() => setCmdkOpen(false)} actions={cmdActions} />
    </div>
  );
}
