import { useEffect, useState } from "react";
import { API } from "./api";
import Grade from "./Grade";
import History from "./History";
import TurnerPanel from "./TurnerPanel";
import AskBook from "./AskBook";
import QuizGen from "./QuizGen";
import Benchmarks from "./Benchmarks";

export default function App() {
  const [role, setRole] = useState("teacher"); // "teacher" | "student"
  const [teacherTab, setTeacherTab] = useState("grade"); // "grade" | "history" | "quiz" | "hardware" | "benchmarks"
  const [studentTab, setStudentTab] = useState("ask"); // "ask" | "scan" | "quiz"
  const [stamp, setStamp] = useState(0);
  const [askIncoming, setAskIncoming] = useState(null);
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("theme") || "light"; } catch { return "light"; }
  });
  const [engine, setEngine] = useState(null);
  const [health, setHealth] = useState(null);
  const [switchingEngine, setSwitchingEngine] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("theme", theme); } catch {}
  }, [theme]);

  const refreshStatus = () => {
    fetch(`${API}/api/rag/health`).then(r => r.json()).then(d => {
      setHealth(d);
      if (d?.engine) setEngine(d.engine);
    }).catch(() => {});
  };

  useEffect(() => {
    refreshStatus();
  }, []);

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

  const handleAskFromPhoto = (text, lang) => {
    setAskIncoming({ text, lang, stamp: Date.now() });
    setRole("student");
    setStudentTab("ask");
  };

  const isTeacher = role === "teacher";

  return (
    <>
      <header className="app-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">SS</div>
            <div>
              <h1 className="brand-title">Smart Study AI</h1>
              <div className="brand-sub">
                {health?.rag_loaded
                  ? `${health.num_chunks.toLocaleString()} curriculum passages • ${(health.books || []).length} STEM sources`
                  : "Edge Vision + Hybrid STEM RAG Platform"}
              </div>
            </div>
          </div>

          {/* Primary Role Switcher: Teacher vs Student */}
          <div className="role-switch" role="tablist" aria-label="User Portal">
            <button
              className={`role-btn ${isTeacher ? "active" : ""}`}
              onClick={() => setRole("teacher")}
            >
              Teacher Portal
            </button>
            <button
              className={`role-btn student ${!isTeacher ? "active" : ""}`}
              onClick={() => setRole("student")}
            >
              Student Portal
            </button>
          </div>

          <div className="header-controls">
            <select
              className="select-compact"
              title="Inference Engine Mode"
              disabled={switchingEngine}
              value={engine?.profile || "edge_primary"}
              onChange={e => switchEngine(e.target.value)}
            >
              <option value="edge_primary">Edge-First (Local GPU → Cloud Backup)</option>
              <option value="edge_fast">Edge GPU Fast (100% VRAM → Cloud Backup)</option>
              <option value="cloud_primary">Cloud High-Precision (4-Key → Edge Backup)</option>
            </select>

            <button
              className="btn btn-ghost btn-sm"
              onClick={() => setTheme(t => (t === "dark" ? "light" : "dark"))}
              title="Toggle Light / Dark Theme"
            >
              {theme === "dark" ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>

      <main className="main-wrap">
        {/* Sub-Navigation Pills for Active Role */}
        {isTeacher ? (
          <nav className="nav-pills">
            <button className={`nav-pill ${teacherTab === "grade" ? "active" : ""}`} onClick={() => setTeacherTab("grade")}>
              Smart Scanner &amp; Grading
            </button>
            <button className={`nav-pill ${teacherTab === "history" ? "active" : ""}`} onClick={() => setTeacherTab("history")}>
              Submissions &amp; Analytics
            </button>
            <button className={`nav-pill ${teacherTab === "quiz" ? "active" : ""}`} onClick={() => setTeacherTab("quiz")}>
              Quiz Builder
            </button>
            <button className={`nav-pill ${teacherTab === "hardware" ? "active" : ""}`} onClick={() => setTeacherTab("hardware")}>
              Hardware &amp; Calibration
            </button>
            <button className={`nav-pill ${teacherTab === "benchmarks" ? "active" : ""}`} onClick={() => setTeacherTab("benchmarks")}>
              Benchmarks &amp; Live Demo
            </button>
          </nav>
        ) : (
          <nav className="nav-pills">
            <button className={`nav-pill student ${studentTab === "ask" ? "active" : ""}`} onClick={() => setStudentTab("ask")}>
              Ask the Textbook
            </button>
            <button className={`nav-pill student ${studentTab === "scan" ? "active" : ""}`} onClick={() => setStudentTab("scan")}>
              Scan Notes &amp; Graphs
            </button>
            <button className={`nav-pill student ${studentTab === "quiz" ? "active" : ""}`} onClick={() => setStudentTab("quiz")}>
              Self-Quiz Practice
            </button>
          </nav>
        )}

        {/* Teacher Views */}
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

        {/* Student Views */}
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
    </>
  );
}
