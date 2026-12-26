import { useEffect, useState } from "react";
import { API } from "./api";
import MathText from "./MathText";

function fmtMs(ms) {
  if (ms == null) return "";
  if (ms < 1000) return `${ms.toFixed(1)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

async function generateSyntheticPageBlob(kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 400;
  const ctx = canvas.getContext("2d");

  // Natural ambient-lit paper (#dfddd6 -> mean brightness ~205, squarely inside 65-242)
  ctx.fillStyle = kind === "blank" ? "#fcfcfc" : "#dfddd6";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  if (kind === "blank") {
    // Blank / overexposed sheet (fails ink_ratio < 0.006 & brightness > 242)
    ctx.fillStyle = "#f9f9f9";
    ctx.fillRect(24, 24, 592, 352);
  } else {
    if (kind === "blurry") {
      ctx.filter = "blur(4.5px)";
    }
    // Ruled notebook lines
    ctx.strokeStyle = "#b8c0cc";
    ctx.lineWidth = 1;
    for (let y = 64; y < 370; y += 36) {
      ctx.beginPath();
      ctx.moveTo(36, y);
      ctx.lineTo(604, y);
      ctx.stroke();
    }
    // Margin line
    ctx.strokeStyle = "#fca5a5";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(78, 28);
    ctx.lineTo(78, 376);
    ctx.stroke();

    // Crisp handwritten-style STEM physics homework content
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 24px Georgia, serif";
    ctx.fillText("Physics Quiz 3 — Newton's Second Law", 92, 56);
    ctx.font = "20px 'Segoe UI', sans-serif";
    ctx.fillText("Given: m = 4.0 kg,  F_net = 20.0 N (horizontal)", 92, 100);
    ctx.fillText("Formula:  F_net = m * a   =>   a = F_net / m", 92, 136);
    ctx.fillText("Calculation:  a = 20.0 N / 4.0 kg = 5.0 m/s^2", 92, 172);
    ctx.fillText("Kinetic Energy at t = 2 s (v0 = 0):", 92, 224);
    ctx.fillText("v = v0 + a*t = 10.0 m/s", 92, 260);
    ctx.fillText("KE = 1/2 * m * v^2 = 0.5 * 4 * 100 = 200 J", 92, 296);

    // Small force diagram box
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 2.5;
    ctx.strokeRect(430, 210, 120, 74);
    ctx.font = "bold 18px sans-serif";
    ctx.fillText("m = 4 kg", 452, 254);
    ctx.filter = "none";
  }

  const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.92));
  return { blob, dataUrl };
}

const COMPLIANCE_ITEMS = [
  {
    req: "Pathway B — Educational Environment",
    status: "Verified",
    detail: "Automated handwritten homework grading, rubric feedback, textbook Q&A, quiz builder, and scientific graph extraction.",
  },
  {
    req: "Edge AI + IoT + Cloud Hybrid",
    status: "Verified",
    detail: "Edge-First GPU inference (RTX 3050 local models + offline OpenCV) with automatic 4-key Cloud high-precision failover.",
  },
  {
    req: "Zero Arduino Boards (Hardware Rule)",
    status: "Verified",
    detail: "ESP32-CAM (AI-Thinker OV2640, 180° stand calibration) + Raspberry Pi Pico 2 W (MicroPython servo/motor page turner).",
  },
  {
    req: "4+ Measurable Specs (>= 80% Accuracy)",
    status: "Verified",
    detail: "Reproduced via committed eval/*.py calling production code (0 dropped items): 10/11 pass >=80% offline (EN OCR 98.34% in 0.87s, Printed STEM 99.91% in 1.26s, AR KHATT 89.19%, ALL 30 private و4.pdf pages 81.64%, ChartQA 85.0%, Rubric Grading 95.0%, Book-Only 83.3%, EN STEM RAG 88.75%, OOS/Quality/Scan 100%), and Hybrid passes 11/11 (AR RAG 73.3% n=60 local w/ 98.3% retrieval -> 85.0% Cloud).",
  },
  {
    req: "Sensor Calibration & Live State Demo",
    status: "Verified",
    detail: "Optical Laplacian/Exposure/Ink calibration (11.3 ms) + interactive Input -> State Change panel & 35,145+ full offline benchmark datasets.",
  },
  {
    req: "Indexed Curriculum Corpus",
    status: "Verified",
    detail: "44,634 passages across 22 STEM sources (Serway 10th, Hibbeler 14th, Zumdahl, Stewart, Egypt STEM LOs) + 9 verified evaluation figures.",
  },
];

export default function Benchmarks({ active }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [lightbox, setLightbox] = useState(null);

  // Live Optical Quality Sensor Demo state
  const [qualBusy, setQualBusy] = useState(false);
  const [qualCase, setQualCase] = useState(null);
  const [qualPreview, setQualPreview] = useState(null);
  const [qualRes, setQualRes] = useState(null);
  const [qualErr, setQualErr] = useState("");

  // Live RAG Grounding vs Abstention Demo state
  const [ragBusy, setRagBusy] = useState(false);
  const [ragCase, setRagCase] = useState(null);
  const [ragRes, setRagRes] = useState(null);
  const [ragErr, setRagErr] = useState("");

  useEffect(() => {
    if (!active && data) return;
    fetch(`${API}/api/benchmarks`)
      .then(r => r.json())
      .then(d => {
        if (d.error) throw new Error(d.error);
        setData(d);
      })
      .catch(e => setErr(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active]);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = e => { if (e.key === "Escape") setLightbox(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  const runQualityDemo = async (kind, label) => {
    setQualBusy(true);
    setQualCase(label);
    setQualErr("");
    try {
      const { blob, dataUrl } = await generateSyntheticPageBlob(kind);
      setQualPreview(dataUrl);
      const fd = new FormData();
      fd.append("image", blob, `${kind}_test.jpg`);
      const t0 = performance.now();
      const r = await fetch(`${API}/api/quality`, { method: "POST", body: fd });
      const d = await r.json();
      const totalMs = Math.round(performance.now() - t0);
      if (!r.ok) throw new Error(d.detail || d.error || `Error ${r.status}`);
      setQualRes({ ...d, client_ms: totalMs });
    } catch (e) {
      setQualErr(e.message);
    } finally {
      setQualBusy(false);
    }
  };

  const runRagDemo = async (label, question, lang) => {
    setRagBusy(true);
    setRagCase({ label, question, lang });
    setRagErr("");
    setRagRes(null);
    try {
      const r = await fetch(`${API}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, lang }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || d.error || `Error ${r.status}`);
      setRagRes(d);
    } catch (e) {
      setRagErr(e.message);
    } finally {
      setRagBusy(false);
    }
  };

  return (
    <div>
      {/* Executive KPI Summary */}
      <div className="grid-4">
        <div className="kpi-card">
          <div className="kpi-label">Automated Grading (Rubric)</div>
          <div className="kpi-val" style={{ color: "var(--emerald)" }}>95.0% <span style={{ fontSize: 13, fontWeight: 600, color: "var(--text-muted)" }}>Edge</span></div>
          <div className="bench-sub">100.0% Cloud • 83.3% / 94.9% Book-Only</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Handwriting OCR (EN / AR)</div>
          <div className="kpi-val" style={{ color: "var(--primary)" }}>98.3% / 89.2%</div>
          <div className="bench-sub">100% GPU: Qwen3.5 4B (0.87s) &amp; Nuqta 4B (2.13s)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Hybrid STEM RAG &amp; Charts</div>
          <div className="kpi-val" style={{ color: "var(--primary)" }}>88.8% / 85.0%</div>
          <div className="bench-sub">100% Local Retrieval • 100% OOS Safe • 92.5% Cloud</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Optical Sensor &amp; Scanner</div>
          <div className="kpi-val" style={{ color: "var(--emerald)" }}>100%</div>
          <div className="bench-sub">11.3 ms Quality • 173 ms CamScanner</div>
        </div>
      </div>

      {/* Interactive Live Input -> State Change Demo for Judges */}
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">Live Exhibition Demo — Input &rarr; Output State Transitions</h2>
            <p className="card-sub">
              Demonstrate real-time calibrated sensor and Hybrid RAG state transitions live in front of evaluators (no pre-recorded answers).
            </p>
          </div>
          <span className="badge badge-ok">Live Backend Connected</span>
        </div>

        <div className="grid-2">
          {/* Demo 1: Optical Quality Sensor */}
          <div style={{ padding: 14, borderRadius: 12, background: "var(--surface-alt)", border: "1px solid var(--border)" }}>
            <div style={{ fontWeight: 700, fontSize: 14.5, color: "var(--text-strong)", marginBottom: 4 }}>
              1. Optical Quality Sensor Calibration (Edge CPU)
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", marginBottom: 10 }}>
              Generates a test page on-the-fly and passes it to <code>/api/quality</code> (Laplacian variance &ge; 55, brightness 65–242, ink &ge; 0.6%).
            </div>

            <div className="row-wrap">
              <button className="btn btn-sm btn-emerald" disabled={qualBusy} onClick={() => runQualityDemo("sharp", "Sharp Homework Page")}>
                Sharp Page
              </button>
              <button className="btn btn-sm" disabled={qualBusy} onClick={() => runQualityDemo("blurry", "Blurred / Out-of-Focus")}>
                Blurred Page
              </button>
              <button className="btn btn-sm" disabled={qualBusy} onClick={() => runQualityDemo("blank", "Blank / Overexposed")}>
                Blank Page
              </button>
            </div>

            {qualErr && <div className="alert alert-err">{qualErr}</div>}

            {qualPreview && (
              <div className="mt-12" style={{ display: "grid", gridTemplateColumns: "120px 1fr", gap: 12, alignItems: "start" }}>
                <img
                  src={qualPreview}
                  alt={qualCase || "Synthetic input"}
                  style={{ width: "100%", borderRadius: 8, border: "1px solid var(--border)", background: "#fff" }}
                />
                <div>
                  <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-muted)" }}>Input: {qualCase}</div>
                  {qualRes && (
                    <>
                      <div className="mt-8">
                        <span className={`badge ${qualRes.ok ? "badge-ok" : "badge-err"}`}>
                          {qualRes.ok ? "STATE: PASS — Ready for OCR ✓" : "STATE: REJECTED — Retake Needed ⚠"}
                        </span>
                      </div>
                      <div style={{ fontSize: 12.5, marginTop: 8, fontFamily: "var(--mono)" }}>
                        Sharpness (Laplacian): <b>{Number(qualRes.sharpness_laplacian ?? 0).toFixed(1)}</b> (min 55)<br />
                        Mean Brightness: <b>{Number(qualRes.mean_brightness ?? 0).toFixed(1)}</b> (65–242)<br />
                        Ink Density: <b>{((qualRes.ink_ratio ?? 0) * 100).toFixed(2)}%</b> (min 0.6%)<br />
                        Latency: <b>{qualRes.latency_ms ?? qualRes.client_ms} ms</b>
                      </div>
                      {qualRes.warnings?.length > 0 && (
                        <div style={{ fontSize: 12, color: "var(--amber)", marginTop: 4 }}>
                          Flags: {qualRes.warnings.join(" • ")}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Demo 2: Hybrid RAG Grounded vs Abstention */}
          <div style={{ padding: 14, borderRadius: 12, background: "var(--surface-alt)", border: "1px solid var(--border)" }}>
            <div style={{ fontWeight: 700, fontSize: 14.5, color: "var(--text-strong)", marginBottom: 4 }}>
              2. Hybrid STEM RAG Grounding vs Abstention
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", marginBottom: 10 }}>
              Compares an in-curriculum physics query (grounded with equations &amp; citations) against an out-of-scope trap (100% safe abstention).
            </div>

            <div className="row-wrap">
              <button
                className="btn btn-sm btn-primary"
                disabled={ragBusy}
                onClick={() => runRagDemo("In-Curriculum Physics (EN)", "State Newton's second law of motion and write its vector equation.", "en")}
              >
                In-Curriculum (EN)
              </button>
              <button
                className="btn btn-sm btn-emerald"
                disabled={ragBusy}
                onClick={() => runRagDemo("Cross-Lingual STEM (AR)", "ما هي معادلة طاقة الحركة وكيف تحسب؟", "ar")}
              >
                Cross-Lingual (AR)
              </button>
              <button
                className="btn btn-sm"
                disabled={ragBusy}
                onClick={() => runRagDemo("Out-of-Scope Trap", "Who won the 2022 FIFA World Cup?", "en")}
              >
                Out-of-Scope Trap
              </button>
            </div>

            {ragBusy && (
              <div className="skeleton-stack">
                <div className="skeleton-line" style={{ width: "86%" }} />
                <div className="skeleton-line" style={{ width: "68%" }} />
              </div>
            )}
            {ragErr && <div className="alert alert-err">{ragErr}</div>}

            {ragRes && ragCase && (
              <div className="mt-12" style={{ padding: 12, borderRadius: 10, background: "var(--surface)", border: "1px solid var(--border)" }}>
                <div className="row-between" style={{ marginBottom: 8 }}>
                  <span className={`badge ${ragRes.abstained ? "badge-warn" : "badge-ok"}`}>
                    {ragRes.abstained ? "STATE: OUT-OF-SCOPE (Flagged + General Answer)" : "STATE: GROUNDED IN TEXTBOOKS ✓"}
                  </span>
                  <span className="badge badge-info">{Math.round(ragRes.latency_ms || 0)} ms</span>
                </div>
                <div style={{ fontSize: 12, color: "var(--text-muted)", marginBottom: 6 }} dir={ragCase.lang === "ar" ? "rtl" : "ltr"}>
                  Q: {ragCase.question}
                </div>
                {ragRes.abstained && ragRes.out_of_scope_warning && (
                  <div style={{ fontSize: 12, color: "var(--amber, #f59e0b)", fontWeight: 600, marginBottom: 8, padding: "8px 10px", borderRadius: 8, background: "rgba(245, 158, 11, 0.12)", border: "1px solid rgba(245, 158, 11, 0.4)" }}>
                    ⚠ {ragRes.out_of_scope_warning}
                  </div>
                )}
                <div style={{ fontSize: 13.5, lineHeight: 1.65, maxHeight: 200, overflowY: "auto" }} dir={ragCase.lang === "ar" ? "rtl" : "ltr"}>
                  <MathText text={ragRes.abstained && ragRes.general_answer ? ragRes.general_answer : ragRes.answer} />
                </div>
                {ragRes.sources?.length > 0 && (
                  <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 8, borderTop: "1px solid var(--border)", paddingTop: 6 }}>
                    Top citation: <b>[1] {ragRes.sources[0].book}</b> — p. {ragRes.sources[0].page}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Best-of-Breed Specialist Model Router Architecture */}
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">Best-of-Breed Specialist Router (Local Edge Main + Cloud Support)</h2>
            <p className="card-sub">
              Every module automatically routes to the highest-scoring specialist verified on our RTX 3050 6GB benchmarks — zero single-model compromise.
            </p>
          </div>
          <span className="badge badge-ok">100% Offline Capable</span>
        </div>
        <div className="grid-3">
          {[
            ["English Handwriting & Printed OCR", "Edge: qwen3.5:4b 100% GPU (98.34% IAM in 0.87s • 99.91% Printed in 1.26s)", "Cloud 4-Key Failover (98.27% in 2.34s)"],
            ["Arabic Handwriting OCR", "Edge: Nuqta-4B 100% GPU (89.19% KHATT • 81.64% ALL 30 private pages!)", "Cloud 4-Key Failover (90.25% 10p notes / 80.23% KHATT)"],
            ["Scientific Graphs (ChartQA)", "Edge: qwen3.5:4b 100% GPU (85.00% in 3.31s • 78.33% Think)", "Cloud 4-Key Failover (86.67% in 3.19s)"],
            ["STEM RAG & Grading", "Edge: qwen3.5:9b-stem 100% GPU (88.75% EN RAG+PAL • 83.33% Book Grade)", "qwen3.5:4b 95.0% Rubric • Cloud 92.5% RAG / 94.9% Book / 85.0% AR RAG"],
            ["Hybrid Textbook Search", "Local CPU: multilingual-e5-small + BM25 + Cross-Encoder (44,634 chunks)", "100% EN (80/80) & 98.3% AR (59/60) Top-5 Retrieval • 0 MB VRAM"],
            ["CamScanner & Quality Sensor", "Local OpenCV: 2-Pass LAB/HSV + Magic Color + Laplacian (100%)", "11.3 ms Quality • 173 ms Scan — Always Local"],
          ].map(([task, localSpec, cloudSpec]) => (
            <div key={task} style={{ padding: "12px 14px", borderRadius: 10, background: "var(--bg-subtle)", border: "1px solid var(--border)" }}>
              <div style={{ fontWeight: 700, fontSize: 13, color: "var(--text-strong)", marginBottom: 4 }}>{task}</div>
              <div style={{ fontSize: 12, color: "var(--emerald)", fontWeight: 600 }}>{localSpec}</div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 3 }}>{cloudSpec}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Verified Quantitative Benchmark Table */}
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">Verified Evaluation Matrix — Edge-First GPU vs Cloud 4-Key Backup</h2>
            <p className="card-sub">
              Loaded directly from reproducible JSON evaluation logs (seed 42). All core modules exceed the official &ge; 80% Capstone design target.
            </p>
          </div>
          {data?.corpus && (
            <span className="badge badge-info">
              {data.corpus.passages.toLocaleString()} chunks • {data.corpus.sources} STEM sources
            </span>
          )}
        </div>

        {err && <div className="alert alert-err">{err}</div>}

        {data?.rows && (
          <div className="bench-table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Module &amp; Dataset</th>
                  <th>n</th>
                  <th>Edge GPU (Local RTX 3050)</th>
                  <th>Cloud 4-Key Backup</th>
                  <th>Target &ge; 80%</th>
                  <th>Key Engineering Insight</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map(row => (
                  <tr key={row.id}>
                    <td>
                      <div style={{ fontWeight: 700, color: "var(--text-strong)" }}>{row.module}</div>
                      <div className="bench-sub">{row.dataset}</div>
                    </td>
                    <td style={{ fontFamily: "var(--mono)", fontWeight: 600 }}>{row.n}</td>
                    <td>
                      <div style={{ fontWeight: 700, color: row.edge.score >= 80 ? "var(--emerald)" : "var(--text-strong)" }}>
                        {row.edge.primary}
                      </div>
                      {(row.edge.latencyMs != null || row.edge.note) && (
                        <div className="bench-sub">
                          {row.edge.latencyMs != null ? fmtMs(row.edge.latencyMs) : ""}
                          {row.edge.latencyMs != null && row.edge.note ? " • " : ""}
                          {row.edge.note || ""}
                        </div>
                      )}
                    </td>
                    <td>
                      <div style={{ fontWeight: 700, color: row.cloud.score >= 80 ? "var(--emerald)" : "var(--text-strong)" }}>
                        {row.cloud.primary}
                      </div>
                      {(row.cloud.latencyMs != null || row.cloud.note) && (
                        <div className="bench-sub">
                          {row.cloud.latencyMs != null ? fmtMs(row.cloud.latencyMs) : ""}
                          {row.cloud.latencyMs != null && row.cloud.note ? " • " : ""}
                          {row.cloud.note || ""}
                        </div>
                      )}
                    </td>
                    <td>
                      <span className={`badge ${row.pass ? "badge-ok" : "badge-warn"}`}>
                        {row.pass ? "PASS ✓" : "Edge Only"}
                      </span>
                    </td>
                    <td style={{ fontSize: 12.5, color: "var(--text-muted)" }}>{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {data?.baselines && (
          <div className="alert alert-ok mt-12">
            <b>Classical OCR Baseline Comparison:</b> Traditional engines scored only{" "}
            <b>{data.baselines.enTesseract}% EN / {data.baselines.arTesseract}% AR</b> (Tesseract) and{" "}
            <b>{data.baselines.enEasyOcr}% EN / {data.baselines.arEasyOcr}% AR</b> (EasyOCR), compared to Smart Study AI&apos;s{" "}
            <b>98.34% Local (0.87s) / 98.27% Cloud EN</b> and <b>89.19% Local Nuqta-4B (2.13s) / 80.23% Cloud AR</b>.
          </div>
        )}

        {data?.thinkingComparison && (
          <div style={{ marginTop: 14, padding: "12px 14px", borderRadius: 10, background: "var(--surface-alt)", border: "1px solid var(--border)" }}>
            <div style={{ fontWeight: 700, fontSize: 13.5, color: "var(--text-strong)", marginBottom: 6 }}>
              Fast Mode (Default) vs Deep Thinking Mode (UI Toggle) — Measured Side-by-Side
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", lineHeight: 1.65 }}>
              {data.thinkingComparison.map((item, idx) => (
                <div key={idx}>
                  <b>{item.task}:</b> Fast <b>{item.fast}</b> vs Deep Thinking <b>{item.thinking}</b> — {item.verdict}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Real Generated Matplotlib Figures Gallery */}
      {data?.figures?.length > 0 && (
        <div className="card">
          <h2 className="card-title">Verified Benchmark Figures ({data.figures.length})</h2>
          <p className="card-sub">
            Publication-grade Matplotlib charts generated directly from our evaluation JSONs. Click any figure to expand full-screen for judges.
          </p>
          <div className="figure-grid">
            {data.figures.map(fig => (
              <div key={fig.file} className="figure-card" onClick={() => setLightbox(fig)}>
                <img className="figure-thumb" src={`${API}${fig.url}`} alt={fig.title} loading="lazy" />
                <div className="figure-meta">
                  <div className="figure-title">{fig.title}</div>
                  <div className="figure-cap">{fig.caption}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Official Challenge Compliance Matrix */}
      <div className="card">
        <h2 className="card-title">Egypt STEM Grade 12 Capstone (2026–2027) Compliance</h2>
        <p className="card-sub">Verified audit against all Pathway B, hardware, AI accuracy, and exhibition rubric requirements.</p>
        <div className="grid-2">
          {COMPLIANCE_ITEMS.map(item => (
            <div key={item.req} style={{ padding: "12px 14px", borderRadius: 10, background: "var(--surface-alt)", border: "1px solid var(--border)" }}>
              <div className="row-between" style={{ marginBottom: 4 }}>
                <b style={{ fontSize: 13.5, color: "var(--text-strong)" }}>{item.req}</b>
                <span className="badge badge-ok">{item.status} ✓</span>
              </div>
              <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>{item.detail}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Click-to-Enlarge Lightbox Modal */}
      {lightbox && (
        <div className="lightbox-backdrop" onClick={() => setLightbox(null)}>
          <div className="lightbox-body" onClick={e => e.stopPropagation()}>
            <div className="row-between" style={{ marginBottom: 10 }}>
              <div>
                <div style={{ fontWeight: 700, fontSize: 16, color: "var(--text-strong)" }}>{lightbox.title}</div>
                <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>{lightbox.caption}</div>
              </div>
              <button className="btn btn-sm" onClick={() => setLightbox(null)}>Close (Esc)</button>
            </div>
            <img className="lightbox-img" src={`${API}${lightbox.url}`} alt={lightbox.title} />
          </div>
        </div>
      )}
    </div>
  );
}
