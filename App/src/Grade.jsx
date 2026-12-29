import { useEffect, useRef, useState } from "react";
import { API } from "./api";
import ImageEditor from "./ImageEditor";
import WebcamPanel from "./WebcamPanel";
import PhoneBridgePanel from "./PhoneBridgePanel";
import MathText from "./MathText";
import { pdfToBlobs } from "./pdfPages";

const rnd = () => Math.random().toString(36).slice(2);

async function postJson(url, body) {
  const r = await fetch(`${API}${url}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const d = await r.json();
  if (!r.ok) throw new Error(d.error ?? `Error ${r.status}`);
  return d;
}

export default function Grade({ active, mode = "teacher", onSaved, onAskTextbook }) {
  const isStudent = mode === "student";

  const [students, setStudents] = useState([]);
  const [assignments, setAssignments] = useState([]);
  const [studentId, setStudentId] = useState("");
  const [assignmentId, setAssignmentId] = useState("");
  const [newStudent, setNewStudent] = useState("");
  const [newA, setNewA] = useState(null);
  const [lang, setLang] = useState("en");
  const [pages, setPages] = useState([]);
  const [editing, setEditing] = useState(null);
  const [live, setLive] = useState(false);
  const [liveUrl, setLiveUrl] = useState(null);
  const [liveError, setLiveError] = useState("");
  const [camUrl, setCamUrl] = useState("");
  const [text, setText] = useState("");
  const [ocrEngine, setOcrEngine] = useState("");
  const [mcqResult, setMcqResult] = useState(null);
  const [mcqKey, setMcqKey] = useState("");
  const [evaluation, setAi] = useState(null);
  const [reviewed, setReviewed] = useState(false);
  const pageKey=JSON.stringify(pages.map(p=>[p.id,p.url]));
  const inputKey=JSON.stringify([studentId,assignmentId,text,lang,pageKey]);
  const currentKey=useRef(inputKey);
  const [gradedKey,setGradedKey]=useState(null);
  const ai=gradedKey===inputKey?evaluation:null;
  useEffect(()=>{
    currentKey.current=inputKey;
    setGradedKey(null); setAi(null); setReviewed(false);
  },[inputKey]);
  useEffect(()=>{setOcrEngine('');setText('');setMcqResult(null);},[pageKey]);
  const [final, setFinal] = useState({ score: 0, feedback: "" });
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState("");
  const [source, setSource] = useState("web"); // "web" (live hover), "phone", "esp"
  const [autoCrop, setAutoCrop] = useState(true);
  const [scanMode, setScanMode] = useState("color"); // "color" (Magic Color), "bw", "original"
  const [autoOrient, setAutoOrient] = useState(true);
  const [chartBusy, setChartBusy] = useState(null);
  const [maxQuality, setMaxQuality] = useState(true);
  const [flash, setFlash] = useState(false);
  const [rotate, setRotate] = useState(180);
  const [scanCount, setScanCount] = useState(3);
  const [scanning, setScanning] = useState(false);
  const [showHwDrawer, setShowHwDrawer] = useState(false);
  const [motorMs, setMotorMs] = useState(1000);
  const [servoDeg, setServoDeg] = useState(90);
  const [motorBusy, setMotorBusy] = useState(false);
  const [motorMsg, setMotorMsg] = useState({ text: "", ok: true });
  const stopScan = useRef(false);
  const webcamRef = useRef(null);

  const assignment = assignments.find(a => a.id === assignmentId);

  const captureQuery = () => {
    const p = new URLSearchParams({ rotate: String(rotate) });
    if (maxQuality) p.set("quality", "max");
    if (flash) p.set("flash", "1");
    return p.toString();
  };

  const captureOne = async () => {
    if (source === "web") {
      const b = await webcamRef.current?.grab?.();
      if (!b) throw new Error("Camera stream is not ready");
      return b;
    }
    const res = await fetch(`${API}/capture?${captureQuery()}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error ?? `Error ${res.status}`);
    return res.blob();
  };

  const scanAll = async () => {
    if(pages.length+scanCount>MAX_PAGES) return setStatus(`Limit: ${MAX_PAGES} pages. Reduce the batch size.`);
    if(!autoCrop) return setStatus('Enable automatic scanning for quality checks before turning pages.');
    setLive(false);
    setScanning(true);
    stopScan.current = false;
    try {
      for (let i = 0; i < scanCount; i++) {
        if (stopScan.current) break;
        setStatus(`Capturing page ${i + 1} of ${scanCount}...`);
        const good = await addPage(await captureOne());
        if(!good) throw new Error('Batch paused. Check the last photo before advancing.');
        if (i < scanCount - 1 && !stopScan.current) {
          setStatus(`Turning to page ${i + 2}...`);
          const r = await fetch(`${API}/turn`, { method: "POST" });
          const d = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(d.error ?? "Page turn failed");
          if (d.state === "stopped") stopScan.current = true;
          await new Promise(r2 => setTimeout(r2, 1500));
        }
      }
      setStatus(stopScan.current ? "Batch cancelled. Check motor status." : "Batch scan complete. Review pages, then transcribe.");
    } catch (e) {
      setStatus(e.message);
    } finally {
      setScanning(false);
    }
  };

  const stopScanning = () => stopMotors();

  const runTurnerAction = async (label, path, body) => {
    setMotorBusy(true);
    setMotorMsg({ text: `${label}...`, ok: true });
    try {
      const r = await fetch(`${API}${path}`, {
        method: "POST",
        headers: body ? { "Content-Type": "application/json" } : undefined,
        body: body ? JSON.stringify(body) : undefined,
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.error ?? `Error ${r.status}`);
      setMotorMsg({ text: d.state === "stopped" ? "Stopped." : `${label} done.`, ok: true });
    } catch (e) {
      setMotorMsg({ text: e.message, ok: false });
    } finally {
      setMotorBusy(false);
    }
  };

  const stopMotors = async () => {
    stopScan.current = true;
    try {
      const res=await fetch(`${API}/api/turner/stop`,{method:'POST',signal:AbortSignal.timeout(6500)});
      const data=await res.json().catch(()=>({}));
      if(!res.ok || data.ok!==true) throw new Error('Stop request not acknowledged. Use the physical cut-off.');
      const message='Stop request acknowledged. The arm may still return to rest. Verify the mechanism and use the physical cut-off if needed.';
      setMotorMsg({text:message,ok:false});setStatus(message);
    } catch(e) {
      const message='Stop unconfirmed. Check hardware immediately. '+e.message;
      setMotorMsg({text:message,ok:false});setStatus(message);
    }
  };

  useEffect(() => {
    if (isStudent) return;
    fetch(`${API}/api/students`).then(r => r.json()).then(setStudents).catch(() => setStatus("Cannot reach the server"));
    fetch(`${API}/api/assignments`).then(r => r.json()).then(setAssignments).catch(() => {});
  }, [isStudent]);

  useEffect(() => {
    if (!active || source !== "esp") return;
    fetch(`${API}/api/cam/status`, { cache: "no-store" })
      .then(r => r.json())
      .then(d => { if (d.cam_url) setCamUrl(d.cam_url); })
      .catch(() => {});
  }, [active, source]);

  useEffect(() => {
    if (!active || !live) { setLiveError(""); return; }
    let stop = false, last = null;
    const ctrl = new AbortController();
    setLiveError("");
    (async () => {
      while (!stop) {
        try {
          const r = await fetch(`${API}/preview?rotate=${rotate}`, { cache: "no-store", signal: ctrl.signal });
          if (r.status === 200) {
            const u = URL.createObjectURL(await r.blob());
            if (stop) { URL.revokeObjectURL(u); break; }
            setLiveUrl(u);
            setLiveError("");
            if (last) URL.revokeObjectURL(last);
            last = u;
          } else if (r.status !== 204) {
            const d = await r.json().catch(() => ({}));
            if (!stop) {
              if (d.cam_url) setCamUrl(d.cam_url);
              setLiveError(d.error || `ESP32-CAM preview failed (HTTP ${r.status}).`);
            }
          }
        } catch (e) {
          if (!stop && e.name !== "AbortError") setLiveError("Cannot reach local exhibition server for preview.");
        }
        await new Promise(r2 => setTimeout(r2, 800));
      }
    })();
    return () => { stop = true; ctrl.abort(); if (last) URL.revokeObjectURL(last); setLiveUrl(null); };
  }, [active,live,rotate]);

  const addStudent = async () => {
    if (!newStudent.trim()) return;
    try {
      const s = await postJson("/api/students", { name: newStudent });
      setStudents(l => [...l, s]);
      setStudentId(s.id);
      setNewStudent("");
    } catch (e) { setStatus(e.message); }
  };

  const addAssignment = async () => {
    try {
      const a = await postJson("/api/assignments", newA);
      setAssignments(l => [...l, a]);
      setAssignmentId(a.id);
      setNewA(null);
    } catch (e) { setStatus(e.message); }
  };

  const runAutoScan = async (blob, overrideMode = scanMode) => {
    const fd = new FormData();
    fd.append("image", blob, "page.jpg");
    fd.append("enhance", overrideMode === "original" ? "0" : "1");
    fd.append("mode", overrideMode);
    fd.append("auto_orient", autoOrient ? "1" : "0");
    const r = await fetch(`${API}/api/scan`, { method: "POST", body: fd });
    if (!r.ok) throw new Error("Auto-crop unavailable");
    const found = r.headers.get("x-scan-found") === "true";
    const method = r.headers.get("x-scan-method") || "none";
    const autoRot = r.headers.get("x-scan-auto-rotated") === "true";
    const ms = r.headers.get("x-scan-latency-ms") || "";
    let meta = {};
    try { meta = JSON.parse(r.headers.get("x-scan-meta") || "{}"); } catch {}
    const outBlob = await r.blob();
    return {
      blob: outBlob,
      found,
      method,
      autoRot,
      ms,
      recovered: !!meta.recovered,
      warnings: meta.quality?.warnings || [],
      quality: meta.quality || null,
      cornersNorm: meta.corners_norm || null,
      mode: overrideMode,
    };
  };

  const addPage = async (blob, { skipScan = false } = {}) => {
    if(pages.length >= MAX_PAGES) {setStatus(`Limit: ${MAX_PAGES} pages.`);return false;}
    const id = rnd();
    if (!autoCrop || skipScan) {
      setPages(p => p.length>=MAX_PAGES ? p : [
        ...p,
        {
          id, blob, url: URL.createObjectURL(blob),
          origBlob: blob, origUrl: URL.createObjectURL(blob),
          showOrig: false, scanInfo: "Original image", warnings: [], quality: null,
          cornersNorm: null, filterMode: "original", chart: null,
        },
      ]);
      return;
    }
    setStatus("Running CamScanner edge detection & shadow removal...");
    try {
      const scanned = await runAutoScan(blob);
      const rotTag = scanned.autoRot ? " • auto-rotated 90°" : "";
      const filterTag = scanned.mode === "color" ? "Magic Color" : scanned.mode === "bw" ? "Crisp B&W" : "Original";
      setPages(p => p.length>=MAX_PAGES ? p : [
        ...p,
        {
          id,
          blob: scanned.blob,
          url: URL.createObjectURL(scanned.blob),
          origBlob: blob,
          origUrl: URL.createObjectURL(blob),
          showOrig: false,
          scanInfo: scanned.found
            ? `Cropped (${scanned.method} • ${filterTag}${rotTag} • ${scanned.ms} ms)`
            : `Full frame enhanced (${filterTag}${rotTag} • ${scanned.ms} ms)`,
          warnings: scanned.warnings,
          quality: scanned.quality,
          cornersNorm: scanned.cornersNorm,
          filterMode: scanned.mode,
          chart: null,
        },
      ]);
      setStatus("");
      return scanned.quality?.ok && !scanned.recovered && scanned.found;
    } catch {
      setPages(p => p.length>=MAX_PAGES ? p : [
        ...p,
        {
          id, blob, url: URL.createObjectURL(blob),
          origBlob: blob, origUrl: URL.createObjectURL(blob),
          showOrig: false, scanInfo: "Scanner service offline (original kept)",
          warnings: [], quality: null, cornersNorm: null, filterMode: "original", chart: null,
        },
      ]);
    }
  };

  const quickReFilter = async (page, nextMode) => {
    if (!page.origBlob) return;
    setStatus(`Applying ${nextMode === "color" ? "Magic Color" : nextMode === "bw" ? "Crisp B&W" : "Original"}...`);
    try {
      const fd = new FormData();
      fd.append("image", page.origBlob, "page.jpg");
      fd.append("enhance", nextMode === "original" ? "0" : "1");
      fd.append("mode", nextMode);
      fd.append("auto_orient", autoOrient ? "1" : "0");
      if (page.cornersNorm) fd.append("corners", JSON.stringify(page.cornersNorm));
      const r = await fetch(`${API}/api/scan`, { method: "POST", body: fd });
      if (!r.ok) return;
      const outBlob = await r.blob();
      setPages(prev => prev.map(x => {
        if (x.id !== page.id) return x;
        URL.revokeObjectURL(x.url);
        return { ...x, blob: outBlob, url: URL.createObjectURL(outBlob), filterMode: nextMode, showOrig: false };
      }));
      setStatus("");
    } catch {}
  };

  const toggleOrig = id => setPages(p => p.map(x => (x.id === id ? { ...x, showOrig: !x.showOrig } : x)));

  const extractGraph = async page => {
    setChartBusy(page.id);
    setStatus("Extracting chart axes, values, and trend...");
    try {
      const fd = new FormData();
      fd.append("image", page.showOrig && page.origBlob ? page.origBlob : page.blob, "graph.jpg");
      const r = await fetch(`${API}/api/chart`, { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || d.error || `Error ${r.status}`);
      setPages(p => p.map(x => (x.id === page.id ? { ...x, chart: d } : x)));
      setStatus("");
    } catch (e) {
      setStatus(e.message);
    } finally {
      setChartBusy(null);
    }
  };

  const removePage = id =>
    setPages(p => {
      const g = p.find(x => x.id === id);
      if (g) { URL.revokeObjectURL(g.url); if (g.origUrl) URL.revokeObjectURL(g.origUrl); }
      return p.filter(x => x.id !== id);
    });

  const replacePage = (id, blob, meta) =>
    setPages(p => p.map(x => {
      if (x.id !== id) return x;
      URL.revokeObjectURL(x.url);
      return {
        ...x,
        blob,
        url: URL.createObjectURL(blob),
        cornersNorm: meta?.corners || x.cornersNorm,
        filterMode: meta?.mode || x.filterMode,
        showOrig: false,
        scanInfo: `Manual 4-corner warp (${meta?.mode || "color"}${meta?.rot ? ` • ${meta.rot}°` : ""})`,
      };
    }));

  const MAX_PAGES = 8;
  const addFiles = async fileList => {
    let count = pages.length;
    const notes = [];
    for (const f of fileList) {
      const room = MAX_PAGES - count;
      if (room <= 0) { notes.push(`Page limit (${MAX_PAGES}) reached.`); break; }
      if (f.type === "application/pdf" || /\.pdf$/i.test(f.name)) {
        try {
          const { blobs, total } = await pdfToBlobs(f, {
            maxPages: room,
            onProgress: (i, n) => setStatus(`Rendering ${f.name}: page ${i} of ${n}...`),
          });
          for (const b of blobs) await addPage(b);
          count += blobs.length;
          if (total > blobs.length) notes.push(`${f.name}: used first ${blobs.length} of ${total} pages.`);
        } catch (e) {
          notes.push(e.name === "PasswordException" ? `${f.name} is password-protected.` : `Could not read ${f.name}: ${e.message}`);
        }
      } else {
        await addPage(f);
        count++;
      }
    }
    if (notes.length) setStatus(notes.join(" "));
  };

  const takePicture = async () => {
    setLive(false);
    setBusy("cam");
    setStatus("Capturing from ESP32-CAM...");
    try {
      const res = await fetch(`${API}/capture?${captureQuery()}`);
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error ?? `Error ${res.status}`);
      await addPage(await res.blob());
      setStatus("");
    } catch (e) { setStatus(e.message); }
    finally { setBusy(""); }
  };

  const gradeMcqSheet = async () => {
    if (!pages.length || busy) return;
    setBusy("mcq"); setStatus("Reading handwritten marks (4B) & solving each MCQ locally (9B)..."); setMcqResult(null);
    try {
      const fd = new FormData();
      pages.forEach((p, i) => fd.append("images", p.origBlob || p.blob, `page${i + 1}.jpg`));
      fd.append("answer_key", mcqKey.trim());
      fd.append("lang", lang);
      const res = await fetch(`${API}/api/grade-mcq-sheet`, { method: "POST", body: fd });
      const d = await res.json();
      if (!res.ok) throw new Error(d.detail || d.error || `Error ${res.status}`);
      setMcqResult(d);
      const summary = (d.items || []).map(it =>
        `Q${it.q}: Student marked ${it.student_choice} | Correct: ${it.correct_choice} (${it.is_correct ? "Correct" : "Wrong"})\n  ${it.question}\n  ${it.explanation || ""}`
      ).join("\n\n");
      setText(summary);
      setOcrEngine(`MCQ Vision (${d.vision_model})${d.solver_model ? ` + ${d.solver_model}` : " + Key"}`);
      setStatus("");
    } catch (e) { setStatus(e.message); }
    finally { setBusy(""); }
  };

  const updateMcqItem = (idx, patch) => {
    setMcqResult(prev => {
      if (!prev) return prev;
      const items = prev.items.map((it, i) => {
        if (i !== idx) return it;
        const next = { ...it, ...patch };
        next.is_correct = ["A","B","C","D"].includes(next.student_choice) && next.student_choice === next.correct_choice;
        return next;
      });
      const score = items.filter(it => it.is_correct).length;
      return { ...prev, items, score, pct: Math.round((1000 * score) / Math.max(1, items.length)) / 10 };
    });
  };

  const readText = async () => {
    if (pages.some(p=>!p.quality?.ok) && !window.confirm('One or more photos failed quality checks or are unverified. Read them anyway?')) return;
    setBusy("ocr"); setStatus(""); setAi(null);
    try {
      const fd = new FormData();
      pages.forEach((p, i) => fd.append("images", p.blob, `page${i + 1}.jpg`));
      fd.append("lang", lang);
      const res = await fetch(`${API}/api/ocr`, { method: "POST", body: fd });
      const d = await res.json();
      if(currentKey.current!==inputKey) return setStatus('The input changed. Please read it again.');
      setText(d.text || "");
      setOcrEngine(d.engine || "");
      if (!d.text) setStatus(d.error ?? "No text detected");
    } catch (e) { setStatus(e.message); }
    finally { setBusy(""); }
  };

  const evaluate = async () => {
    setBusy("eval"); setStatus("");
    try {
      const d = await postJson("/api/evaluate", {
        text, lang,
        question: assignment.question,
        reference: assignment.reference,
        maxScore: assignment.maxScore,
      });
      if(currentKey.current!==inputKey) return setStatus('Input changed. Grade the revised answer again.');
      setGradedKey(inputKey);
      setAi(d);
      setFinal({ score: d.score, feedback: d.feedback });
      setReviewed(false);
    } catch (e) { setStatus(e.message); }
    finally { setBusy(""); }
  };

  const saveResult = async () => {
    if(!ai || currentKey.current!==gradedKey) return setStatus('Grade this submission before saving.');
    if(final.score==='' || +final.score < 0 || +final.score>ai.max_score) return setStatus('Check the final score.');
    setBusy("save"); setStatus("");
    try {
      const fd = new FormData();
      pages.forEach((p, i) => fd.append("pages", p.blob, `page${i + 1}.jpg`));
      fd.append("data", JSON.stringify({ studentId, assignmentId, lang, text, ai, final, reviewed }));
      const res = await fetch(`${API}/api/submissions`, { method: "POST", body: fd });
      const d = await res.json();
      if (!res.ok) throw new Error(d.error ?? "Save failed");
      pages.forEach(p => { URL.revokeObjectURL(p.url); if (p.origUrl) URL.revokeObjectURL(p.origUrl); });
      setPages([]); setText(""); setAi(null); setFinal({ score: 0, feedback: "" }); setReviewed(false);
      setStatus("Saved ✓ Ready for the next student.");
      onSaved?.();
    } catch (e) { setStatus(e.message); }
    finally { setBusy(""); }
  };

  const ready = studentId && assignmentId;

  return (
    <div>
      {/* Teacher-only Step 1: Student & Assignment Context */}
      {!isStudent && (
        <div className="card">
          <h2 className="card-title">1. Student &amp; Assignment</h2>
          <p className="card-sub">Select or create the student and assignment rubric before evaluating scanned work.</p>
          <div className="grid-2">
            <div>
              <label className="field-label">Student</label>
              <select className="select" value={studentId} onChange={e => setStudentId(e.target.value)}>
                <option value="">Choose student...</option>
                {students.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
              </select>
              <div className="row-wrap mt-8">
                <input className="input" style={{ flex: 1 }} placeholder="Add new student name"
                  value={newStudent} onChange={e => setNewStudent(e.target.value)} />
                <button className="btn btn-sm" onClick={addStudent}>+ Add</button>
              </div>
            </div>

            <div>
              <label className="field-label">Assignment</label>
              <select className="select" value={assignmentId} onChange={e => setAssignmentId(e.target.value)}>
                <option value="">Choose assignment...</option>
                {assignments.map(a => <option key={a.id} value={a.id}>{a.title} (/{a.maxScore})</option>)}
              </select>
              {!newA && (
                <button className="btn btn-sm mt-8" onClick={() => setNewA({ title: "", question: "", reference: "", maxScore: 10 })}>
                  + New assignment
                </button>
              )}
            </div>
          </div>

          {newA && (
            <div className="card mt-12" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
              <div className="grid-2">
                <div>
                  <label className="field-label">Title</label>
                  <input className="input" placeholder="e.g. Physics Quiz 3 — Kinematics" value={newA.title}
                    onChange={e => setNewA({ ...newA, title: e.target.value })} />
                </div>
                <div>
                  <label className="field-label">Max Score</label>
                  <input className="input" type="number" min="1" value={newA.maxScore}
                    onChange={e => setNewA({ ...newA, maxScore: e.target.value })} />
                </div>
              </div>
              <div className="mt-8">
                <label className="field-label">Question / Prompt</label>
                <textarea className="textarea" rows={2} placeholder="Question text..."
                  value={newA.question} onChange={e => setNewA({ ...newA, question: e.target.value })} />
              </div>
              <div className="mt-8">
                <label className="field-label">Reference Answer / Rubric (recommended)</label>
                <textarea className="textarea" rows={3} placeholder="Key steps and expected answer..."
                  value={newA.reference} onChange={e => setNewA({ ...newA, reference: e.target.value })} />
              </div>
              <div className="row-wrap mt-8">
                <button className="btn btn-primary btn-sm" onClick={addAssignment}>Save assignment</button>
                <button className="btn btn-ghost btn-sm" onClick={() => setNewA(null)}>Cancel</button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Step 2: Smart CamScanner Capture & Upload */}
      <div className="card">
        <div className="row-between">
          <div>
            <h2 className="card-title">{isStudent ? "Smart Study Scanner & Graph Reader" : "2. Smart CamScanner Capture"}</h2>
            <p className="card-sub">
              {isStudent
                ? "Snap handwritten notes, textbook problems, or graphs — auto-crops, removes shadows, transcribes, and sends straight to Ask Textbook."
                : "Live green border hover, automatic perspective warp, shadow-free Magic Color, quality check, and optional ESP32-CAM + Pico batch scanning."}
            </p>
          </div>
          <select className="select-compact" value={lang} onChange={e => setLang(e.target.value)}>
            <option value="en">Language: English</option>
            <option value="ar">Language: Arabic</option>
          </select>
        </div>

        {/* Source Pills */}
        <div className="row-wrap">
          <button className={`btn btn-sm ${source === "web" ? "btn-primary" : "btn-ghost"}`}
            onClick={() => { setLive(false); setSource("web"); }}>
            Live CamScanner Hover
          </button>
          <button className={`btn btn-sm ${source === "phone" ? "btn-primary" : "btn-ghost"}`}
            onClick={() => { setLive(false); setSource("phone"); }}>
            Phone Instant Scan
          </button>
          {!isStudent && (
            <button className={`btn btn-sm ${source === "esp" ? "btn-primary" : "btn-ghost"}`}
              onClick={() => setSource("esp")}>
              ESP32-CAM Hardware
            </button>
          )}
          <label className="btn btn-sm btn-ghost" style={{ cursor: "pointer" }}>
            Upload Images / PDF
            <input type="file" accept="image/*,application/pdf" multiple style={{ display: "none" }}
              onChange={e => { addFiles([...e.target.files]); e.target.value = ""; }} />
          </label>
        </div>

        {/* CamScanner Options */}
        <div className="row-wrap mt-12" style={{ fontSize: 13 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={autoCrop} onChange={e => setAutoCrop(e.target.checked)} />
            Auto-crop page
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <input type="checkbox" checked={autoOrient} onChange={e => setAutoOrient(e.target.checked)} disabled={!autoCrop} />
            Auto-rotate sideways
          </label>
          <select className="select-compact" value={scanMode} onChange={e => setScanMode(e.target.value)} disabled={!autoCrop}>
            <option value="color">Filter: Magic Color (Shadow-Free)</option>
            <option value="bw">Filter: Crisp B&amp;W</option>
            <option value="original">Filter: Original Color</option>
          </select>
        </div>

        {/* Active Camera Input */}
        {active && source === "web" && <WebcamPanel ref={webcamRef} onCapture={addPage} />}

        {source === "phone" && (
          <div>
            <PhoneBridgePanel active={active && source === "phone"} onPhoto={blob => addPage(blob)} />
            <div className="mt-8" style={{ textAlign: "center" }}>
              <label className="btn btn-ghost btn-sm" style={{ cursor: "pointer" }}>
                Or choose a saved photo from this laptop
                <input type="file" accept="image/*" capture="environment" multiple style={{ display: "none" }}
                  onChange={e => { addFiles([...e.target.files]); e.target.value = ""; }} />
              </label>
            </div>
          </div>
        )}

        {source === "esp" && !isStudent && (
          <div className="mt-12 card" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
            <div className="row-wrap">
              <button className="btn btn-sm" onClick={() => setLive(v => !v)}>{live ? "Stop Live Preview" : "Start Live Preview"}</button>
              <button className="btn btn-primary btn-sm" onClick={takePicture} disabled={busy === "cam"}>
                {busy === "cam" ? "Capturing..." : "Capture High-Res"}
              </button>
              <select className="select-compact" value={rotate} onChange={e => setRotate(Number(e.target.value))}>
                <option value={0}>Rotate 0°</option>
                <option value={90}>Rotate 90°</option>
                <option value={180}>Rotate 180°</option>
                <option value={270}>Rotate 270°</option>
              </select>
              <label style={{ fontSize: 13 }}><input type="checkbox" checked={maxQuality} onChange={e => setMaxQuality(e.target.checked)} /> UXGA Max</label>
              <label style={{ fontSize: 13 }}><input type="checkbox" checked={flash} onChange={e => setFlash(e.target.checked)} /> Flash LED</label>
            </div>
            {camUrl && (
              <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 6 }}>
                Camera address: <code>{camUrl}</code> · Run <code>CONNECT_CAM.bat</code> to auto-find or change IP.
              </div>
            )}
            {live && (
              <div className="mt-8">
                {liveError && <div className="alert alert-warn" style={{ marginBottom: 8 }}>{liveError}</div>}
                {liveUrl ? <img src={liveUrl} alt="ESP32 preview" style={{ maxWidth: "100%", borderRadius: 8 }} /> : (!liveError && <p>Connecting to ESP32-CAM...</p>)}
              </div>
            )}
          </div>
        )}

        {/* Teacher-only Optional Page Turner Quick Drawer */}
        {!isStudent && (
          <div className="mt-12">
            <button className="btn btn-ghost btn-sm" onClick={() => setShowHwDrawer(v => !v)}>
              {showHwDrawer ? "▾ Hide Automated Page Turner Batch Controls" : "▸ Show Automated Page Turner Batch Controls"}
            </button>
            {showHwDrawer && (
              <div className="card mt-8" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
                <div className="row-wrap">
                  <span>Auto-scan</span>
                  <input className="input" type="number" min="1" max="8" value={scanCount} style={{ width: 64 }} disabled={scanning}
                    onChange={e => setScanCount(Math.max(1, Math.min(8, Number(e.target.value) || 1)))} />
                  <span>pages</span>
                  {!scanning
                    ? <button className="btn btn-primary btn-sm" onClick={scanAll}>Start Auto-Scan</button>
                    : <button className="btn btn-danger btn-sm" onClick={stopScanning}>Stop</button>}
                  <button className="btn btn-sm" onClick={() => runTurnerAction("Page turn", "/turn")} disabled={motorBusy || scanning}>Turn 1 page</button>
                  <button className="btn btn-danger btn-sm" onClick={stopMotors}>Request stop</button>
                </div>
                <div className="row-wrap mt-8" style={{ fontSize: 13 }}>
                  <label>Motor (ms):
                    <input className="input" type="number" min="1" max="3000" step="1" value={motorMs} style={{ width: 84, marginLeft: 6, display: "inline-block" }}
                      onChange={e => setMotorMs(Math.max(1, Math.min(3000, Number(e.target.value) || 1)))} />
                  </label>
                  <button className="btn btn-sm" onClick={() => runTurnerAction(`Motor ${motorMs}ms`, "/api/turner/motor", { ms: motorMs })} disabled={motorBusy || scanning}>Run</button>
                  <label style={{ marginLeft: 8 }}>Servo: <b>{servoDeg}°</b>
                    <input type="range" min="0" max="180" value={servoDeg} onChange={e => setServoDeg(Number(e.target.value))} style={{ marginLeft: 6 }} />
                  </label>
                  <button className="btn btn-sm" onClick={() => runTurnerAction(`Servo ${servoDeg}°`, "/api/turner/servo", { angle: servoDeg })} disabled={motorBusy || scanning}>Move</button>
                </div>
                {motorMsg.text && <div className={`alert ${motorMsg.ok ? "alert-ok" : "alert-err"}`}>{motorMsg.text}</div>}
              </div>
            )}
          </div>
        )}

        {/* Scanned Pages Gallery */}
        {pages.map((p, i) => (
          <div key={p.id} className="card mt-12" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
            <div className="row-between">
              <div className="row-wrap">
                <b>Page {i + 1}</b>
                {p.scanInfo && <span className="badge badge-info">{p.scanInfo}</span>}
                {p.quality && (
                  <span className={`badge ${p.quality.ok ? "badge-ok" : "badge-warn"}`}>
                    Sharpness: {Math.round(p.quality.sharpness_laplacian ?? p.quality.blur_score ?? 0)} • Brightness: {Math.round(p.quality.mean_brightness ?? p.quality.brightness ?? 0)}
                  </span>
                )}
              </div>
              <div className="row-wrap">
                <button className="btn btn-sm" onClick={() => setEditing(p.id)}>Adjust 4 Corners / Rotate</button>
                <select className="select-compact" value={p.filterMode || "color"} onChange={e => quickReFilter(p, e.target.value)}>
                  <option value="color">Magic Color</option>
                  <option value="bw">Crisp B&amp;W</option>
                  <option value="original">Original</option>
                </select>
                {p.origUrl && (
                  <button className="btn btn-ghost btn-sm" onClick={() => toggleOrig(p.id)}>
                    {p.showOrig ? "Show Scanned" : "Before / After"}
                  </button>
                )}
                <button className="btn btn-sm" onClick={() => extractGraph(p)} disabled={chartBusy === p.id}>
                  {chartBusy === p.id ? "Analyzing..." : "Extract Graph"}
                </button>
                <button className="btn btn-ghost btn-sm" onClick={() => removePage(p.id)}>Remove</button>
              </div>
            </div>

            {p.warnings?.length > 0 && (
              <div className="alert alert-warn">Quality warning: {p.warnings.join(" • ")}</div>
            )}

            {editing === p.id ? (
              <ImageEditor
                origBlob={p.origBlob || p.blob}
                src={p.origUrl || p.url}
                initialCorners={p.cornersNorm}
                initialMode={p.filterMode || "color"}
                onDone={(b, meta) => { replacePage(p.id, b, meta); setEditing(null); }}
                onCancel={() => setEditing(null)}
              />
            ) : (
              <img
                src={p.showOrig && p.origUrl ? p.origUrl : p.url}
                alt={`Page ${i + 1}`}
                style={{ maxWidth: "100%", maxHeight: 560, objectFit: "contain", borderRadius: 8, marginTop: 10, display: "block", border: "1px solid var(--border)" }}
              />
            )}

            {p.chart && (
              <div className="card mt-12" style={{ marginBottom: 0 }}>
                <div className="row-between">
                  <b>Graph: {p.chart.title || p.chart.chart_type}</b>
                  <span className="badge badge-ok">{p.chart.chart_type} • {Math.round(p.chart.latency_ms || 0)} ms</span>
                </div>
                <div style={{ fontSize: 13, marginTop: 6 }}>
                  <b>X-axis:</b> {p.chart.x_axis} &nbsp;|&nbsp; <b>Y-axis:</b> {p.chart.y_axis}
                </div>
                <div style={{ fontSize: 13.5, marginTop: 6 }}><b>Suggested trend:</b> {p.chart.trend_summary}</div>
                <p className="card-sub">Check the labels, years and sample values against the source graph. The reader may infer missing labels incorrectly.</p>
                <details style={{ marginTop: 8, fontSize: 12 }}>
                  <summary style={{ cursor: "pointer", color: "var(--primary)", fontWeight: 600 }}>Inspect sampled points · check against the image</summary>
                  <pre style={{ whiteSpace: "pre-wrap", fontSize: 11.5, maxHeight: 220, overflow: "auto", background: "var(--surface-alt)", padding: 10, borderRadius: 8 }}>
                    {JSON.stringify(p.chart, null, 2)}
                  </pre>
                </details>
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Step 3: OCR Transcription & Evaluation / Ask Textbook */}
      <div className="card">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <h2 className="card-title" style={{ margin: 0 }}>{isStudent ? "Extracted Text & Textbook Lookup" : "3. Transcribe, Grade & Save"}</h2>
          {ocrEngine && <span className="badge badge-info">OCR: {ocrEngine}</span>}
        </div>
        <div className="row-wrap">
          <button className="btn btn-primary" onClick={readText} disabled={!pages.length || !!busy}>
            {busy === "ocr" ? "Reading handwriting..." : "1. Read Handwriting (OCR)"}
          </button>
          <button className="btn btn-emerald" onClick={gradeMcqSheet} disabled={!pages.length || !!busy}
            title="Detect pen-marked MCQ choices (slash/circle/X) and solve automatically without needing an answer key">
            {busy === "mcq" ? "Reading marks & solving MCQs..." : "Grade MCQ Sheet (Auto-Read & Solve)"}
          </button>
          {!isStudent && (
            <button className="btn btn-emerald" onClick={evaluate} disabled={!text.trim() || !ready || !!busy}>
              {busy === "eval" ? "Grading against textbooks..." : "2. Evaluate Answer"}
            </button>
          )}
          {onAskTextbook && (
            <button className={`btn ${isStudent ? "btn-emerald" : "btn-ghost"}`}
              onClick={() => onAskTextbook(text, lang)} disabled={!text.trim() || !!busy}>
              Ask Textbook about this →
            </button>
          )}
        </div>

        {!isStudent && !ready && text && (
          <div className="alert alert-warn">Select a student and an assignment in Step 1 to run automated grading.</div>
        )}

        <div className="mt-8" style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <input
            className="input"
            style={{ flex: 1, minWidth: 220, fontSize: 12.5, padding: "6px 10px" }}
            value={mcqKey}
            onChange={e => setMcqKey(e.target.value)}
            placeholder="Optional MCQ Answer Key (leave blank for AI to solve on its own — e.g. 1A 2A 3C 4D...)"
          />
        </div>

        {(busy === "ocr" || busy === "eval" || busy === "mcq") && (
          <div className="skeleton-stack">
            <div className="skeleton-line" style={{ width: "84%" }} />
            <div className="skeleton-line" style={{ width: "68%" }} />
            <div className="skeleton-line" style={{ width: "52%" }} />
          </div>
        )}

        <textarea
          className="textarea mt-12"
          rows={7}
          value={text}
          onChange={e => setText(e.target.value)}
          dir={lang === "ar" ? "rtl" : "ltr"}
          placeholder="Recognized handwriting appears here. You can edit any misread symbol before grading or asking the textbook."
        />

        {status && (
          <div className={`alert ${status.startsWith("Saved") ? "alert-ok" : "alert-warn"}`}>{status}</div>
        )}

        {mcqResult && (
          <div className="card mt-16" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
            <div className="row-between" style={{ marginBottom: 10 }}>
              <div className="row-wrap">
                <h3 style={{ margin: 0, color: "var(--text-strong)" }}>
                  MCQ Sheet Score: {mcqResult.score} / {mcqResult.total} ({mcqResult.pct}%)
                </h3>
                <span className={`badge ${mcqResult.mode === "answer_key" ? "badge-ok" : "badge-info"}`}>
                  {mcqResult.mode === "answer_key" ? "Checked vs Teacher Key" : "AI Self-Solved (No Answer Key)"}
                </span>
              </div>
              {mcqResult.latency_ms && <span className="badge badge-info">{(mcqResult.latency_ms / 1000).toFixed(1)} s</span>}
            </div>

            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid var(--border)", textAlign: "left", color: "var(--text-muted)" }}>
                    <th style={{ padding: "6px 8px" }}>#</th>
                    <th style={{ padding: "6px 8px" }}>Question &amp; Derivation</th>
                    <th style={{ padding: "6px 8px", textAlign: "center" }}>Marked</th>
                    <th style={{ padding: "6px 8px", textAlign: "center" }}>Correct</th>
                    <th style={{ padding: "6px 8px", textAlign: "center" }}>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {(mcqResult.items || []).map((it, idx) => (
                    <tr key={it.q} style={{ borderBottom: "1px solid var(--border)" }}>
                      <td style={{ padding: "8px", fontWeight: 700, verticalAlign: "top" }}>{it.q}</td>
                      <td style={{ padding: "8px", verticalAlign: "top" }}>
                        <div style={{ fontWeight: 600, color: "var(--text-strong)" }}>{it.question}</div>
                        {it.explanation && (
                          <div style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 3 }}>{it.explanation}</div>
                        )}
                      </td>
                      <td style={{ padding: "8px", textAlign: "center", verticalAlign: "top" }}>
                        <select className="select-compact" value={it.student_choice} onChange={e => updateMcqItem(idx, { student_choice: e.target.value })}>
                          {["A","B","C","D","NONE"].map(opt => <option key={opt} value={opt}>{opt === "NONE" ? "—" : opt}</option>)}
                        </select>
                      </td>
                      <td style={{ padding: "8px", textAlign: "center", verticalAlign: "top" }}>
                        <select className="select-compact" value={it.correct_choice} onChange={e => updateMcqItem(idx, { correct_choice: e.target.value })}>
                          {["A","B","C","D","NONE"].map(opt => <option key={opt} value={opt}>{opt === "NONE" ? "?" : opt}</option>)}
                        </select>
                      </td>
                      <td style={{ padding: "8px", textAlign: "center", verticalAlign: "top" }}>
                        <span className={`badge ${it.is_correct ? "badge-ok" : "badge-err"}`}>
                          {it.is_correct ? "✓ Correct" : "✗ Wrong"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {ai && !isStudent && (
          <div className="card mt-16" style={{ background: "var(--surface-alt)", marginBottom: 0 }}>
            <div className="row-between">
              <div className="row-wrap">
                <h3 style={{ margin: 0, color: "var(--text-strong)" }}>AI Grade: {ai.score} / {ai.max_score}</h3>
                <span className={`badge ${ai.rag ? "badge-ok" : "badge-warn"}`}>
                  {ai.rag ? "Textbook retrieval enabled" : "Direct Rubric Evaluation"}
                </span>
                {ai.think_mode && <span className="badge badge-info">Deep Thinking</span>}
                {ai.pal_verified && <span className="badge badge-ok">Calculator output</span>}
              </div>
              {ai.latency_ms && <span className="badge badge-info">{Math.round(ai.latency_ms)} ms</span>}
            </div>

            {ai.reading_issues?.length > 0 && (
              <div className="alert alert-warn"><b>Possible OCR ambiguity:</b> {ai.reading_issues.join("; ")}</div>
            )}

            {(ai.strengths?.length > 0 || ai.improvements?.length > 0) && (
              <div className="grid-2 mt-12">
                {ai.strengths?.length > 0 && (
                  <div style={{ padding: "10px 12px", borderRadius: 10, background: "var(--emerald-soft)", border: "1px solid color-mix(in srgb, var(--emerald) 28%, transparent)" }}>
                    <div style={{ fontWeight: 700, fontSize: 12.5, color: "var(--emerald)", marginBottom: 4 }}>Strengths</div>
                    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13 }}>
                      {ai.strengths.map((s, idx) => <li key={idx}><MathText text={s} inline /></li>)}
                    </ul>
                  </div>
                )}
                {ai.improvements?.length > 0 && (
                  <div style={{ padding: "10px 12px", borderRadius: 10, background: "var(--amber-soft)", border: "1px solid color-mix(in srgb, var(--amber) 28%, transparent)" }}>
                    <div style={{ fontWeight: 700, fontSize: 12.5, color: "var(--amber)", marginBottom: 4 }}>To Improve</div>
                    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13 }}>
                      {ai.improvements.map((s, idx) => <li key={idx}><MathText text={s} inline /></li>)}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {ai.sources?.length > 0 && (
              <details style={{ marginTop: 10, fontSize: 13 }}>
                <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--primary)" }}>
                  Retrieved textbook passages ({ai.sources.length})
                </summary>
                <ul style={{ paddingLeft: 18, marginTop: 6 }}>
                  {ai.sources.map(s => (
                    <li key={s.ref}><b>[{s.ref}] {s.book}</b> — PDF p. {s.page}</li>
                  ))}
                </ul>
              </details>
            )}

            <div className="mt-12" style={{ borderTop: "1px solid var(--border)", paddingTop: 12 }}>
              <label className="field-label">Teacher Final Score (out of {ai.max_score})</label>
              <input className="input" type="number" min="0" max={ai.max_score} step="0.5" value={final.score}
                onChange={e => setFinal({ ...final, score: e.target.value })} style={{ width: 120 }} />

              <label className="field-label mt-8">Constructive Feedback (Editable)</label>
              <textarea className="textarea" rows={4} value={final.feedback} dir={lang === "ar" ? "rtl" : "ltr"}
                onChange={e => setFinal({ ...final, feedback: e.target.value })} />
              {final.feedback?.trim() && (
                <div className="mt-8" style={{ padding: "10px 12px", borderRadius: 10, background: "var(--surface)", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: 0.4, marginBottom: 4 }}>
                    Formatted Student Preview (Math &amp; Citations)
                  </div>
                  <MathText text={final.feedback} dir={lang === "ar" ? "rtl" : "ltr"} />
                </div>
              )}

              <div className="row-between mt-12">
                <label style={{ fontSize: 13.5, display: "inline-flex", alignItems: "center", gap: 6 }}>
                  <input type="checkbox" checked={reviewed} onChange={e => setReviewed(e.target.checked)} />
                  Reviewed and approved by teacher
                </label>
                <button className="btn btn-primary" onClick={saveResult} disabled={!!busy}>
                  {busy === "save" ? "Saving..." : "3. Save Submission"}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
