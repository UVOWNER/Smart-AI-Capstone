import { useState } from "react";

const API = "http://localhost:3001";

export default function OcrUploader() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [lang, setLang] = useState("en");
  const [text, setText] = useState("");
  const [question, setQuestion] = useState("");
  const [reference, setReference] = useState("");
  const [maxScore, setMaxScore] = useState(10);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState("");

  const takePicture = async () => {
  setLoading("cam");
  setStatus("Taking picture... this can take up to a minute on a weak connection.");
  try {
    const res = await fetch(`${API}/capture`);
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.error ?? `Error ${res.status}`);
    }
    const blob = await res.blob();
    setImage(new File([blob], "capture.jpg", { type: "image/jpeg" }));
    setStatus("");
  } catch (e) {
    setStatus(e.message);
  } finally {
    setLoading("");
  }
};

  const setImage = f => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setText("");
    setResult(null);
  };

  const getCamera = async () => {
    setStatus("");
    try {
      const res = await fetch(`${API}/api/camera/latest`, { cache: "no-store" });
      if (!res.ok) return setStatus("No camera image yet. Press the button on the Pico.");
      const blob = await res.blob();
      setImage(new File([blob], "camera.jpg", { type: "image/jpeg" }));
    } catch (e) {
      setStatus(`Error: ${e.message}`);
    }
  };

  const readText = async () => {
    if (!file) return;
    setLoading("ocr");
    setStatus("");
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("image", file);
      fd.append("lang", lang);
      const res = await fetch(`${API}/api/ocr`, { method: "POST", body: fd });
      const data = await res.json();
      setText(data.text || "");
      if (!data.text) setStatus(data.error ?? "No text detected");
    } catch (e) {
      setStatus(`Error: ${e.message}`);
    } finally {
      setLoading("");
    }
  };

  const evaluate = async () => {
    setLoading("eval");
    setStatus("");
    try {
      const res = await fetch(`${API}/api/evaluate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, question, reference, maxScore, lang }),
      });
      const data = await res.json();
      if (!res.ok) setStatus(data.error ?? "Evaluation failed");
      else setResult(data);
    } catch (e) {
      setStatus(`Error: ${e.message}`);
    } finally {
      setLoading("");
    }
  };

  const box = { width: "100%", marginTop: 8, boxSizing: "border-box" };

  return (
    <div style={{ maxWidth: 640, margin: "2rem auto", padding: "0 1rem" }}>
      <h2>Homework checker</h2>

      <label>Question / assignment</label>
      <textarea style={box} rows={2} value={question} onChange={e => setQuestion(e.target.value)} />
      <label>Reference answer or rubric (optional but recommended)</label>
      <textarea style={box} rows={3} value={reference} onChange={e => setReference(e.target.value)} />
      <label>
        Max score:{" "}
        <input type="number" min="1" value={maxScore} onChange={e => setMaxScore(e.target.value)} style={{ width: 70 }} />
      </label>

      <hr />
      <select value={lang} onChange={e => setLang(e.target.value)}>
        <option value="en">English</option>
        <option value="ar">Arabic</option>
      </select>{" "}
     <button onClick={takePicture} disabled={!!loading}>
        {loading === "cam" ? "Capturing..." : "Take picture"}
      </button>
      <input type="file" accept="image/*" onChange={e => e.target.files[0] && setImage(e.target.files[0])} />
      {preview && <img src={preview} alt="preview" style={{ maxWidth: "100%", marginTop: 12 }} />}

      <div style={{ marginTop: 8 }}>
        <button onClick={readText} disabled={!file || loading}>
          {loading === "ocr" ? "Reading..." : "1. Read handwriting"}
        </button>{" "}
        <button onClick={evaluate} disabled={!text.trim() || loading}>
          {loading === "eval" ? "Grading..." : "2. Evaluate"}
        </button>
      </div>

      <textarea
        style={box}
        rows={8}
        value={text}
        onChange={e => setText(e.target.value)}
        dir={lang === "ar" ? "rtl" : "ltr"}
        placeholder="Recognized text appears here. Fix any misread words before evaluating."
      />
      {status && <p style={{ color: "crimson" }}>{status}</p>}

      {result && (
        <div style={{ border: "1px solid #888", borderRadius: 8, padding: 12, marginTop: 12 }}>
          <h3>Score: {result.score} / {result.max_score}</h3>
          <p>{result.feedback}</p>
          {result.strengths?.length > 0 && (<><b>Strengths</b><ul>{result.strengths.map((s, i) => <li key={i}>{s}</li>)}</ul></>)}
          {result.improvements?.length > 0 && (<><b>To improve</b><ul>{result.improvements.map((s, i) => <li key={i}>{s}</li>)}</ul></>)}
          {result.reading_issues?.length > 0 && (<><b>Possible misreads (check the image)</b><ul>{result.reading_issues.map((s, i) => <li key={i}>{s}</li>)}</ul></>)}
        </div>
      )}
    </div>
  );
}