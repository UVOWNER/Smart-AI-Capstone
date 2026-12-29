# Smart Study AI — Bilingual Offline STEM Grading & Textbook Tutor

**STEM Gharbiya • Grade 12 Capstone (2026–2027) • Group 19-310 • Pathway B (Educational Environment)**  
*Team:* Mohamed R. Shaaban · Yahya Mohamed · Saeed A. Nafea

A **100% local, privacy-preserving, bilingual (English & Arabic) STEM grading assistant** and **Hybrid RAG textbook tutor** running completely offline on a single RTX 3050 (6 GB VRAM) laptop, integrated with **Zero-Arduino IoT hardware** (**ESP32-CAM OV2640** + **Raspberry Pi Pico 2 W**).

---

## Key Features

- **Step-by-Step Hybrid Rubric Grading (`rag/marking.py`):** Evaluates conceptual reasoning (law & substitution) using local `Qwen3.5:4B`, while deterministic Python (`Decimal` + bilingual unit aliases) independently verifies final numbers and units and sums marks — keeping the teacher in full control (`Human-in-the-Loop`).
- **Optical CamScanner & Quality Gate (`rag/scanner.py`, `rag/quality.py`):** Polar-angle 4-corner perspective warp (`arctan2`), convexity validation, **Magic Color** illumination-division shadow removal, and `< 30 ms` blur/blank/exposure gating.
- **Bilingual Handwriting OCR:** Local `Qwen3.5:4B` (English) and `Nuqta-Arabic-OCR-4B` (Arabic) with an editable transcription review pane.
- **MCQ Sheet Optical Mark Reader & Self-Solver (`rag/mcq_sheet.py`):** Detects handwritten pen marks (slashes/X/circles) over printed MCQ choices in overlapping high-res bands and grades automatically using `Qwen3.5:9B-STEM` (with or without a teacher answer key).
- **Instant Phone Snap Bridge (`server/phoneBridge.js`, `App/src/PhoneBridgePanel.jsx`):** Local QR-code bridge (`port 3012`, session-token protected) that streams smartphone photos straight into Teacher and Student Scan panels over local Wi-Fi/Hotspot with zero cloud upload.
- **Hybrid STEM Textbook Tutor (`rag/retriever.py`, `rag/app.py`):** Dense embeddings (`intfloat/multilingual-e5-small`) + `BM25` + Reciprocal Rank Fusion + CPU Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) + `Qwen3.5:9B-STEM` + PAL Python math verification across **54,654 indexed passages from 23 STEM textbooks & Learning Outcomes** (including *Campbell Biology, 12th Edition*, *Serway*, *Giancoli*, *Halliday*, *Zumdahl*, *Stewart Calculus*, and *Hibbeler*).
- **Zero-Arduino IoT Hardware (`hardware/README.md`, `server/cam.js`, `server/pico.js`):** Wireless **ESP32-CAM** live preview & UXGA capture (`CONNECT_CAM.bat` auto-discovery) + **Raspberry Pi Pico 2 W** MicroPython page-turner controller (`CONNECT_PICO.bat`).

---

## Audited Benchmark Results (`EXHIBITION_PACKAGE/Evidence/verified.json`)

All trials ran **100% locally (`edge_only`, `from_cache=False`)** and are cryptographically verifiable offline via `VERIFY_RESULTS.bat` (`eval/audit_exhibition.py --verify`):

| Benchmark | Score (`k / n`) | Accuracy | Median Latency | p95 Latency |
|---|---:|---:|---:|---:|
| **Short Explanations (AI-only, EN + AR)** | 21 / 24 | **87.50%** | 2.06 s | 2.78 s |
| **Numerical Dev Set — Model-Only Baseline** | 91 / 100 | 91.00% | 2.60 s | 50.80 s |
| **Numerical Dev Set — Hybrid (AI + Exact Checks)** | 100 / 100 | **100.0%** | 2.27 s | 2.80 s |
| **Unseen Transfer Set (Division & Subtraction)** | 36 / 36 | **100.0%** | 2.31 s | 2.69 s |
| **Rendered Sheets End-to-End (Scan → OCR → Mark)** | 12 / 12 | **100.0%** | 3.93 s | 4.38 s |
| **English Handwriting OCR (IAM, 60 lines)** | 2,667 / 2,712 chars | **98.34%** *(47/60 exact)* | 0.89 s | 1.14 s |
| **Arabic Handwriting OCR (KHATT, 60 lines)** | 2,897 / 3,248 chars | **89.19%** *(11/60 exact)* | 2.27 s | 2.67 s |
| **Real Page Convex Geometry (155 photos)** | 155 / 155 | **100.0%** | 1.96 s | 2.64 s |
| **Optical Quality Gate (Sharp / Blur / Blank)** | 45 / 45 | **100.0%** | < 0.03 s | < 0.05 s |

---

## Repository Structure

```text
├── App/                         # React + Vite Teacher & Student Portal
├── server/                      # Node.js Express Gateway, ESP32-CAM, Pico 2 W & Phone Bridge
├── rag/                         # FastAPI AI, Hybrid RAG, CamScanner, OCR, Marking & MCQ Sheet modules
├── hardware/                    # Zero-Arduino ESP32-CAM & Pico 2 W integration guide
├── eval/                        # Reproducible evaluation scripts, baseline & audit verifier
├── EXHIBITION_PACKAGE/          # Audited CSV/JSON evidence, graphs, slides & brochure
├── docs/rag_index_metadata.json # List of all 23 indexed STEM references (no copyrighted PDFs included)
├── Technical_Report_Group_19310.pdf # 8-page LaTeX-style Technical Report
└── launcher.py                  # Local supervisor starting Ollama, FastAPI & Node gateway
```

## Quick Setup

1. Copy `server/.env.example` to `server/.env` and configure `CAM_URL`, `TURN_URL`, and `DEVICE_KEY` (leave cloud keys empty for `AI_PROVIDER=edge_only`).
2. Install Python dependencies (`pip install -r requirements.txt`), Node gateway dependencies (`cd server && npm install`), and build the UI (`cd App && npm install && npm run build`).
3. Pull the local Ollama models (`qwen3.5:4b`, `qwen3.5:9b-stem` via `Modelfile.qwen35-9b-stem`, and `Nuqta-Arabic-OCR-4B`), then launch with `START_EXHIBITION.bat` and open `http://127.0.0.1:3011/`.
4. Use `CONNECT_CAM.bat` (`AUTO`) and `CONNECT_PICO.bat` on a 2.4 GHz hotspot to link hardware without restarting.
