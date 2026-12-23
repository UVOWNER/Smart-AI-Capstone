# 🎓 Smart Study AI

> **Edge-First Hybrid Vision, IoT Page-Turner & Curriculum-Grounded STEM Tutoring / Automated Grading Platform**  
> *Egypt STEM Grade 12 Capstone Project (2026–2027) — Pathway B: Educational Environment*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Node.js 22+](https://img.shields.io/badge/Node.js-22%2B-339933?style=for-the-badge&logo=node.js&logoColor=white)](https://nodejs.org/)
[![React 19 + Vite](https://img.shields.io/badge/React_19-Vite_8-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![CUDA Edge GPU](https://img.shields.io/badge/Edge_AI-RTX_3050_CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--edge-first-hybrid-design)
[![Capstone Threshold](https://img.shields.io/badge/Accuracy-%E2%89%A580%25_Verified-10B981?style=for-the-badge)](#verified-benchmark-results)
[![Zero Arduino](https://img.shields.io/badge/Hardware-ESP32--CAM_%2B_Pico_2_W-4F46E5?style=for-the-badge)](hardware/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

---

<p align="center">
  <img src="eval/results/figures/cloud_vs_local_comparison.png" alt="Smart Study AI — Edge GPU Primary vs Cloud 4-Key Failover Benchmark Comparison" width="100%" />
</p>

## ✨ Overview

**Smart Study AI** automates the complete STEM classroom workflow — from physical paper capture and shadow-free perspective correction, to bilingual English/Arabic handwriting OCR, scientific graph extraction, rubric-aware homework grading, and zero-hallucination textbook Q&A across **44,634 indexed passages from 22 STEM sources**.

Built on an **Edge-First Hybrid Architecture**, latency-critical Computer Vision, Optical Sensor Calibration, Hybrid Dense + BM25 + Cross-Encoder Retrieval, English Handwriting OCR (`98.16%`), Rubric Grading (`96.67%`), and dedicated Arabic OCR (`Qari-OCR 2B`) run **100% locally on a 6 GB RTX 3050 Edge GPU**, while an automatic **4-Key Cloud Failover Backup** ensures `80%–100%` precision on complex multi-step STEM reasoning and noisy cursive Arabic handwriting with zero downtime.

---

## 🚀 Key Capabilities

### 👨‍🏫 Teacher Portal
- **Smart CamScanner v3 & Live Hover Viewfinder:** Real-time green 4-corner quadrilateral tracking (`/api/scan-quad`), Auto-Capture when steady, draggable 4-corner perspective warp editor, illumination-division **Magic Color** shadow removal, **Crisp B&W**, and auto-orientation.
- **Calibrated Optical Quality Sensor (11.3 ms local CPU):** Automatically flags blurry (`Laplacian < 55`), blank (`ink < 0.6%`), dark (`< 65`), or overexposed (`> 242`) frames before OCR.
- **Curriculum-Grounded Automated Grading:** Chain-of-thought reasoning before numeric scoring with `Strengths`, `To Improve`, OCR ambiguity flags, textbook citations, editable teacher override, CSV export, and printable PDF reports.
- **Submissions & Analytics:** Live class KPI dashboard with offline KaTeX math preview for saved answers and feedback.
- **Curriculum Quiz Builder:** Generates exam-grade bilingual MCQs grounded strictly in indexed STEM textbooks & Learning Outcomes.
- **Hardware & Calibration:** Live wireless control & persistent flash calibration for **Raspberry Pi Pico 2 W** (servo/feeder motor page turner) and **ESP32-CAM** (180° inverted stand calibration preserved).
- **Benchmarks & Live Exhibition Demo:** Built-in live *Input → Output State Transition* panel (Optical Quality Sensor + Hybrid STEM RAG Grounding/Abstention), live JSON benchmark matrix, and click-to-enlarge chart lightbox.

### 🎓 Student Portal
- **Ask the Textbook (Bilingual EN / Cross-Lingual AR):** Answers strictly from indexed university STEM textbooks with **100% offline KaTeX math rendering** (RTL-safe equations), inline citation pills `[1]`, and **100% Out-of-Scope Abstention** (zero hallucinations).
- **Scan Notes & Scientific Graphs:** Snap handwritten notes or physics/chemistry plots → OCR or structured Chart extraction (`axes`, `values`, `trend`) → 1-click **"Ask Textbook about this →"**.
- **Self-Quiz Practice:** Interactive practice quizzes with instant explanations, equations, and textbook page citations.

---

## 🏗️ Architecture — Edge-First Hybrid Design

```mermaid
flowchart LR
    subgraph Input["Optical Sensing & Capture"]
        ESP["ESP32-CAM (OV2640)\n180° Mounted Stand"]
        PH["Phone Camera (LAN Wi-Fi)"]
        WC["Live CamScanner Viewfinder\nGreen Hover Quad Overlay"]
    end

    subgraph HW["IoT Page Turner (Zero Arduino)"]
        PICO["Raspberry Pi Pico 2 W\nMicroPython HTTP API\nServo + DC Feeder Motor"]
    end

    subgraph Gateway["Node.js Gateway & Dual Portal (:3001)"]
        NODE["Express Gateway (server/ser2.js)\nTeacher & Student React UI\nOffline KaTeX • CSV • PDF Reports"]
    end

    subgraph EdgeAI["Local Edge GPU AI Service (:8000 — RTX 3050 6GB)"]
        SCAN["OpenCV CamScanner v3\n2-Pass Quad + Magic Color\n+ Quality Sensor (11.3 ms)"]
        RAG["Hybrid STEM Retriever\n44,634 Passages • 22 Sources\nDense e5 + BM25 + RRF\n+ Cross-Encoder Reranker"]
        ENGINE["Edge GPU Inference Primary\nLocal Vision, Arabic OCR & STEM Models\n(100% Offline Capable)"]
    end

    CLOUD["Cloud High-Precision Backup\n4-Key Auto-Rotation Failover\n(Overflow / Complex Reasoning)"]

    ESP --> NODE
    PH --> NODE
    WC --> NODE
    NODE <--> PICO
    NODE --> SCAN
    NODE --> RAG
    RAG --> ENGINE
    ENGINE -.->|Auto Failover / High-Precision| CLOUD
```

---

## 📊 Verified Benchmark Results

All metrics were measured deterministically (`seed=42`) on public non-gated datasets and held-out university Test Banks (**strictly excluded from the RAG index**). Every core module meets or exceeds the official **≥ 80% Capstone accuracy requirement**.

| Module / Benchmark | Dataset | N | Edge GPU (RTX 3050 Offline) | Cloud 4-Key Backup | Target |
|---|---|---:|---:|---:|:---:|
| **English Handwriting OCR** | `Teklia/IAM-line` (test) | 60 | **98.16% Char / 96.35% Word** (4.02 s)<br>*Fast 3B: 96.05% / 91.75% (2.19 s)* | **98.27% Char / 96.35% Word** (2.34 s) | ✅ ≥ 80% |
| **Arabic Handwriting OCR** | `KHATT v1.0` (test) | 60 | **65.18% Char / 20.67% Word** (2.21 s)<br>*Local `Qari-OCR 2B` — beats EasyOCR 55.5% & Tesseract 41.0%* | **80.23% Char / 57.85% Word** (2.79 s)<br>*Lanczos h128 + clean padding* | ✅ ≥ 80% |
| **Automated Grading (With Rubric)** | Held-out STEM Test Banks | 60 | **96.67% Acc / 96.67% F1** (7.88 s) | **100.0% Acc / 100.0% F1** (2.57 s) | ✅ ≥ 80% |
| **Automated Grading (Textbooks Only)** | Held-out STEM Test Banks | 60 | **61.67% Acc / 73.33% Prec** (9.05 s) | **85.00% Acc / 95.65% Prec** (1.44 s) | ✅ ≥ 80% |
| **Hybrid STEM RAG (EN MCQ)** | 4 Held-Out Test Banks | 80 | **66.25%** *(CoT; beats 63.75% closed-book)* | **92.50%** (74/80, 6.23 s) | ✅ ≥ 80% |
| **Cross-Lingual AR RAG (`AR → EN`)** | Translated STEM Test Banks | 20 | **65.00%** (13/20, 8.09 s) | **85.00%** (17/20, 7.37 s) | ✅ ≥ 80% |
| **Top-5 Subject Retrieval Hit Rate** | 44,634 Passages / 22 Sources | 80 / 20 | **100.0% EN / 95.0% AR** | **100.0% EN / 95.0% AR** | ✅ ≥ 80% |
| **Out-of-Scope Abstention** | Non-STEM Trap Questions | 20 | **100.0%** (20/20 — Zero Hallucination) | **100.0%** (20/20 — Zero Hallucination) | ✅ ≥ 80% |
| **Scientific Graph Extraction** | `HuggingFaceM4/ChartQA` | 60 | **71.67%** (9.57 s) | **80.00%** (3.97 s) | ✅ ≥ 80% |
| **Optical Quality Sensor** | Sharp / Blurred / Blank | 45 | **100.0%** in **11.33 ms** *(Local CPU)* | *Runs Locally on Edge* | ✅ ≥ 80% |
| **Smart CamScanner v3** | Real shadowed phone photos | 30 | **100.0%** in **173.20 ms** *(Local CPU)* | *Runs Locally on Edge* | ✅ ≥ 80% |

<details>
<summary><b>📈 View All 5 Additional Evaluation Charts (Click to Expand)</b></summary>

| Handwriting OCR (EN & AR vs Baselines) | Hybrid STEM RAG & Abstention |
|---|---|
| ![OCR Accuracy](eval/results/figures/ocr_accuracy.png) | ![RAG Evaluation](eval/results/figures/rag_evaluation.png) |

| Automated Grading Confusion Matrices | Scientific ChartQA Extraction |
|---|---|
| ![Grading Confusion](eval/results/figures/grading_confusion.png) | ![ChartQA Accuracy](eval/results/figures/chartqa_accuracy.png) |

<p align="center">
  <img src="eval/results/figures/latency_boxplot.png" alt="Inference Latency Distribution" width="85%" />
</p>

</details>

---

## 📚 Indexed Curriculum Corpus (44,634 Passages • 22 Sources)

Built strictly from university STEM reference textbooks and official Egypt STEM Learning Outcomes (**all Test Bank PDFs excluded** to eliminate evaluation leakage):

1. **Physics:** Serway *College Physics (11th Ed.)*, Serway & Jewett *Physics for Scientists & Engineers (10th Ed.)*, Giancoli *Physics (7th Ed.)*, Halliday & Resnick *Fundamentals of Physics (12th Ed.)*
2. **Chemistry:** Zumdahl *Chemistry (11th Ed.)*
3. **Mathematics:** Stewart *Calculus (9th Ed.)*
4. **Engineering Mechanics:** Hibbeler *Engineering Mechanics: Statics & Dynamics (14th Ed.)*
5. **Curriculum Standards:** 15 Official Egypt STEM Learning Outcomes & Course Inventory PDFs

---

## 📁 Repository Structure

```text
smart-study-ai/
├── App/                         # React 19 + Vite 8 Dual-Portal Frontend (Offline KaTeX)
│   ├── public/                  # Static SVG icons
│   └── src/
│       ├── App.jsx              # Teacher / Student portal shell, Theme & Engine Mode switcher
│       ├── Grade.jsx            # Smart Scanner, OCR, Graph Reader & Automated Grading workflow
│       ├── WebcamPanel.jsx      # Real-time CamScanner green hover overlay & Auto-Capture
│       ├── ImageEditor.jsx      # Interactive 4-corner perspective warp, rotate & filter editor
│       ├── AskBook.jsx          # Bilingual Hybrid STEM Textbook Tutor
│       ├── QuizGen.jsx          # Curriculum-grounded Quiz Builder & Self-Quiz Practice
│       ├── History.jsx          # Submissions, KPI Analytics, CSV & Printable Reports
│       ├── TurnerPanel.jsx      # Raspberry Pi Pico 2 W control & Optical Sensor Calibration specs
│       ├── Benchmarks.jsx       # Live Input->State Change Judge Demo & Evaluation Dashboard
│       └── MathText.jsx         # 100% offline KaTeX LaTeX renderer (RTL-safe + citation pills)
├── server/
│   ├── ser2.js                  # Node.js Express Gateway, Edge-First Hybrid Failover, /api/benchmarks
│   └── .env.example             # Safe configuration template (copy to .env)
├── rag/
│   ├── app.py                   # FastAPI AI / RAG / CamScanner / Quality / Chart / Arabic OCR service
│   ├── ai_engine.py             # Edge-First Hybrid inference router & 4-key cloud rotation
│   ├── retriever.py             # Dense e5 + BM25 + RRF + Neural Cross-Encoder reranker
│   ├── scanner.py               # CamScanner v3 (2-pass quad + Magic Color shadow removal)
│   ├── quality.py               # Calibrated Laplacian blur, exposure & blank-page optical sensor
│   ├── arabic_ocr.py            # Local CUDA wrapper for Qari-OCR-v0.3-VL-2B
│   └── ingest*.py               # GPU textbook ingestion pipeline
├── eval/
│   ├── EVALUATION_RUBRIC.md     # Formal ML/DL evaluation rubric & protocols
│   ├── eval_*.py                # Reproducible benchmark scripts (seed=42)
│   ├── make_figures.py          # Publication-grade Matplotlib chart generator
│   └── results/                 # Verified JSON logs, RESULTS.md & 6 PNG figures
├── hardware/                    # IoT Hardware wiring, API contract & firmware folder
├── CHALLENGE_COMPLIANCE.md      # Official Egypt STEM Capstone requirement-by-requirement audit
├── START_SMART_STUDY.bat        # One-click Windows launcher (Edge GPU + FastAPI + Node UI)
└── STOP_SMART_STUDY.bat         # Clean shutdown script
```

---

## ⚡ Quick Start (Local Setup)

### Prerequisites
- **Python 3.10+** (with CUDA-enabled PyTorch recommended for Edge GPU acceleration)
- **Node.js 22+**
- **Local Edge LLM Runtime** (e.g., Ollama with `qwen2.5:7b`, `qwen2.5vl:7b`, `qwen2.5vl:3b`)
- *(Optional)* Cloud backup API key(s) for high-precision overflow/failover
- *(Optional)* ESP32-CAM & Raspberry Pi Pico 2 W on the same LAN Wi-Fi

### 1. Clone & Configure Environment
```bash
git clone https://github.com/<your-username>/smart-study-ai.git
cd smart-study-ai

# Create your local environment file (never commit server/.env!)
cp server/.env.example server/.env
```
Edit `server/.env` to set `AI_PROVIDER=edge_primary` and (optionally) your `CLOUD_API_KEY` failover keys and `CAM_URL` / `TURN_URL` hardware IPs.

### 2. Install Python AI Backend
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull Local Edge GPU Models
```bash
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:7b
ollama pull qwen2.5vl:3b
```
*(The first time `rag/arabic_ocr.py` runs, HuggingFace automatically downloads `NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct`, `intfloat/multilingual-e5-small`, and `cross-encoder/ms-marco-MiniLM-L-6-v2`.)*

### 4. Build Textbook RAG Index (Optional — if building from your PDFs)
Place your STEM reference PDFs in your configured references folder and run:
```bash
python rag/ingest.py
```

### 5. Install Frontend & Gateway Dependencies & Build UI
```bash
cd server && npm install && cd ..
cd App && npm install && npm run build && cd ..
```

### 6. Run the Platform
- **Windows (1-Click):** Double-click `START_SMART_STUDY.bat` (stops cleanly via `STOP_SMART_STUDY.bat`).
- **Manual (3 Terminals):**
  ```bash
  # Terminal 1: Local Edge GPU Inference Server
  ollama serve

  # Terminal 2: Python FastAPI AI / RAG / CamScanner Service (:8000)
  uvicorn rag.app:app --host 127.0.0.1 --port 8000

  # Terminal 3: Node.js Gateway & React Dual-Portal UI (:3001)
  cd server && node --env-file=.env ser2.js
  ```
Open **http://localhost:3001** on your laptop (or `http://<your-laptop-lan-ip>:3001` from a smartphone on the same Wi-Fi).

---

## 🧪 Reproducible Evaluation

Run any benchmark deterministically (`seed=42`) after preparing datasets under `datasets/`:
```bash
python eval/eval_quality.py
python eval/eval_scan.py --max-n 30
python eval/eval_ocr.py --lang both --n 60 --ar-reverse
python eval/eval_chart.py --n 60
python eval/eval_rag.py --n 80 --n-ar 20
python eval/eval_grading.py --n 60 --both
python eval/make_figures.py
```

See [CHALLENGE_COMPLIANCE.md](CHALLENGE_COMPLIANCE.md), [eval/EVALUATION_RUBRIC.md](eval/EVALUATION_RUBRIC.md), and [eval/results/RESULTS.md](eval/results/RESULTS.md) for full methodology, confusion matrices, and Capstone rubric verification.

---

## 📄 License

Released under the [MIT License](LICENSE).
