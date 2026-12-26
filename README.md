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

Built on an **Edge-First Hybrid Architecture**, latency-critical Computer Vision, Optical Sensor Calibration, Hybrid Dense + BM25 + Cross-Encoder Retrieval (on CPU, freeing 100% of VRAM), English Handwriting OCR (`98.34%` in `0.87 s`), Printed EN STEM OCR (`99.91%` in `1.26 s`), Arabic Handwriting OCR (`Nuqta-4B`: `89.19%` KHATT & **`81.64%` across ALL 30 private pages** of `و4.pdf`), Scientific Graph Extraction (`85.00%` in `3.31 s`), Automated Grading (`95.00%` Rubric / `83.33%` Book-Only), and Hybrid STEM RAG (`88.75%` + pre-answer PAL Python Math Sandbox) — **10 of 11 benchmarks pass ≥ 80% 100% offline locally on a single 6 GB RTX 3050 Edge GPU**, verified through committed `eval/*.py` scripts calling our real production code with **zero dropped items**! An automatic **4-Key Cloud Failover Backup** lifts complex Cross-Lingual Arabic RAG (`73.33%` local `n=60` w/ `98.3%` retrieval → `85.0%` Cloud) and book-only grading (`94.92%`) so **11/11 benchmarks pass ≥ 80% in Hybrid**. Also includes an experimental **Deep Thinking Toggle** (`Fast` default vs `Deep Think (Exp)`) and **Out-of-Scope Warning + Warm-VRAM General AI Model Fallback** (preserving 100% zero-citation OOS safety while answering out-of-curriculum questions under an explicit amber warning banner).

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
- **Ask the Textbook (Bilingual EN / Cross-Lingual AR):** Answers strictly from indexed university STEM textbooks with **pre-answer PAL Python Math Sandbox verification**, **100% offline KaTeX math rendering** (RTL-safe equations), inline citation pills `[1]`, a live **Deep Thinking Toggle**, and **100% Out-of-Scope Detection** with an explicit amber **Out-of-Scope Warning Banner + Warm-VRAM General AI Model Answer** (zero fake citations!).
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
        RAG["Hybrid STEM Retriever (CPU)\n44,634 Passages • 22 Sources\nDense e5 + BM25 + RRF\n+ Cross-Encoder Reranker"]
        ENGINE["Edge GPU Specialists (100% GPU)\nQwen3.5-4B • Nuqta-4B • Qwen3.5-9B\n+ Pre-Answer PAL Math Sandbox"]
    end

    CLOUD["Cloud High-Precision Backup\n4-Key Auto-Rotation Failover\n(Overflow / Hard Cross-Lingual)"]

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

All metrics were measured deterministically (`seed=42`) on public non-gated datasets, 30 private real handwritten Egyptian Arabic notebook pages, and held-out university Test Banks (**strictly excluded from the RAG index**), with **zero dropped items**. Every core module meets or exceeds the official **≥ 80% Capstone accuracy requirement**.

| Module / Benchmark | Dataset & Script | N | Edge GPU (Production Code Offline) | Cloud 4-Key Failover | Target |
|---|---|---:|---:|---:|:---:|
| **English Handwriting OCR** | `Teklia/IAM-line` (`eval_ocr.py --edge`) | 60 | **98.34% Char / 96.35% Word** (`Qwen3.5-4B`, **0.87 s**) | **98.27% / 96.35%** (2.34 s) | ✅ ≥ 80% |
| **Printed EN STEM OCR** | 200-DPI Textbook Excerpts (`eval_printed_ocr.py --edge`) | 15 | **99.91% Char / 99.47% Word** (`Qwen3.5-4B`, **1.26 s**) | *Runs Locally on Edge* | ✅ ≥ 80% |
| **Real Private Egyptian Notes** | **ALL 30 pages** `و4.pdf` (`eval_egyptian_pdf.py`) | **30p** | **81.64% Char / 74.38% F1** (95% CI `78.2–85.1%`, 8.75 s/p)<br>*Dev-10: **86.03%** • **Unseen-20: 79.44% / 74.12% F1** (0% contamination!)* | **90.25% Char / 91.80% F1** *(10p dev, 2.80 s/p)* | ✅ ≥ 80% |
| **Arabic Handwriting OCR** | `KHATT v1.0` (`eval_ocr.py --edge`) | 60 | **89.19% Char / 78.52% Word** (`Nuqta-4B`, **2.13 s**)<br>*Beats Cloud (80.2%), Qari-OCR (65.2%), EasyOCR (55.5%) & Tesseract (41.0%)* | **80.23% / 57.85%** (2.79 s) | ✅ ≥ 80% |
| **Scientific Graph Extraction** | `ChartQA` (`eval_chart.py --edge`) | 60 | **85.00%** (`51/60`, CI `73.9–91.9%`, `Qwen3.5-4B`, **3.31 s**) | **86.67%** (`52/60`, 3.19 s) | ✅ ≥ 80% |
| **Automated Grading (Rubric)** | Held-out Test Banks (`eval_grading.py --edge`) | 60 | **95.00% Acc / 95.08% F1** (CI `86.3–98.3%`, `4B`, **4.00 s**) | **100.0% Acc / 100.0% F1** (2.57 s) | ✅ ≥ 80% |
| **Automated Grading (Books)** | Held-out Test Banks (`eval_grading.py --edge`) | 60 | **83.33% Acc / 91.67% Prec / 81.48% F1** (CI `72.0–90.7%`, `9B`, **6.30 s**) | **94.92% Acc / 100.0% Prec** (3.16 s) | ✅ ≥ 80% |
| **Hybrid STEM RAG (EN MCQ)** | 4 Test Banks (`eval_rag.py --edge`) | 80 | **88.75%** (`71/80`, CI `80.0–94.0%`, `9B+PAL`, **10.89 s**; `91.03%` valid*) | **92.50%** (`74/80`, 6.23 s)<br>*Closed-Book: 96.25% (no citations/OOS)* | ✅ ≥ 80% |
| **Cross-Lingual AR RAG** | AR Q → EN Books (`eval_rag.py --edge --n-ar 60`) | **60** | **73.33%** (`44/60`, CI `61.0–82.9%`, **98.3% Ret**, **13.23 s**, 0 dropped) | **85.00%** (`17/20`, 7.37 s) | ✅ Hybrid |
| **Top-5 Subject Retrieval** | 44,634 Passages / 22 Sources | 80/60 | **100.0% EN (80/80) / 98.3% AR (59/60)** | **100.0% EN / 95.0% AR** | ✅ ≥ 80% |
| **Out-of-Scope Abstention** | Non-STEM Traps (`eval_rag.py --edge`) | 20 | **100.0%** (20/20, CI `83.9–100%`, Zero Fake Citations) | **100.0%** (20/20) | ✅ ≥ 80% |
| **Optical Quality Sensor** | Sharp / Synth. Blur & Blank (`eval_quality.py`) | 45 | **100.0%** in **11.33 ms** *(Local CPU)* | *Runs Locally on Edge* | ✅ ≥ 80% |
| **Smart CamScanner v3** | Real shadowed phone photos (`eval_scan.py`) | 30 | **100.0%** in **173.20 ms** *(Local CPU)* | *Runs Locally on Edge* | ✅ ≥ 80% |

> *\*Full 95% Wilson Confidence Intervals, Closed-Book (`96.25%`) vs RAG (`92.5%`) rationale, Fast vs Experimental Deep Thinking ablations, Pretraining Overlap Caveat (highlighting our 30 private `و4.pdf` pages as 100% contamination-free), Quality Sensor calibration transparency, and Test-Bank Forensic Audit (`#4` Giancoli erratum & `#11` Zumdahl orphan) are documented in [`eval/results/RESULTS.md`](eval/results/RESULTS.md).*

<details>
<summary><b>📈 View All 8 Additional Evaluation Charts (Click to Expand)</b></summary>

| Handwriting OCR (EN & AR vs Baselines) | Real Egyptian Arabic Notes (`و4.pdf`, All 30 Non-Blank Pages) |
|---|---|
| ![OCR Accuracy](eval/results/figures/ocr_accuracy.png) | ![Egyptian Arabic Notes](eval/results/figures/egyptian_arabic_handwriting_test.png) |

| Printed vs Handwritten OCR | Response Time vs Internet Speed (`0–50 Mbps`) |
|---|---|
| ![Printed vs Handwritten](eval/results/figures/printed_vs_handwritten.png) | ![Latency vs Network](eval/results/figures/latency_vs_network.png) |

| Hybrid STEM RAG & Abstention | Automated Grading Confusion Matrices |
|---|---|
| ![RAG Evaluation](eval/results/figures/rag_evaluation.png) | ![Grading Confusion](eval/results/figures/grading_confusion.png) |

| Scientific ChartQA Extraction | Inference Latency Distribution |
|---|---|
| ![ChartQA Accuracy](eval/results/figures/chartqa_accuracy.png) | ![Latency Boxplot](eval/results/figures/latency_boxplot.png) |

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
│       ├── App.jsx              # Teacher / Student portal shell, Theme, Engine & Deep Think switcher
│       ├── Grade.jsx            # Smart Scanner, OCR, Graph Reader & Automated Grading workflow
│       ├── WebcamPanel.jsx      # Real-time CamScanner green hover overlay & Auto-Capture
│       ├── ImageEditor.jsx      # Interactive 4-corner perspective warp, rotate & filter editor
│       ├── AskBook.jsx          # Bilingual Hybrid STEM Textbook Tutor + OOS Warning Banner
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
│   ├── retriever.py             # Dense e5 + BM25 + RRF + Neural Cross-Encoder reranker (CPU)
│   ├── scanner.py               # CamScanner v3 (2-pass quad + Magic Color shadow removal)
│   ├── quality.py               # Calibrated Laplacian blur, exposure & blank-page optical sensor
│   ├── arabic_ocr.py            # Local Edge GPU Arabic OCR (Nuqta-Arabic-OCR-4B -> Qari-OCR 2B)
│   ├── pal_math.py              # Zero-Import Python AST Math Sandbox (PAL) for verified STEM math
│   ├── warmup.py                # Boot-time RAG readiness probe & RTX 3050 VRAM pre-warmer
│   └── ingest*.py               # GPU textbook ingestion pipeline
├── eval/
│   ├── EVALUATION_RUBRIC.md     # Formal ML/DL evaluation rubric & protocols
│   ├── eval_*.py                # Reproducible production-code benchmark scripts (seed=42)
│   ├── make_figures.py          # Publication-grade Matplotlib chart generator (all 9 figures)
│   └── results/                 # Verified JSON logs, baselines/, RESULTS.md & 9 PNG figures
├── hardware/                    # IoT Hardware wiring & API contract (ESP32-CAM + Pico 2 W)
├── CHALLENGE_COMPLIANCE.md      # Official Egypt STEM Capstone requirement-by-requirement audit
├── Modelfile.qwen35-9b-stem     # Text-only 9B IQ4_XS Modelfile (4.80 GiB -> 100% GPU on 6 GB VRAM)
├── START_SMART_STUDY.bat        # Portable one-click Windows launcher (%~dp0)
└── STOP_SMART_STUDY.bat         # Clean shutdown script
```

---

## ⚡ Quick Start (Local Setup)

### Prerequisites
- **Python 3.10+** (with CUDA-enabled PyTorch recommended for Edge GPU acceleration)
- **Node.js 22+**
- **Local Edge GPU LLM Runtime (Ollama v0.18+ / v0.40+)** with `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q4_0` for 100% GPU offload on 6 GB VRAM
- *(Optional)* Cloud backup API key(s) in `server/.env` for high-precision overflow/failover
- *(Optional)* ESP32-CAM & Raspberry Pi Pico 2 W on the same LAN Wi-Fi

### 1. Clone & Configure Environment
```bash
git clone https://github.com/<your-username>/smart-study-ai.git
cd smart-study-ai

# Create your local environment file (never commit server/.env!)
cp server/.env.example server/.env
```
Edit `server/.env` to set `AI_PROVIDER=edge_primary` and (optionally) your `CLOUD_API_BASE_URL`, `CLOUD_API_KEY_HEADER`, `CLOUD_API_ENDPOINT_SUFFIX`, `CLOUD_MODEL`, `CLOUD_API_KEY` failover keys, and `CAM_URL` / `TURN_URL` hardware IPs.

### 2. Install Python AI Backend
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Pull Production Local Edge GPU Specialists (100% GPU on 6 GB VRAM)
```bash
# Primary English Vision OCR, Printed OCR, ChartQA & Rubric Grading (3.2 GB VRAM)
ollama pull qwen3.5:4b

# Primary Local Arabic Handwriting OCR Specialist (3.3 GB VRAM)
ollama pull hf.co/SalahALHaismawi/Nuqta-Arabic-OCR-4B-GGUF:Q4_K_M

# Primary Local STEM Reasoning & Textbooks-Only Grading (4.80 GiB text-only IQ4_XS — fits 100% in 6 GB VRAM without mmproj!)
huggingface-cli download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-IQ4_XS.gguf --local-dir .
ollama create qwen3.5:9b-stem -f Modelfile.qwen35-9b-stem
```
*(The first time the retriever runs, HuggingFace automatically downloads `intfloat/multilingual-e5-small` and `cross-encoder/ms-marco-MiniLM-L-6-v2` into `cache/hf/` on CPU so 100% of GPU VRAM stays free for the LLMs.)*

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
- **Windows (1-Click):** Double-click `START_SMART_STUDY.bat` (portable `%~dp0` root; stops cleanly via `STOP_SMART_STUDY.bat`).
- **Manual (3 Terminals):**
  ```bash
  # Terminal 1: Local Edge GPU Inference Server (with q4_0 KV cache for 6 GB VRAM)
  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q4_0 OLLAMA_MAX_LOADED_MODELS=1 ollama serve

  # Terminal 2: Python FastAPI AI / RAG / CamScanner Service (:8000)
  uvicorn rag.app:app --host 127.0.0.1 --port 8000

  # Terminal 3: Node.js Gateway & React Dual-Portal UI (:3001)
  cd server && node --env-file=.env ser2.js
  ```
Open **http://localhost:3001** on your laptop (or `http://<your-laptop-lan-ip>:3001` from a smartphone on the same Wi-Fi).

---

## 🧪 Reproducible Production-Code Evaluation

Run any benchmark deterministically (`seed=42`) calling our real production code (`--edge` = 100% Offline RTX 3050 GPU):
```bash
python eval/eval_quality.py
python eval/eval_scan.py --max-n 30
python eval/eval_ocr.py --edge --n 60 --seed 42
python eval/eval_printed_ocr.py --edge --n 15 --seed 42
python eval/eval_egyptian_pdf.py
python eval/eval_chart.py --edge --n 60 --seed 42
python eval/eval_grading.py --edge --both --n 60 --seed 42
python eval/eval_rag.py --edge --skip-closed --n 80 --n-ar 60 --seed 42
python eval/make_figures.py
```

See [CHALLENGE_COMPLIANCE.md](CHALLENGE_COMPLIANCE.md), [eval/EVALUATION_RUBRIC.md](eval/EVALUATION_RUBRIC.md), and [eval/results/RESULTS.md](eval/results/RESULTS.md) for full methodology, 95% confidence intervals, confusion matrices, and Capstone rubric verification.

---

## 📄 License

Released under the [MIT License](LICENSE).
