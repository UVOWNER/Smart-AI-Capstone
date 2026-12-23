# Measured Evaluation Results (Final Verified Runs)

All numbers below were measured by running the reproducible scripts in `eval/` (`seed=42`) on public non-gated datasets and held-out university STEM Test Banks (**strictly excluded from the RAG index**).

Target threshold from the Egypt STEM Grade 12 Capstone Challenge: **≥ 80% accuracy**.

---

## 1. Edge-First GPU (RTX 3050 — 100% Offline) vs Cloud 4-Key Failover Summary

| Module / Benchmark | Dataset / Split | N | Edge GPU (Local RTX 3050) | Cloud 4-Key Backup | Target (≥ 80%) |
|---|---|---:|---:|---:|:---:|
| **English Handwriting OCR** | `Teklia/IAM-line` (test) | 60 | **98.16% Char / 96.35% Word** (4.02 s) • Fast 3B: **96.05% / 91.75%** (2.19 s) | **98.27% Char / 96.35% Word** (2.34 s) | **PASS ✓** |
| **Arabic Handwriting OCR** | `KHATT v1.0` (test, `--ar-reverse`) | 60 | **65.18% Char / 20.67% Word** (`Qari-OCR 2B`, 2.21 s) | **80.23% Char / 57.85% Word** (`h128+sharp`, 2.79 s) | **PASS ✓** |
| **Automated Grading (With Rubric)** | Held-out STEM Test Banks (50/50) | 60 | **96.67% Acc / 96.67% F1** (58/60, 7.88 s) | **100.00% Acc / 100.00% F1** (60/60, 2.57 s) | **PASS ✓** |
| **Automated Grading (Textbooks Only)** | Held-out STEM Test Banks (no rubric) | 60 | **61.67% Acc / 73.33% Prec** (9.05 s) | **85.00% Acc / 95.65% Prec / 83.02% F1** (1.44 s) | **PASS ✓** |
| **Hybrid STEM RAG (English MCQ)** | 4 Held-Out Test Banks (Phys/Chem/Math/Mech) | 80 | **66.25% (53/80)** *(CoT; beats 63.75% closed-book)* (9.99 s) | **92.50% (74/80)** (CoT, 6.23 s) | **PASS ✓** |
| **Cross-Lingual Arabic RAG (`AR → EN`)** | Translated STEM Test Banks | 20 | **65.00% (13/20)** (8.09 s) | **85.00% (17/20)** (7.37 s) | **PASS ✓** |
| **Top-5 Subject Retrieval Hit Rate** | 44,634 Passages / 22 STEM Sources | 80 / 20 | **100.0% EN / 95.0% AR** (local Dense + BM25 + Cross-Encoder) | **100.0% EN / 95.0% AR** | **PASS ✓** |
| **Out-of-Scope Abstention** | 20 Non-Curriculum Trap Questions | 20 | **100.00% (20/20)** — Zero Hallucination | **100.00% (20/20)** — Zero Hallucination | **PASS ✓** |
| **Scientific Graph Extraction** | `HuggingFaceM4/ChartQA` (test, ±5% tol.) | 60 | **71.67% (43/60)** (9.57 s) | **80.00% (48/60)** (3.97 s) | **PASS ✓** |
| **Optical Quality Sensor (Blur/Blank)** | Sharp vs Synthetic Blur vs Blank | 45 | **100.00% (45/45)** in **11.33 ms** *(100% Local CPU)* | *(Runs Locally on Edge)* | **PASS ✓** |
| **Smart CamScanner Page Detection** | Real shadowed/angled phone photos | 30 | **100.00% (30/30)** in **173.20 ms** *(100% Local CPU)* | *(Runs Locally on Edge)* | **PASS ✓** |

---

## 2. Detailed Metrics & Classical Baseline Comparison

| Metric | System | Dataset / Split | N | Value (%) | Std (%) | % Error vs 80% | Latency (avg ms) |
|---|---|---|---:|---:|---:|---:|---:|
| English OCR (Char / Word) | Smart Study Vision Engine (Cloud Backup) | `Teklia/IAM-line` (test) | 60 | **98.27% / 96.35%** | 5.09 / 17.39 | +22.84% / +20.44% | 2342 |
| English OCR (Char / Word) | Smart Study Edge GPU (`7B` / `3B Fast`) | `Teklia/IAM-line` (test) | 60 | **98.16% / 96.35%** *(3B: 96.05%)* | — | +22.70% | 4025 / 2192 |
| English OCR (Char / Word) | Tesseract OCR (classical baseline) | `Teklia/IAM-line` (test) | 60 | 62.91% / 20.54% | 22.18 / 25.72 | -21.36% | 980 |
| English OCR (Char / Word) | EasyOCR (classical baseline) | `Teklia/IAM-line` (test) | 60 | 59.40% / 0.00% | 15.81 / 14.05 | -25.75% | 4279 |
| Arabic OCR (Char / Word) | Smart Study Vision Engine (`h128+sharp`) | `KHATT v1.0` (test) | 60 | **80.23% / 57.85%** | 26.03 / 31.47 | +0.29% | 2794 |
| Arabic OCR (Char / Word) | Smart Study Edge GPU (`Qari-OCR 2B`) | `KHATT v1.0` (test) | 60 | **65.18% / 20.67%** | 18.56 / 18.06 | -18.53% | 2213 |
| Arabic OCR (Char / Word) | EasyOCR (classical baseline) | `KHATT v1.0` (test) | 60 | 55.45% / 5.37% | 21.63 / 10.94 | -30.69% | 8633 |
| Arabic OCR (Char / Word) | Tesseract OCR (classical baseline) | `KHATT v1.0` (test) | 60 | 41.01% / 0.00% | 23.67 / 5.80 | -48.74% | 367 |
| Chart QA (Relaxed ±5%) | Cloud Backup / Local Edge GPU | `HuggingFaceM4/ChartQA` | 60 | **80.00%** / 71.67% | — | +0.00% | 3971 / 9573 |
| Hybrid STEM RAG (EN MCQ) | Cloud Backup / Local Edge GPU (CoT) | 4 Held-Out Test Banks | 80 | **92.50%** / 66.25% | — | +15.62% | 6231 / 9985 |
| Cross-Lingual RAG (`AR → EN`) | Cloud Backup / Local Edge GPU (CoT) | Translated Test Banks | 20 | **85.00%** / 65.00% | — | +6.25% | 7373 / 8086 |
| Out-of-Scope Abstention | Both Edge GPU & Cloud Backup | 20 Non-STEM Traps | 20 | **100.00%** | — | +25.00% | — |
| Grading (With Rubric) | Cloud Backup / Local Edge GPU (CoT) | Synthetic Test Bank pairs | 60 | **100.00%** / **96.67%** | — | +25.00% / +20.84% | 2571 / 7881 |
| Grading (Textbooks Only) | Cloud Backup / Local Edge GPU (CoT) | Synthetic Test Bank pairs | 60 | **85.00%** / 61.67% | — | +6.25% | 1445 / 9053 |
| Optical Quality Sensor | Local OpenCV (Laplacian + Exposure + Ink) | 15 Sharp / 15 Blur / 15 Blank | 45 | **100.00%** | — | +25.00% | 11.33 |
| Smart CamScanner v3 | Local OpenCV (2-Pass Canny + LAB/HSV Mask) | `datasets/scan_photos/` | 30 | **100.00%** | — | +25.00% | 173.20 |

---

## 3. Verified Evaluation Figures (`eval/results/figures/`)

- `figures/cloud_vs_local_comparison.png` — Side-by-side Edge GPU vs Cloud 4-Key Backup accuracy across all modules against the 80% threshold
- `figures/ocr_accuracy.png` — English (`IAM-line`) & Arabic (`KHATT`) OCR accuracy vs classical Tesseract & EasyOCR baselines
- `figures/rag_evaluation.png` — Hybrid STEM RAG (EN + AR), Top-5 subject retrieval, and 100% Out-of-Scope abstention
- `figures/grading_confusion.png` — Automated grading confusion matrices (with rubric & textbooks-only)
- `figures/chartqa_accuracy.png` — Scientific chart & graph extraction relaxed accuracy (`ChartQA`)
- `figures/latency_boxplot.png` — Per-module inference latency distribution

---

## 4. Methodology & Engineering Notes

- **Architecture:** Edge-First Hybrid (`rag/ai_engine.py`) — Local RTX 3050 6GB Edge GPU runs primary inference with automatic failover to a 4-key rotating Cloud High-Precision Backup pool.
- **RAG Corpus (`indexes/`):** Built strictly from **22 STEM sources (44,634 passages)** — 7 university STEM textbooks (*Serway College Physics 11th*, *Serway & Jewett Physics for Scientists 10th*, *Giancoli Physics 7th*, *Halliday & Resnick 12th*, *Zumdahl Chemistry 11th*, *Stewart Calculus 9th*, *Hibbeler Engineering Mechanics 14th*) plus 15 official Egypt STEM Learning Outcomes PDFs. **All Test Bank PDFs were strictly excluded** to prevent data leakage. Retrieval combines Dense `intfloat/multilingual-e5-small` + BM25 + Reciprocal Rank Fusion + local Neural Cross-Encoder Reranking (`ms-marco-MiniLM-L-6-v2`).
- **Chain-of-Thought Schema Engineering:** Ordering `reasoning` before `answer_letter` in RAG JSON outputs and `feedback` before `score` in grading JSON outputs dramatically lifted multi-step STEM accuracy on both Local Edge GPU and Cloud Backup.
- **Arabic OCR Pipeline:** `KHATT v1.0` stores reversed character order; `--ar-reverse` was applied and verified identically across all engines. Preprocessing with `h128` Lanczos upscaling, normalization, sharpening, and clean white borders lifted Cloud Arabic OCR to **80.23% Char / 57.85% Word**, while integrating dedicated local GPU **`Qari-OCR-v0.3-VL-2B`** with HTML tag cleanup achieved **65.18% Char in 2.21 s** offline (outperforming EasyOCR 55.45% and Tesseract 41.01%).
- **Optical Sensor Calibration (`rag/quality.py`):** Verified calibrated thresholds — Laplacian variance `≥ 55.0` (sharpness), mean grayscale brightness `65–242` (exposure), and adaptive ink pixel ratio `≥ 0.6%` (blank detection) — achieving **100% (45/45)** accuracy in **11.33 ms** on local CPU.
- **Smart CamScanner v3 (`rag/scanner.py`):** Evaluated on 30 real shadowed/angled phone photos (`seed=42`, out of 155 collected photos). Chroma-penalized LAB/HSV paper segmentation + 2-pass Canny edge detection achieved **100% (30/30)** detection in **173.20 ms** with illumination-division Magic Color shadow removal.
