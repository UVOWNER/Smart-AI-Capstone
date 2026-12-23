# Smart Study AI — Machine Learning & Deep Learning Evaluation Rubric

This rubric documents the datasets, metrics, acceptance thresholds (Challenge minimum: **≥ 80% accuracy**), and reproducible evaluation scripts used to validate every AI and Computer Vision module in **Smart Study AI**.

---

## 1. Datasets Packaged for Exhibition (`datasets/`)

| Module | Dataset Source | Local Path | Sample Size (Evaluated) | Ground Truth Type |
|---|---|---|---|---|
| **English Handwriting OCR** | `Teklia/IAM-line` (public test split) | `datasets/ocr_en/` | 60 handwritten lines | Verbatim human transcription |
| **Arabic Handwriting OCR** | `KHATT v1.0` (public test split) | `datasets/ocr_ar/` | 60 handwritten lines | Verbatim Arabic ground truth |
| **Chart & Graph Extraction** | `HuggingFaceM4/ChartQA` (test split) | `datasets/chartqa/` | 60 scientific/bar/line charts | Numeric/string target answers |
| **Hybrid STEM RAG & Grading** | 4 Held-Out University Test Banks (Giancoli, Halliday, Serway, Zumdahl) — strictly excluded from index | `datasets/rag_mcq_pool.json` (1,665+ MCQs) | 80 EN MCQs + 20 AR cross-lingual + 20 Out-of-Scope + 60 Grading pairs (×2 conditions) | Verified answer keys & 50/50 correct/wrong student answers |
| **Document Auto-Scan (CamScanner)** | Real shadowed/angled smartphone student pages | `datasets/scan_photos/` (155 photos) | 30 randomly sampled real photos (`seed=42`) | Valid 4-point page detection & warp |
| **Image Quality & Focus Sensor** | Real sharp pages + synthetic Gaussian blur + blank pages | `eval/eval_quality.py` | 45 pages (15 sharp / 15 blurry / 15 blank) | Binary Pass/Reject ground truth |

---

## 2. Evaluation Metrics & Acceptance Rubric

| Component | Primary Metric(s) | Formula / Definition | Target Threshold |
|---|---|---|---:|
| **Handwriting OCR** | Character Accuracy (`1 - CER`), Word Accuracy (`1 - WER`) | Standard Levenshtein edit distance after Unicode/punctuation normalization (`jiwer`) | ≥ 80% Char Acc |
| **Automated Grading** | Accuracy, Precision, Recall, F1-Score, Confusion Matrix | Predicted grade `≥ 6/10` = Correct vs `< 6/10` = Wrong on balanced 50/50 correct/wrong student responses | ≥ 80% Acc & F1 |
| **ChartQA Extraction** | Relaxed Accuracy | Exact string match OR within ±5% relative numeric tolerance (standard ChartQA protocol) | ≥ 80% Relaxed Acc |
| **Hybrid RAG Retrieval** | Top-5 Subject Hit Rate, MCQ Accuracy, Out-of-Scope Abstention | Correct textbook subject retrieved in Top-5; exact abstention phrase on non-STEM queries | ≥ 80% Retrieval & Abstention |
| **CamScanner v2/v3** | Page Detection Rate, Avg Latency | Valid convex 4-corner quad / mask detected with aspect ratio `[0.25, 4.0]` | ≥ 90% Detection, < 500 ms |
| **Quality Sensor** | Classification Accuracy (TP/TN/FP/FN), Latency | Laplacian variance `< 55.0` (blur) & low gradient variance (blank) | ≥ 95% Acc, < 50 ms |

---

## 3. Reproducible Benchmark Commands
All benchmarks run deterministically (`seed=42`) from `D:\smart-study-ai`:
- `.\.venv\Scripts\python.exe eval\eval_quality.py`
- `.\.venv\Scripts\python.exe eval\eval_scan.py --max-n 30`
- `.\.venv\Scripts\python.exe eval\eval_ocr.py --lang both --n 60 --skip-easyocr --ar-reverse`
- `.\.venv\Scripts\python.exe eval\eval_chart.py --n 60`
- `.\.venv\Scripts\python.exe eval\eval_rag.py --n 80 --n-ar 20`
- `.\.venv\Scripts\python.exe eval\eval_grading.py --n 60 --both`
- `.\.venv\Scripts\python.exe eval\make_figures.py`
