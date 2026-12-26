# Smart Study AI — Machine Learning & Deep Learning Evaluation Rubric

This rubric documents the datasets, metrics, acceptance thresholds (Challenge minimum: **≥ 80% accuracy**), and reproducible production-code evaluation scripts used to validate every AI and Computer Vision module in **Smart Study AI**.

---

## 1. Datasets Packaged for Exhibition (`datasets/`)

| Module | Dataset Source | Local Path | Sample Size (Evaluated) | Ground Truth Type |
|---|---|---|---|---|
| **English Handwriting OCR** | `Teklia/IAM-line` (full: **10,373** lines) | `datasets/full_benchmarks/iam_handwriting_en_10373/` & `datasets/ocr_en/` | 60 stratified test lines (`seed=42`) | Verbatim human transcription |
| **Printed EN STEM OCR** | 200-DPI textbook excerpts rendered from indexed STEM corpus | `datasets/printed_stem_en/` | 15 excerpts (`seed=42`) | Exact textbook ground truth |
| **Arabic Handwriting OCR (Lines)** | `KHATT v1.0` (full: **6,673** lines) | `datasets/full_benchmarks/khatt_handwriting_ar_full/` & `datasets/ocr_ar/` | 60 stratified test lines (`seed=42`) | Verbatim Arabic transcription |
| **Real Private Egyptian Notes** | Private multi-color handwritten notebook (`و4.pdf`, **31** full pages, never published online — 100% contamination-free) | `datasets/egyptian_arabic_notes/` | **ALL 30 non-blank pages** (10 dev + 20 unseen held-out) + blank page 31 | Verbatim Arabic full-page ground truth |
| **Chart & Graph Extraction** | `HuggingFaceM4/ChartQA` (val+test: **4,420** charts; train 28,299 cached) | `datasets/full_benchmarks/chartqa_4420/` & `datasets/chartqa/` | 60 test charts (`seed=42`) | Numeric/string target answers |
| **Hybrid STEM RAG & Grading** | `allenai/sciq` (**13,679** STEM Q&As) + 4 Held-Out University Test Banks (strictly excluded from index) | `datasets/full_benchmarks/sciq_stem_13679/` & `datasets/rag_mcq_pool.json` (1,665+ MCQs) | 80 EN MCQs + 60 AR cross-lingual + 20 Out-of-Scope + 60 Grading pairs (×2) | Verified answer keys & 50/50 correct/wrong student answers |
| **Document Auto-Scan (CamScanner)** | Real shadowed/angled smartphone student pages | `datasets/scan_photos/` (155 photos) | 30 randomly sampled real photos (`seed=42`) | Valid 4-point page detection & warp |
| **Image Quality & Focus Sensor** | Real sharp pages + calibrated synthetic Gaussian blur (`sigma=18`) + blank pages (+ real blank page 31 of `و4.pdf`) | `eval/eval_quality.py` | 45 pages (15 sharp / 15 blurry / 15 blank) | Binary Pass/Reject ground truth |

---

## 2. Evaluation Metrics & Acceptance Rubric

| Component | Primary Metric(s) | Formula / Definition | Target Threshold |
|---|---|---|---:|
| **Handwriting & Printed OCR** | Character Accuracy (`1 - CER`), Word Accuracy (`1 - WER`), Word F1 | Standard Levenshtein edit distance (`jiwer`) + bag-of-words F1 on multi-column full notebook pages | ≥ 80% Char Acc |
| **Automated Grading** | Accuracy, Precision, Recall, F1-Score, 95% Wilson CI, Confusion Matrix | Predicted grade `≥ 6/10` = Correct vs `< 6/10` = Wrong on balanced 50/50 correct/wrong student responses | ≥ 80% Acc & F1 |
| **ChartQA Extraction** | Relaxed Accuracy + 95% Wilson CI | Exact string match OR within ±5% relative numeric tolerance (standard ChartQA protocol) | ≥ 80% Relaxed Acc |
| **Hybrid RAG Retrieval** | Top-5 Subject Hit Rate, MCQ Accuracy (with PAL Math Sandbox), Out-of-Scope Abstention | Correct textbook subject retrieved in Top-5; exact abstention phrase on non-STEM queries | ≥ 80% Retrieval & Abstention |
| **CamScanner v3** | Page Detection Rate, Avg Latency | Valid convex 4-corner quad / mask detected with aspect ratio `[0.25, 4.0]` | ≥ 90% Detection, < 500 ms |
| **Quality Sensor** | Classification Accuracy (TP/TN/FP/FN), Latency | Laplacian variance `< 55.0` (blur), brightness `[65, 242]`, & ink ratio `< 0.6%` (blank) | ≥ 95% Acc, < 50 ms |

---

## 3. Reproducible Production-Code Benchmark Commands (`seed=42`)
All local Edge GPU benchmarks call our actual production inference modules (`rag/ai_engine.py`, `rag/arabic_ocr.py`, `rag/pal_math.py`, `rag/retriever.py`, `rag/quality.py`, `rag/scanner.py`) with `use_cache=False`:
- `.\.venv\Scripts\python.exe eval\eval_quality.py`
- `.\.venv\Scripts\python.exe eval\eval_scan.py --max-n 30`
- `.\.venv\Scripts\python.exe eval\eval_ocr.py --edge --n 60 --seed 42`
- `.\.venv\Scripts\python.exe eval\eval_printed_ocr.py --edge --n 15 --seed 42`
- `.\.venv\Scripts\python.exe eval\eval_egyptian_pdf.py`
- `.\.venv\Scripts\python.exe eval\eval_chart.py --edge --n 60 --seed 42`
- `.\.venv\Scripts\python.exe eval\eval_grading.py --edge --both --n 60 --seed 42`
- `.\.venv\Scripts\python.exe eval\eval_rag.py --edge --skip-closed --n 80 --n-ar 60 --seed 42`
- `.\.venv\Scripts\python.exe eval\make_figures.py`
