"""Grading evaluation: 50/50 correct vs wrong synthetic student answers built from Test Bank MCQs.

Evaluates TWO conditions separately:
- with_reference: reference answer provided + textbook passages
- no_reference (--no-reference): reference omitted, must judge strictly from textbook passages only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from eval.parse_testbanks import parse_all_test_banks
from rag.ai_engine import DEFAULT_TEXT_MODEL, DEFAULT_VISION_MODEL, get_model, parse_json_safe, run_inference as call_ai_engine, set_engine_profile
from rag.retriever import HybridRetriever


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_condition(
    retriever: HybridRetriever,
    selected: list[dict],
    seed: int,
    use_reference: bool,
    max_score: float = 10.0,
    edge: bool = False,
) -> tuple[dict, list[list]]:
    rng = random.Random(seed + 200)
    cond_name = "with_reference" if use_reference else "no_reference"
    # Exact same model routing as production rag/app.py /grade:
    # With Rubric -> qwen3.5:4b (fast 100% GPU), Textbooks-Only -> qwen3.5:9b-stem (100% GPU)
    cond_model = (DEFAULT_VISION_MODEL if use_reference else DEFAULT_TEXT_MODEL) if edge else None

    # Feedback/reasoning BEFORE score so the grader analyzes correctness first!
    schema = {
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "feedback": {"type": "STRING"},
                "score": {"type": "NUMBER"},
            },
            "required": ["feedback", "score"],
        },
        "maxOutputTokens": 1500,
    }

    tp = tn = fp = fn = 0
    lats = []
    rows = []
    done = 0

    for i, q in enumerate(selected):
        is_correct = (i % 2 == 0)
        if is_correct:
            student_text = q["answer_text"]
        else:
            wrong_opts = [v for k, v in q["options"].items() if k != q["answer_letter"]]
            student_text = rng.choice(wrong_opts)

        hits = retriever.search(q["question"], top_k=5)
        passages = "\n\n".join(f"[{j}] ({h['book']}, p.{h['page']})\n{h['text']}" for j, h in enumerate(hits, 1))
        ref_text = q["answer_text"] if use_reference else "(not provided)"
        prompt = f"""You are a fair, strict, curriculum-grounded homework grader.
Grade the student's answer out of {max_score}.
Rules:
- FIRST, inside "feedback" (keep it concise: 2-4 plain-text sentences, avoid raw LaTeX backslashes), solve or verify the question step-by-step against the reference answer (if provided) and textbook passages BEFORE deciding the numeric "score".
- Judge correctness ONLY against the reference answer (if provided) and textbook passages.
- Give {max_score} if correct, 0 if clearly wrong.
<question>
{q['question']}
</question>
<reference_answer_or_rubric>
{ref_text}
</reference_answer_or_rubric>
<textbook_passages>
{passages}
</textbook_passages>
<student_answer>
{student_text}
</student_answer>"""
        try:
            raw, ms, _ = call_ai_engine([{"text": prompt}], schema, model=cond_model, use_cache=not edge, think=False)
            score = max(0.0, min(max_score, float(parse_json_safe(raw).get("score", 0.0))))
        except Exception as e:
            print(f"  [GRADE {cond_name}] ERROR at {i}: {e}", flush=True)
            if "429" in str(e):
                break
            continue

        pred_correct = score >= (0.6 * max_score)
        if is_correct and pred_correct:
            tp += 1
        elif (not is_correct) and (not pred_correct):
            tn += 1
        elif (not is_correct) and pred_correct:
            fp += 1
        else:
            fn += 1
        done += 1
        lats.append(ms)
        rows.append([cond_name, i, q["source"], is_correct, score, pred_correct, round(ms, 1)])
        if done % 10 == 0 or done == 1:
            print(f"  [GRADE {cond_name}] {done}/{len(selected)} acc={100*(tp+tn)/done:.1f}% (TP={tp} TN={tn} FP={fp} FN={fn})", flush=True)

    acc = 100.0 * (tp + tn) / max(1, done)
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    ci_lo, ci_hi = wilson_ci95(tp + tn, done)
    summary = {
        "condition": cond_name,
        "model_id": cond_model or get_model(),
        "n": done,
        "threshold": ">= 6 / 10 counts as correct",
        "accuracy_pct": round(acc, 2),
        "ci95_low_pct": ci_lo,
        "ci95_high_pct": ci_hi,
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "f1_pct": round(f1, 2),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "avg_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
    }
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="Total graded answers per condition (50% correct, 50% wrong)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-reference", action="store_true", help="Run ONLY the passages-only (no reference) condition")
    ap.add_argument("--both", action="store_true", help="Run both with_reference and no_reference conditions")
    ap.add_argument("--edge", action="store_true", help="Run 100% offline Edge GPU production routing (4B Rubric + 9B Book-Only)")
    args = ap.parse_args()

    if args.edge:
        set_engine_profile("edge_only")

    retriever = HybridRetriever()
    if not retriever.load():
        raise RuntimeError("RAG index not built yet!")

    pool_path = ROOT / "datasets" / "rag_mcq_pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
    else:
        pool = parse_all_test_banks(max_pages_per_bank=150)
        pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = random.Random(args.seed + 100)
    rng.shuffle(pool)
    selected = pool[: args.n]

    out_path = RESULTS_DIR / ("edge_grading_results.json" if args.edge else "grading_results.json")
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    res["model_id"] = f"{DEFAULT_VISION_MODEL} (rubric) + {DEFAULT_TEXT_MODEL} (book-only)" if args.edge else get_model()
    res["seed"] = args.seed
    res["dataset_note"] = "Synthetic student answers built from held-out Test Bank MCQ options (50% correct, 50% wrong)"
    res.setdefault("conditions", {})

    all_rows = []
    if args.both:
        conds = [True, False]
    elif args.no_reference:
        conds = [False]
    else:
        conds = [True]

    for use_ref in conds:
        s, rows = run_condition(retriever, selected, args.seed, use_ref, edge=args.edge)
        res["conditions"][s["condition"]] = s
        all_rows.extend(rows)

    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    csv_path = RESULTS_DIR / ("edge_grading_samples.csv" if args.edge else "grading_samples.csv")
    write_header = not csv_path.exists() or args.both
    mode = "w" if args.both else "a"
    with csv_path.open(mode, encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["condition", "idx", "source", "gt_correct", "ai_score", "pred_correct", "latency_ms"])
        w.writerows(all_rows)
    print(f"\nDONE GRADING EVAL:\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
