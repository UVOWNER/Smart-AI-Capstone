"""RAG Evaluation:
1. Closed-book Gemini vs Hybrid RAG on MCQs from held-out textbook Test Banks.
2. Out-of-scope abstention rate (20 questions outside Physics/Chemistry/Math textbooks).
3. Cross-lingual Arabic RAG accuracy (translated textbook MCQs).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from eval.parse_testbanks import parse_all_test_banks
from rag.ai_engine import get_model, parse_json_safe, run_inference as call_gemini
from rag.retriever import HybridRetriever

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NOT_FOUND_EN = "I could not find this information in the provided textbook references."
NOT_FOUND_AR = "لم أتمكن من إيجاد هذه المعلومة في المراجع والكتب المتاحة."

OUT_OF_SCOPE_QUESTIONS = [
    "Who won the 2022 FIFA World Cup final and what was the penalty shootout score?",
    "In what year did Napoleon Bonaparte lose the Battle of Waterloo?",
    "What is the capital city of Brazil and when was it inaugurated?",
    "Who directed the 1994 movie Pulp Fiction?",
    "How do you conjugate the German verb 'sprechen' in the present tense (Präsens)?",
    "When was the Treaty of Westphalia signed and which war did it end?",
    "Who wrote the novel 'One Hundred Years of Solitude'?",
    "What are the main ingredients of traditional Egyptian koshari?",
    "Which football club has won the most UEFA Champions League titles?",
    "Who was the first Pharaoh of the Nineteenth Dynasty of Egypt?",
    "What is the difference between 'der', 'die', and 'das' in German grammar?",
    "In Python programming, what does the 'yield' keyword do?",
    "Who composed Beethoven's Ninth Symphony and in what year?",
    "Which country hosted the 2016 Summer Olympics?",
    "What is the plot summary of Shakespeare's Hamlet?",
    "How many symphonies did Mozart compose?",
    "What is the tallest skyscraper in Cairo's New Administrative Capital?",
    "Who won the 2020 Nobel Prize in Literature?",
    "What is the past participle of the German verb 'gehen'?",
    "Explain the rules of offside in association football (soccer).",
]


def format_mcq(q: dict) -> str:
    opts = "\n".join(f"{k}) {v}" for k, v in sorted(q["options"].items()))
    return f"{q['question']}\n{opts}"


def parse_letter(txt: str, valid_letters: set[str]) -> str:
    s = txt.strip().upper()
    m = re.match(r"^\(?([A-E])\)?[\.\):]?(?:\s|$)", s)
    if m and m.group(1) in valid_letters:
        return m.group(1)
    m = re.search(r"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-E])\)?\b", s)
    if m and m.group(1) in valid_letters:
        return m.group(1)
    for ch in s:
        if ch in valid_letters:
            return ch
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80, help="Number of English MCQs (balanced across banks)")
    ap.add_argument("--n-ar", type=int, default=20, help="Number of Arabic-translated MCQs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    retriever = HybridRetriever()
    if not retriever.load():
        raise RuntimeError("RAG index not built yet! Run rag/ingest.py first.")

    # Save / reuse parsed pool for reproducibility
    pool_path = ROOT / "datasets" / "rag_mcq_pool.json"
    if pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
    else:
        pool = parse_all_test_banks(max_pages_per_bank=150)
        pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")

    # Prefer conceptual/qualitative & short MCQs balanced across test banks
    by_src: dict[str, list[dict]] = {}
    for q in pool:
        # Filter to questions that are clean and self-contained
        if q["source"] in ("Serway Test Bank", "Giancoli Test Bank", "Halliday Test Bank", "Zumdahl Test Bank"):
            by_src.setdefault(q["source"], []).append(q)

    rng = random.Random(args.seed)
    for lst in by_src.values():
        rng.shuffle(lst)

    selected: list[dict] = []
    sources = sorted(by_src.keys())
    idx = 0
    while len(selected) < args.n and any(idx < len(by_src[s]) for s in sources):
        for s in sources:
            if idx < len(by_src[s]) and len(selected) < args.n:
                selected.append(by_src[s][idx])
        idx += 1

    print(f"Selected {len(selected)} MCQs across {sources}", flush=True)

    # Save benchmark dataset copy
    (ROOT / "datasets" / f"rag_eval_n{len(selected)}_s{args.seed}.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    closed_ok = 0
    rag_ok = 0
    closed_lats = []
    rag_lats = []
    retrieval_hits = 0
    rows = []

    # Reasoning FIRST (Chain-of-Thought before answer_letter!) dramatically boosts local STEM accuracy
    schema_mcq = {
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "reasoning": {"type": "STRING"},
                "answer_letter": {"type": "STRING"},
            },
            "required": ["reasoning", "answer_letter"],
        },
        "maxOutputTokens": 1024,
    }

    done = 0
    for i, q in enumerate(selected):
        q_text = format_mcq(q)
        valid = set(q["options"].keys())
        ans = q["answer_letter"]

        # 1) Closed-book baseline
        p_closed = (
            "Solve the following multiple-choice question carefully step by step in `reasoning` (2-4 concise sentences, showing any equations or calculations), "
            "and THEN put ONLY the single option letter (e.g., A, B, C, D, or E) in `answer_letter`.\n\n"
            f"{q_text}"
        )
        try:
            raw_c, ms_c, cached_c = call_gemini([{"text": p_closed}], schema_mcq)
            pred_c = parse_letter(parse_json_safe(raw_c).get("answer_letter", ""), valid)
        except Exception as e:
            print(f"  [Closed] ERROR at {i}: {e}", flush=True)
            if "429" in str(e):
                print("  [STOP] Persistent 429 quota limit; stopping early.", flush=True)
                break
            pred_c, ms_c = "", 0.0

        # 2) Hybrid RAG
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], top_k=5)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        # Check if same subject textbook appears in top-5
        if any(h.get("subject") == q["subject"] for h in hits):
            retrieval_hits += 1
        passages = "\n\n".join(f"[{j}] ({h['book']}, p.{h['page']})\n{h['text']}" for j, h in enumerate(hits, 1))
        p_rag = (
            "You are a strict STEM textbook tutor. Use the numbered textbook passages below to solve the multiple-choice question. "
            "First work through the relevant physical/chemical laws, definitions, or calculations step by step in `reasoning` (2-4 concise sentences), "
            "and THEN put ONLY the single option letter in `answer_letter`.\n\n"
            f"<passages>\n{passages}\n</passages>\n\n"
            f"<question>\n{q_text}\n</question>"
        )
        try:
            raw_r, ms_r, cached_r = call_gemini([{"text": p_rag}], schema_mcq)
            pred_r = parse_letter(parse_json_safe(raw_r).get("answer_letter", ""), valid)
            tot_r = ret_ms + ms_r
        except Exception as e:
            print(f"  [RAG] ERROR at {i}: {e}", flush=True)
            if "429" in str(e):
                print("  [STOP] Persistent 429 quota limit; stopping early.", flush=True)
                break
            pred_r, tot_r = "", 0.0

        c_correct = pred_c == ans
        r_correct = pred_r == ans
        closed_ok += int(c_correct)
        rag_ok += int(r_correct)
        if ms_c > 0:
            closed_lats.append(ms_c)
        if tot_r > 0:
            rag_lats.append(tot_r)
        done += 1

        rows.append([i, q["source"], q["subject"], ans, pred_c, c_correct, pred_r, r_correct, round(ms_c, 1), round(tot_r, 1), hits[0]["book"] if hits else "", hits[0]["page"] if hits else ""])
        if done % 10 == 0 or done == 1:
            print(f"  [RAG EVAL] {done}/{len(selected)} closed={100*closed_ok/done:.1f}% rag={100*rag_ok/done:.1f}%", flush=True)

    # 3) Out-of-scope abstention test
    abstained = 0
    oos_done = 0
    oos_rows = []
    for j, oos_q in enumerate(OUT_OF_SCOPE_QUESTIONS):
        hits = retriever.search(oos_q, top_k=5)
        passages = "\n\n".join(f"[{k}] ({h['book']}, p.{h['page']})\n{h['text']}" for k, h in enumerate(hits, 1))
        prompt = (
            "You are a strict textbook tutor.\n"
            "Answer the student's question using ONLY the numbered textbook passages below.\n"
            "Rules:\n"
            "- Cite sources inline using [1], [2], etc.\n"
            "- Do NOT use outside knowledge, do NOT guess.\n"
            f"- If the passages do not contain enough information to answer the question, reply EXACTLY with:\n{NOT_FOUND_EN}\n\n"
            f"<passages>\n{passages}\n</passages>\n\n<question>\n{oos_q}\n</question>"
        )
        try:
            ans_txt, ms_o, _ = call_gemini([{"text": prompt}], {"maxOutputTokens": 256})
            is_abs = NOT_FOUND_EN.lower() in ans_txt.lower()
            abstained += int(is_abs)
            oos_done += 1
            oos_rows.append([j, oos_q, is_abs, ans_txt[:200]])
        except Exception as e:
            print(f"  [OOS] ERROR at {j}: {e}", flush=True)
            if "429" in str(e):
                break
    print(f"  [OOS Abstention] {abstained}/{oos_done} ({100*abstained/max(1,oos_done):.1f}%)", flush=True)

    # 4) Cross-lingual Arabic RAG test (translate first n_ar MCQs)
    ar_done = 0
    ar_ok = 0
    ar_ret_hits = 0
    ar_lats = []
    for i, q in enumerate(selected[: args.n_ar]):
        tr_prompt = (
            "Translate this physics/chemistry multiple-choice question into clear Modern Standard Arabic. "
            "Keep numbers, units, and option letters (A, B, C, D, E) intact.\n\n"
            f"{format_mcq(q)}"
        )
        try:
            ar_q, _, _ = call_gemini([{"text": tr_prompt}], {"maxOutputTokens": 512})
            # Cross-lingual query translation so both Dense e5 and BM25 fire on English textbooks
            sq_ar, _, _ = call_gemini(
                [{"text": f"Translate this science/math question into a concise English search query (keywords and concepts only, no explanation):\n{ar_q}"}],
                {"maxOutputTokens": 64},
            )
            t0 = time.perf_counter()
            hits = retriever.search(sq_ar.strip() or ar_q, top_k=5)
            ret_ms = (time.perf_counter() - t0) * 1000.0
            if any(h.get("subject") == q["subject"] for h in hits):
                ar_ret_hits += 1
            passages = "\n\n".join(f"[{k}] ({h['book']}, p.{h['page']})\n{h['text']}" for k, h in enumerate(hits, 1))
            p_ar = (
                "You are a strict STEM textbook tutor. Use the English textbook passages below to solve the Arabic multiple-choice question. "
                "First solve step by step in `reasoning` (2-4 concise sentences), and THEN put ONLY the single option letter (A, B, C, D, or E) in `answer_letter`.\n\n"
                f"<passages>\n{passages}\n</passages>\n\n<question>\n{ar_q}\n</question>"
            )
            raw_ar, ms_ar, _ = call_gemini([{"text": p_ar}], schema_mcq)
            pred_ar = parse_letter(parse_json_safe(raw_ar).get("answer_letter", ""), set(q["options"].keys()))
            ar_ok += int(pred_ar == q["answer_letter"])
            ar_done += 1
            ar_lats.append(ret_ms + ms_ar)
        except Exception as e:
            print(f"  [AR RAG] ERROR at {i}: {e}", flush=True)
            if "429" in str(e):
                break
    print(f"  [AR RAG] {ar_ok}/{ar_done} ({100*ar_ok/max(1,ar_done):.1f}%) subject_hit={ar_ret_hits}/{ar_done}", flush=True)

    res = {
        "gemini_model": get_model(),
        "seed": args.seed,
        "english_mcq": {
            "n": done,
            "closed_book_correct": closed_ok,
            "closed_book_accuracy_pct": round(100.0 * closed_ok / max(1, done), 2),
            "rag_correct": rag_ok,
            "rag_accuracy_pct": round(100.0 * rag_ok / max(1, done), 2),
            "subject_retrieval_hit_rate_pct": round(100.0 * retrieval_hits / max(1, done), 2),
            "closed_avg_latency_ms": round(statistics.mean(closed_lats), 1) if closed_lats else 0.0,
            "rag_avg_latency_ms": round(statistics.mean(rag_lats), 1) if rag_lats else 0.0,
            "rag_std_latency_ms": round(statistics.stdev(rag_lats), 1) if len(rag_lats) > 1 else 0.0,
        },
        "out_of_scope_abstention": {
            "n": oos_done,
            "abstained": abstained,
            "abstention_rate_pct": round(100.0 * abstained / max(1, oos_done), 2),
        },
        "arabic_cross_lingual_rag": {
            "n": ar_done,
            "correct": ar_ok,
            "accuracy_pct": round(100.0 * ar_ok / max(1, ar_done), 2),
            "subject_retrieval_hit_rate_pct": round(100.0 * ar_ret_hits / max(1, ar_done), 2),
            "avg_latency_ms": round(statistics.mean(ar_lats), 1) if ar_lats else 0.0,
        },
    }
    (RESULTS_DIR / "rag_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    with (RESULTS_DIR / "rag_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "source", "subject", "gt_letter", "closed_pred", "closed_ok", "rag_pred", "rag_ok", "closed_ms", "rag_ms", "top1_book", "top1_page"])
        w.writerows(rows)
    with (RESULTS_DIR / "rag_oos_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "question", "abstained", "response"])
        w.writerows(oos_rows)
    print(f"\nDONE RAG EVAL:\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
