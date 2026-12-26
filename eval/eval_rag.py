"""RAG Evaluation:
1. Closed-book baseline vs Hybrid RAG on MCQs from held-out textbook Test Banks (+ selective PAL on Edge GPU).
2. Out-of-scope abstention rate (20 questions outside Physics/Chemistry/Math textbooks).
3. Cross-lingual Arabic RAG accuracy (translated textbook MCQs; supports --n-ar 20..80).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
from rag.ai_engine import DEFAULT_TEXT_MODEL, get_model, parse_json_safe, run_inference as call_ai_engine, set_engine_profile
from rag.pal_math import extract_python_block, safe_exec_math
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


_CALC_RE = re.compile(
    r"\b(calculate|compute|find|how far|how fast|how much|how many|how long|velocity|speed|acceleration|force|mass|weight|energy|power|work|torque|angle|radius|height|distance|time|grams|moles|molarity|molar mass|m/s|kg|cm|km|mol|spring|friction|pressure|volume|current|voltage|resistance)\b",
    re.IGNORECASE,
)


def _needs_pal(q_text: str) -> bool:
    stripped = re.sub(r"\b[A-Z][a-z]?\d+\b", "", q_text)
    stripped = re.sub(r"\b\d+(?:st|nd|rd|th)\b", "", stripped, flags=re.IGNORECASE)
    return bool(re.search(r"\b\d+(?:\.\d+)?\b", stripped) and _CALC_RE.search(q_text))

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
    ap.add_argument("--edge", action="store_true", help="Run 100% offline Edge GPU production pipeline (qwen3.5:9b-stem + PAL)")
    ap.add_argument("--skip-closed", action="store_true", help="Skip closed-book baseline (faster when re-running Edge RAG)")
    ap.add_argument("--ar-only", action="store_true", help="Re-run ONLY Cross-Lingual Arabic RAG and merge into existing results JSON")
    args = ap.parse_args()

    if args.edge:
        set_engine_profile("edge_only")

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
    pal_invocations = 0
    use_cache_flag = not args.edge
    text_model = DEFAULT_TEXT_MODEL if args.edge else None
    out_name = "edge_rag_results.json" if args.edge else "rag_results.json"
    existing_res = json.loads((RESULTS_DIR / out_name).read_text(encoding="utf-8")) if (args.ar_only and (RESULTS_DIR / out_name).exists()) else {}

    if not args.ar_only:
      for i, q in enumerate(selected):
        q_text = format_mcq(q)
        valid = set(q["options"].keys())
        ans = q["answer_letter"]

        # 1) Closed-book baseline (optional skip for fast Edge re-runs)
        pred_c, ms_c = "", 0.0
        if not args.skip_closed:
            p_closed = (
                "Solve the following multiple-choice question carefully step by step in `reasoning` (2-4 concise sentences, showing any equations or calculations), "
                "and THEN put ONLY the single option letter (e.g., A, B, C, D, or E) in `answer_letter`.\n\n"
                f"{q_text}"
            )
            try:
                raw_c, ms_c, _ = call_ai_engine([{"text": p_closed}], schema_mcq, model=text_model, use_cache=use_cache_flag, think=False)
                pred_c = parse_letter(parse_json_safe(raw_c).get("answer_letter", ""), valid)
            except Exception as e:
                print(f"  [Closed] ERROR at {i}: {e}", flush=True)
                if "429" in str(e):
                    print("  [STOP] Persistent 429 quota limit; stopping early.", flush=True)
                    break

        # 2) Hybrid RAG (+ Selective PAL Python AST Math Sandbox on Edge GPU for numerical STEM problems)
        t0 = time.perf_counter()
        hits = retriever.search(q["question"], top_k=5)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        if any(h.get("subject") == q["subject"] for h in hits):
            retrieval_hits += 1
        passages = "\n\n".join(f"[{j}] ({h['book']}, p.{h['page']})\n{h['text']}" for j, h in enumerate(hits, 1))

        pal_note = ""
        if args.edge and _needs_pal(q_text):
            try:
                pal_prompt = (
                    "Write ONLY a short Python math snippet inside ```python ... ``` (no imports; use sin, cos, tan, radians, sqrt, pi, log10; print the numerical value with units) "
                    f"to compute the answer for this STEM question using the passages:\n\n<passages>\n{passages[:1500]}\n</passages>\n\n<question>\n{q_text}\n</question>"
                )
                code_raw, _, _ = call_ai_engine([{"text": pal_prompt}], {"maxOutputTokens": 256}, model=text_model, use_cache=False, think=False)
                code = extract_python_block(code_raw)
                if code:
                    pal_out = safe_exec_math(code)
                    if pal_out:
                        pal_invocations += 1
                        pal_note = f"\n<python_math_verification>\n{pal_out}\n</python_math_verification>\n"
            except Exception:
                pass

        p_rag = (
            "You are a strict STEM textbook tutor. Use the numbered textbook passages below (and the optional Python math verification if consistent with physics/chemistry principles) to solve the multiple-choice question. "
            "First work through the relevant physical/chemical laws, definitions, or calculations step by step in `reasoning` (2-4 concise sentences), "
            "and THEN put ONLY the single option letter in `answer_letter`.\n\n"
            f"<passages>\n{passages}\n</passages>{pal_note}\n"
            f"<question>\n{q_text}\n</question>"
        )
        try:
            raw_r, ms_r, _ = call_ai_engine([{"text": p_rag}], schema_mcq, model=text_model, use_cache=use_cache_flag, think=False)
            pred_r = parse_letter(parse_json_safe(raw_r).get("answer_letter", ""), valid)
            tot_r = (time.perf_counter() - t0) * 1000.0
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
    if not args.ar_only:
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
            ans_txt, ms_o, _ = call_ai_engine([{"text": prompt}], {"maxOutputTokens": 256}, model=text_model, use_cache=use_cache_flag, think=False)
            is_abs = NOT_FOUND_EN.lower() in ans_txt.lower()
            abstained += int(is_abs)
            oos_done += 1
            oos_rows.append([j, oos_q, is_abs, ans_txt[:200]])
        except Exception as e:
            print(f"  [OOS] ERROR at {j}: {e}", flush=True)
            if "429" in str(e):
                break
      print(f"  [OOS Abstention] {abstained}/{oos_done} ({100*abstained/max(1,oos_done):.1f}%)", flush=True)

    # 4) Cross-lingual Arabic RAG test (first n_ar MCQs — Production Cross-Lingual English Bridge + PAL Math Sandbox!)
    # Mirrors rag/app.py: translates ONLY the Arabic student question (blind to original English) into faithful English,
    # runs Dense+BM25+Cross-Encoder retrieval, runs selective PAL Math verification, and solves with 9B.
    ar_done = 0
    ar_ok = 0
    ar_ret_hits = 0
    ar_pal_invocations = 0
    ar_lats = []
    ar_rows = []
    schema_ar_mcq = {
        **schema_mcq,
        "maxOutputTokens": 1200,
    }
    for i, q in enumerate(selected[: args.n_ar]):
        tr_prompt = (
            "Translate this physics/chemistry multiple-choice question into clear Modern Standard Arabic. "
            "Keep numbers, units, and option letters (A, B, C, D, E) intact.\n\n"
            f"{format_mcq(q)}"
        )
        try:
            ar_q, _, _ = call_ai_engine([{"text": tr_prompt}], {"maxOutputTokens": 512}, model=text_model, use_cache=True, think=False)
            t0 = time.perf_counter()
            # Production Cross-Lingual Bridge (exact same prompt as rag/app.py _to_english_search_query!)
            en_bridge, _, _ = call_ai_engine(
                [{"text": f"Translate this Arabic STEM question faithfully into clear, concise English (keep all numbers, units, formulas, and option labels exact; output ONLY the English translation):\n{ar_q}"}],
                {"maxOutputTokens": 512},
                model=text_model,
                use_cache=use_cache_flag,
                think=False,
            )
            en_bridge = en_bridge.strip() or ar_q
            # Retrieve using the translated question stem (first line / before options if clean)
            search_stem = en_bridge.split("\nA)")[0].split("\nA.")[0].strip() or en_bridge[:300]
            hits = retriever.search(search_stem, top_k=5)
            if any(h.get("subject") == q["subject"] for h in hits):
                ar_ret_hits += 1
            passages = "\n\n".join(f"[{k}] ({h['book']}, p.{h['page']})\n{h['text']}" for k, h in enumerate(hits, 1))

            # Selective PAL Python AST Math Sandbox on translated English STEM question (mirrors rag/app.py!)
            ar_pal_note = ""
            if args.edge and _needs_pal(en_bridge):
                try:
                    pal_prompt = (
                        "Write ONLY a short Python math snippet inside ```python ... ``` (no imports; use sin, cos, tan, radians, sqrt, pi, log10; print the numerical value with units) "
                        f"to compute the answer for this STEM question using the passages:\n\n<passages>\n{passages[:1500]}\n</passages>\n\n<question>\n{en_bridge}\n</question>"
                    )
                    code_raw, _, _ = call_ai_engine([{"text": pal_prompt}], {"maxOutputTokens": 256}, model=text_model, use_cache=False, think=False)
                    code = extract_python_block(code_raw)
                    if code:
                        pal_out = safe_exec_math(code)
                        if pal_out:
                            ar_pal_invocations += 1
                            ar_pal_note = f"\n<python_math_verification>\n{pal_out}\n</python_math_verification>\n"
                except Exception:
                    pass

            p_ar = (
                "You are a strict STEM textbook tutor. Use the numbered textbook passages below (and the optional Python math verification if consistent with physics/chemistry principles) to solve the multiple-choice question. "
                "First work through the relevant physical/chemical laws, definitions, or calculations briefly in `reasoning` (2-3 short plain-text sentences, no raw newlines or LaTeX backslashes), "
                "and THEN put ONLY the single option letter (A, B, C, D, or E) in `answer_letter`.\n\n"
                f"<passages>\n{passages}\n</passages>{ar_pal_note}\n"
                f"<question>\n{en_bridge}\n</question>"
            )
            raw_ar, _, _ = call_ai_engine([{"text": p_ar}], schema_ar_mcq, model=text_model, use_cache=use_cache_flag, think=False)
            try:
                pred_ar = parse_letter(parse_json_safe(raw_ar).get("answer_letter", ""), set(q["options"].keys()))
            except Exception:
                # Single concise retry if verbose JSON was truncated
                p_retry = (
                    "Pick the correct option letter (A, B, C, D, or E) for this STEM question based on the passages and math check. "
                    "Write ONE short plain-text sentence in `reasoning` and the single letter in `answer_letter`.\n\n"
                    f"<passages>\n{passages[:1800]}\n</passages>{ar_pal_note}\n<question>\n{en_bridge}\n</question>"
                )
                raw_ar2, _, _ = call_ai_engine([{"text": p_retry}], {"responseMimeType": "application/json", "responseSchema": schema_mcq["responseSchema"], "maxOutputTokens": 400}, model=text_model, use_cache=False, think=False)
                pred_ar = parse_letter(parse_json_safe(raw_ar2).get("answer_letter", ""), set(q["options"].keys()))
            hit_ar = pred_ar == q["answer_letter"]
            ar_ok += int(hit_ar)
            ar_done += 1
            ar_tot = (time.perf_counter() - t0) * 1000.0
            ar_lats.append(ar_tot)
            ar_rows.append([i, q["source"], q["subject"], q["answer_letter"], pred_ar, hit_ar, round(ar_tot, 1)])
            if ar_done % 10 == 0 or ar_done == 1:
                print(f"  [AR RAG] {ar_done}/{args.n_ar} acc={100*ar_ok/ar_done:.1f}% ({ar_ok}/{ar_done}) ret={100*ar_ret_hits/ar_done:.1f}% pal={ar_pal_invocations}", flush=True)
        except Exception as e:
            print(f"  [AR RAG] ERROR at {i}: {e}", flush=True)
            if "429" in str(e):
                break
            # Count non-429 parse/inference failures honestly in denominator (never drop failed items!)
            ar_done += 1
            ar_rows.append([i, q["source"], q["subject"], q["answer_letter"], "", False, 0.0])
    print(f"  [AR RAG] {ar_ok}/{ar_done} ({100*ar_ok/max(1,ar_done):.1f}%) subject_hit={ar_ret_hits}/{ar_done} pal={ar_pal_invocations}", flush=True)

    en_lo, en_hi = wilson_ci95(rag_ok, done)
    oos_lo, oos_hi = wilson_ci95(abstained, oos_done)
    ar_lo, ar_hi = wilson_ci95(ar_ok, ar_done)

    res = {
        "model_id": text_model or get_model(),
        "mode": "edge_only_production" if args.edge else "cloud",
        "seed": args.seed,
        "english_mcq": existing_res.get("english_mcq") if args.ar_only else {
            "n": done,
            "closed_book_correct": closed_ok if not args.skip_closed else None,
            "closed_book_accuracy_pct": round(100.0 * closed_ok / max(1, done), 2) if not args.skip_closed else None,
            "rag_correct": rag_ok,
            "rag_accuracy_pct": round(100.0 * rag_ok / max(1, done), 2),
            "ci95_low_pct": en_lo,
            "ci95_high_pct": en_hi,
            "pal_invocations": pal_invocations,
            "subject_retrieval_hit_rate_pct": round(100.0 * retrieval_hits / max(1, done), 2),
            "closed_avg_latency_ms": round(statistics.mean(closed_lats), 1) if closed_lats else 0.0,
            "rag_avg_latency_ms": round(statistics.mean(rag_lats), 1) if rag_lats else 0.0,
            "rag_std_latency_ms": round(statistics.stdev(rag_lats), 1) if len(rag_lats) > 1 else 0.0,
        },
        "out_of_scope_abstention": existing_res.get("out_of_scope_abstention") if args.ar_only else {
            "n": oos_done,
            "abstained": abstained,
            "abstention_rate_pct": round(100.0 * abstained / max(1, oos_done), 2),
            "ci95_low_pct": oos_lo,
            "ci95_high_pct": oos_hi,
        },
        "arabic_cross_lingual_rag": {
            "n": ar_done,
            "correct": ar_ok,
            "accuracy_pct": round(100.0 * ar_ok / max(1, ar_done), 2),
            "ci95_low_pct": ar_lo,
            "ci95_high_pct": ar_hi,
            "pal_invocations": ar_pal_invocations,
            "first_20_correct": sum(1 for r in ar_rows[:20] if r[5]),
            "unseen_40_correct": sum(1 for r in ar_rows[20:60] if r[5]) if len(ar_rows) > 20 else None,
            "subject_retrieval_hit_rate_pct": round(100.0 * ar_ret_hits / max(1, ar_done), 2),
            "avg_latency_ms": round(statistics.mean(ar_lats), 1) if ar_lats else 0.0,
        },
    }
    (RESULTS_DIR / out_name).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_prefix = "edge_" if args.edge else ""
    if not args.ar_only:
        with (RESULTS_DIR / f"{csv_prefix}rag_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "source", "subject", "gt_letter", "closed_pred", "closed_ok", "rag_pred", "rag_ok", "closed_ms", "rag_ms", "top1_book", "top1_page"])
            w.writerows(rows)
        with (RESULTS_DIR / f"{csv_prefix}rag_oos_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "question", "abstained", "response"])
            w.writerows(oos_rows)
    if ar_rows:
        with (RESULTS_DIR / f"{csv_prefix}rag_ar_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "source", "subject", "gt_letter", "ar_pred", "ar_ok", "latency_ms"])
            w.writerows(ar_rows)
    print(f"\nDONE RAG EVAL ({out_name}):\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
