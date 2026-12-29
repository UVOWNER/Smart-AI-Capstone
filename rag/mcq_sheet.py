"""MCQ Sheet Optical Mark Reader + Self-Solving Auto-Grader (100% Local GPU).

Two-stage pipeline:
1) Split each scanned MCQ sheet into overlapping high-res halves and run Qwen3.5:4B vision
   to extract each question, its options (A-D), and the student's handwritten pen mark
   (slash, X, checkmark, or circle directly on/next to A, B, C, D).
2) Grade automatically WITHOUT an answer key by solving each extracted MCQ independently
   with Qwen3.5:9B-STEM (or compare instantaneously against an optional teacher answer key).
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Any

from PIL import Image, ImageOps

from .ai_engine import (
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    parse_json_safe,
    run_inference,
)

_READ_PROMPT = """Look very closely at each multiple-choice question in this worksheet image.
A student marked ONE answer per question using a handwritten pen slash, X, checkmark, underline, or circle directly on or next to the option letter (A., B., C., or D.).
Do NOT solve the questions — ONLY transcribe each visible question, its options, and report WHICH option letter has a handwritten pen mark on or next to it.
If a question has no handwritten mark, set "marked" to "NONE".
Return ONLY valid JSON matching this schema:
{"items": [{"q": "01", "question": "exact question text", "options": {"A": "...", "B": "...", "C": "...", "D": "..."}, "marked": "A|B|C|D|NONE"}]}"""


def _pil_to_jpeg_b64(im: Image.Image, max_side: int = 1600) -> str:
    copy = im.copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _norm_letter(val: Any) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(val or "")).upper()
    if s in ("A", "B", "C", "D"):
        return s
    if s and s[0] in ("A", "B", "C", "D") and s != "NONE":
        return s[0]
    return "NONE"


def _q_num(q_str: Any, fallback: int) -> int:
    m = re.search(r"\d+", str(q_str or ""))
    return int(m.group(0)) if m else fallback


def parse_answer_key(raw: str) -> dict[int, str]:
    """Parse flexible answer key formats: '1A 2B 3C', '1:A, 2:B', or 'A A C D A A B A D B'."""
    if not raw or not raw.strip():
        return {}
    pairs = re.findall(r"(\d+)\s*[:.\-)]*\s*([A-Da-d])\b", raw)
    if pairs:
        return {int(n): l.upper() for n, l in pairs}
    letters = re.findall(r"\b([A-Da-d])\b", raw)
    if not letters and re.fullmatch(r"[A-Da-d\s,;]+", raw.strip()):
        letters = re.findall(r"[A-Da-d]", raw)
    return {i + 1: l.upper() for i, l in enumerate(letters)}


def extract_mcq_marks_from_images(image_bytes_list: list[bytes]) -> list[dict[str, Any]]:
    """Use local Qwen3.5:4B on overlapping high-res strips to detect printed MCQs + pen marks."""
    by_q: dict[int, dict[str, Any]] = {}
    fallback_idx = 1

    for raw_bytes in image_bytes_list:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        w, h = im.size
        # Portrait/tall sheet -> split into 2 overlapping high-res bands so tiny pen marks are razor-sharp
        if h > w * 1.05:
            strips = [
                im.crop((0, int(h * 0.08), w, int(h * 0.59))),
                im.crop((0, int(h * 0.48), w, int(h * 0.98))),
            ]
        else:
            strips = [im]

        for strip in strips:
            b64 = _pil_to_jpeg_b64(strip, max_side=1600)
            parts = [
                {"text": _READ_PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
            raw, _, _ = run_inference(
                parts,
                {"responseMimeType": "application/json", "maxOutputTokens": 1800},
                model=DEFAULT_VISION_MODEL,
                use_cache=False,
                think=False,
            )
            parsed = parse_json_safe(raw)
            items = parsed.get("items") if isinstance(parsed, dict) else None
            if not isinstance(items, list):
                continue

            for it in items:
                if not isinstance(it, dict):
                    continue
                q_text = str(it.get("question") or "").strip()
                if len(q_text) < 4:
                    continue
                qn = _q_num(it.get("q"), fallback_idx)
                fallback_idx = max(fallback_idx, qn + 1)
                opts_raw = it.get("options") if isinstance(it.get("options"), dict) else {}
                opts = {
                    k: str(opts_raw.get(k) or opts_raw.get(k.lower()) or "").strip()
                    for k in ("A", "B", "C", "D")
                }
                marked = _norm_letter(it.get("marked"))

                entry = {
                    "num": qn,
                    "q": f"{qn:02d}",
                    "question": q_text,
                    "options": opts,
                    "student_choice": marked,
                }
                prev = by_q.get(qn)
                if prev is None:
                    by_q[qn] = entry
                else:
                    # Prefer the strip with a detected pen mark and complete options
                    prev_score = (prev["student_choice"] != "NONE") * 10 + sum(bool(v) for v in prev["options"].values())
                    new_score = (entry["student_choice"] != "NONE") * 10 + sum(bool(v) for v in entry["options"].values())
                    if new_score > prev_score:
                        by_q[qn] = entry

    return [by_q[k] for k in sorted(by_q)]


def solve_single_mcq(item: dict[str, Any], lang: str = "en") -> tuple[str, str]:
    """Solve one STEM MCQ independently using local Qwen3.5:9B-STEM (no answer key)."""
    opts_lines = "\n".join(f"{k}. {v}" for k, v in item["options"].items() if v)
    lang_note = "Write the brief explanation in Arabic." if lang == "ar" else "Write the brief explanation in English."
    prompt = (
        "Solve this STEM multiple-choice question accurately step by step, then choose the single exact correct option letter (A, B, C, or D).\n"
        "Carefully simplify trigonometric or algebraic identities first, double-check every sign and chain-rule factor, and match your final expression to the exact option.\n"
        f"{lang_note}\n\n"
        f"Question {item['q']}: {item['question']}\n"
        f"{opts_lines}\n\n"
        'Return ONLY valid JSON: {"steps": "concise 1-2 sentence derivation", "correct": "A|B|C|D"}'
    )
    raw, _, _ = run_inference(
        [{"text": prompt}],
        {"responseMimeType": "application/json", "maxOutputTokens": 320},
        model=DEFAULT_TEXT_MODEL,
        use_cache=False,
        think=False,
    )
    d = parse_json_safe(raw)
    correct = _norm_letter(d.get("correct"))
    steps = str(d.get("steps") or "").strip()
    return correct, steps


def grade_mcq_sheet(
    image_bytes_list: list[bytes],
    answer_key_raw: str = "",
    lang: str = "en",
) -> dict[str, Any]:
    """Full end-to-end MCQ sheet grading: read pen marks -> solve (or check key) -> score."""
    t0 = time.perf_counter()
    extracted = extract_mcq_marks_from_images(image_bytes_list)
    if not extracted:
        raise ValueError("No multiple-choice questions were detected in the image. Try a clearer photo.")

    key_map = parse_answer_key(answer_key_raw)
    use_key = bool(key_map)
    results = []
    for idx, item in enumerate(extracted, 1):
        qn = item["num"]
        if use_key and (qn in key_map or idx in key_map):
            correct = key_map.get(qn, key_map.get(idx, "NONE"))
            explanation = "Checked against teacher answer key."
            source = "answer_key"
        else:
            try:
                correct, explanation = solve_single_mcq(item, lang=lang)
            except Exception as exc:
                correct, explanation = "NONE", f"Could not solve automatically: {exc}"
            source = "ai_self_solved"

        student = item["student_choice"]
        is_correct = student in ("A", "B", "C", "D") and student == correct
        results.append(
            {
                "num": qn,
                "q": item["q"],
                "question": item["question"],
                "options": item["options"],
                "student_choice": student,
                "correct_choice": correct,
                "is_correct": is_correct,
                "explanation": explanation,
                "source": source,
            }
        )

    score = sum(1 for r in results if r["is_correct"])
    total = len(results)
    return {
        "score": score,
        "total": total,
        "pct": round(100.0 * score / max(1, total), 1),
        "mode": "answer_key" if use_key else "ai_self_solved",
        "vision_model": DEFAULT_VISION_MODEL,
        "solver_model": None if use_key else DEFAULT_TEXT_MODEL,
        "items": results,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0),
    }
