"""Chart extraction & QA evaluation on HuggingFaceM4/ChartQA (test split)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import math
from PIL import Image

from rag.ai_engine import DEFAULT_CHART_MODEL, get_model, image_part, parse_json_safe, run_inference as call_ai_engine, set_engine_profile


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


def parse_number(s: str) -> float | None:
    s = str(s).strip().replace(",", "").replace("%", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def relaxed_correct(pred: str, targets: list[str], tol: float = 0.05) -> bool:
    """Standard ChartQA relaxed accuracy (5% numeric tolerance, exact lowercase otherwise)."""
    p = str(pred).strip().lower()
    p_num = parse_number(p)
    for t in targets:
        ts = str(t).strip().lower()
        if p == ts:
            return True
        # Handle percentage / numeric answers
        t_num = parse_number(ts)
        if t_num is not None and p_num is not None:
            if t_num == 0:
                if abs(p_num) < 1e-6:
                    return True
            elif abs(p_num - t_num) / abs(t_num) <= tol:
                return True
        # Also allow single-word answer contained cleanly when target is non-numeric
        if t_num is None and ts and ts in p and len(p) <= len(ts) + 12:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--edge", action="store_true", help="Run 100% offline Edge GPU production pipeline (qwen3.5:4b)")
    args = ap.parse_args()

    if args.edge:
        set_engine_profile("edge_only")

    out_dir = ROOT / "datasets" / "chartqa"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"manifest_n{args.n}_s{args.seed}.json"

    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Make manifest portable across laptops/drives (e.g. D:\smart-study-ai)
        for it in items:
            if not Path(it["image_path"]).exists():
                cand = out_dir / Path(it["image_path"]).name
                if cand.exists():
                    it["image_path"] = str(cand)
    else:
        from datasets import load_dataset
        print("[DOWNLOAD] Streaming HuggingFaceM4/ChartQA (test) ...", flush=True)
        ds = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
        pool = []
        for row in ds:
            if row.get("image") is None or not row.get("query") or not row.get("label"):
                continue
            labels = row["label"] if isinstance(row["label"], list) else [str(row["label"])]
            pool.append((row["image"], str(row["query"]), [str(x) for x in labels]))
            if len(pool) >= max(args.n * 4, 240):
                break
        rng = random.Random(args.seed)
        rng.shuffle(pool)
        items = []
        for i, (img, q, labels) in enumerate(pool[: args.n]):
            if not isinstance(img, Image.Image):
                img = Image.open(io.BytesIO(img["bytes"]))
            img = img.convert("RGB")
            ip = out_dir / f"chart_{i:03d}.png"
            img.save(ip, format="PNG")
            items.append({"idx": i, "image_path": str(ip), "query": q, "labels": labels})
        manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {len(items)} ChartQA samples to {out_dir}", flush=True)

    schema = {
        "responseMimeType": "application/json",
        "responseSchema": {
            "type": "OBJECT",
            "properties": {
                "chart_type": {"type": "STRING"},
                "reasoning": {"type": "STRING"},
                "answer": {"type": "STRING"},
            },
            "required": ["chart_type", "reasoning", "answer"],
        },
        "maxOutputTokens": 512,
    }

    rows = []
    correct = 0
    lats = []
    done = 0
    for it in items:
        b = Path(it["image_path"]).read_bytes()
        prompt = (
            "Read the chart/graph carefully (axes, labels, values, legend). "
            f"Answer the question with ONLY the final short value or word in the `answer` field (no sentence, no units unless asked).\nQuestion: {it['query']}"
        )
        try:
            raw, ms, cached = call_ai_engine(
                [image_part(b, "image/png"), {"text": prompt}],
                schema,
                model=DEFAULT_CHART_MODEL if args.edge else None,
                use_cache=not args.edge,
                think=False,
            )
            parsed = parse_json_safe(raw)
            ans = str(parsed.get("answer", "")).strip()
            ctype = str(parsed.get("chart_type", ""))
        except Exception as e:
            print(f"  [ChartQA] ERROR at {it['idx']}: {e}", flush=True)
            if "429" in str(e):
                print("  [STOP] Persistent 429; stopping early.", flush=True)
                break
            ans, ctype, ms, cached = "", "error", 0.0, False

        ok = relaxed_correct(ans, it["labels"])
        if ok:
            correct += 1
        done += 1
        if ms > 0:
            lats.append(ms)
        rows.append([it["idx"], ctype, it["query"], "|".join(it["labels"]), ans, ok, round(ms, 1)])
        if done % 10 == 0 or done == 1:
            print(f"  [ChartQA] {done}/{len(items)} running_acc={100*correct/done:.1f}% ({'cache' if cached else f'{ms:.0f}ms'})", flush=True)

    acc = (100.0 * correct / done) if done else 0.0
    ci_lo, ci_hi = wilson_ci95(correct, done)
    res = {
        "dataset": "HuggingFaceM4/ChartQA",
        "split": "test",
        "seed": args.seed,
        "model_id": DEFAULT_CHART_MODEL if args.edge else get_model(),
        "production_function": "rag.ai_engine.run_inference(model=qwen3.5:4b, think=False)" if args.edge else "cloud",
        "n": done,
        "correct": correct,
        "relaxed_accuracy_pct": round(acc, 2),
        "ci95_low_pct": ci_lo,
        "ci95_high_pct": ci_hi,
        "tolerance": "5% numeric / exact string",
        "avg_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "std_latency_ms": round(statistics.stdev(lats), 1) if len(lats) > 1 else 0.0,
    }
    out_name = "edge_chart_results.json" if args.edge else "chart_results.json"
    (RESULTS_DIR / out_name).write_text(json.dumps(res, indent=2), encoding="utf-8")
    csv_name = "edge_chart_samples.csv" if args.edge else "chart_samples.csv"
    with (RESULTS_DIR / csv_name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "chart_type", "query", "targets", "prediction", "correct", "latency_ms"])
        w.writerows(rows)
    print(f"\nDONE ChartQA ({out_name}): {res}", flush=True)


if __name__ == "__main__":
    main()
