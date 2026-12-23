"""Parse MCQs + answer keys from the held-out textbook Test Bank PDFs.

Formats observed in inspect_testbanks.py:
- Serway Test_Bank.pdf:    "27. <stem> a. ... b. ... c. ... d. ... ANS: D"
- Giancoli Test Bank.pdf:  "4) <stem> A) ... B) ... C) ... D) ... Answer: D"
- Halliday Test Bank.pdf:  "21. <stem> A. ... B. ... C. ... D. ... E. ... ans: E"
- Zumdahl Ninth Ed TB:     "31. <stem> A) ... B) ... C) ... D) ... E) ... ANS: B"
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf

REF = Path(r"D:\Saeed\Materials\Refrences")

TEST_BANKS = [
    ("Serway Test Bank", "Physics", REF / "Physics" / "Serway" / "Serway Test_Bank.pdf"),
    ("Giancoli Test Bank", "Physics", REF / "Physics" / "Giancoli" / "Giancoli Test Bank.pdf"),
    ("Halliday Test Bank", "Physics", REF / "Physics" / "Haliday" / "Halliday Test Bank.pdf"),
    ("Zumdahl Test Bank", "Chemistry", REF / "Chemistry" / "Zumdahl Ninth Edition Test Bank.pdf"),
]

_BAD_STEM_HINTS = (
    "shown below",
    "figure",
    "graph below",
    "diagram",
    "beakers shown",
    "following five",
    "which of the following graphs",
    "see fig",
    "in the figure",
    "at right",
    "above is",
    "below is",
    "table below",
    "refer to",
)


def _clean(s: str) -> str:
    s = s.replace("\u00ad", "").replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_serway_like(text: str, source: str, subject: str, ans_re: re.Pattern, opt_style: str) -> list[dict]:
    items = []
    # Split blocks at question numbers like "\n 27. " or "\n4) "
    if opt_style == "lower_dot":
        q_splits = re.split(r"(?:^|\n)\s*(\d{1,3})\.\s+", text)
        opt_pat = re.compile(r"(?:^|\n|\s)([a-e])\.\s+")
    elif opt_style == "upper_dot":
        q_splits = re.split(r"(?:^|\n)\s*(\d{1,3})\.\s+", text)
        opt_pat = re.compile(r"(?:^|\n|\s)([A-E])\.\s+")
    elif opt_style == "num_dot_opt_paren":
        q_splits = re.split(r"(?:^|\n)\s*(\d{1,3})\.\s+", text)
        opt_pat = re.compile(r"(?:^|\n|\s)([A-E])\)\s+")
    else:  # paren
        q_splits = re.split(r"(?:^|\n)\s*(\d{1,3})\)\s+", text)
        opt_pat = re.compile(r"(?:^|\n|\s)([A-E])\)\s+")

    # q_splits = [preamble, num1, body1, num2, body2, ...]
    for i in range(1, len(q_splits) - 1, 2):
        body = q_splits[i + 1]
        am = ans_re.search(body)
        if not am:
            continue
        ans_letter = am.group(1).upper()
        q_part = body[: am.start()].strip()

        matches = list(opt_pat.finditer(q_part))
        if len(matches) < 4:
            continue
        # Ensure options start with A and increase cleanly
        letters = [m.group(1).upper() for m in matches]
        if letters[0] != "A":
            continue
        valid_matches = [matches[0]]
        expected_ord = ord("B")
        for m in matches[1:]:
            if ord(m.group(1).upper()) == expected_ord:
                valid_matches.append(m)
                expected_ord += 1
        if len(valid_matches) < 4:
            continue

        stem = _clean(q_part[: valid_matches[0].start()])
        if len(stem) < 25 or len(stem) > 650:
            continue
        low_stem = stem.lower()
        if any(h in low_stem for h in _BAD_STEM_HINTS):
            continue

        options: dict[str, str] = {}
        ok = True
        for j, m in enumerate(valid_matches):
            let = m.group(1).upper()
            end = valid_matches[j + 1].start() if j + 1 < len(valid_matches) else len(q_part)
            val = _clean(q_part[m.end() : end])
            # Skip options where PDF lost equation graphics (empty/tiny)
            if not val or len(val) > 220:
                ok = False
                break
            options[let] = val
        if not ok or ans_letter not in options:
            continue
        # Avoid questions with "none of these"/"all of the above" if we want cleaner RAG grading? Keep them fine for MCQ.
        items.append(
            {
                "source": source,
                "subject": subject,
                "question": stem,
                "options": options,
                "answer_letter": ans_letter,
                "answer_text": options[ans_letter],
            }
        )
    return items


def parse_all_test_banks(max_pages_per_bank: int = 200) -> list[dict]:
    all_items: list[dict] = []
    for name, subject, path in TEST_BANKS:
        if not path.exists():
            continue
        doc = pymupdf.open(path)
        limit = min(len(doc), max_pages_per_bank)
        text = "\n".join(doc[i].get_text("text") for i in range(limit))
        doc.close()

        if "Serway" in name:
            got = _parse_serway_like(text, name, subject, re.compile(r"\bANS:\s*([A-Ea-e])\b"), "lower_dot")
        elif "Giancoli" in name:
            got = _parse_serway_like(text, name, subject, re.compile(r"\bAnswer:\s*([A-E])\b"), "paren")
        elif "Halliday" in name:
            got = _parse_serway_like(text, name, subject, re.compile(r"\bans:\s*([A-Ea-e])\b"), "upper_dot")
        else:  # Zumdahl ("31. ... A) ... B) ... ANS: B")
            got = _parse_serway_like(text, name, subject, re.compile(r"\bANS:\s*([A-E])\b"), "num_dot_opt_paren")

        print(f"[TB PARSE] {name}: {len(got)} clean text MCQs from {limit} pages", flush=True)
        all_items.extend(got)
    return all_items


if __name__ == "__main__":
    qs = parse_all_test_banks(max_pages_per_bank=120)
    print(f"TOTAL clean MCQs: {len(qs)}")
    for q in qs[:3]:
        print("---", q["source"], "|", q["question"][:120], "| ANS:", q["answer_letter"], "=", q["answer_text"][:60])
