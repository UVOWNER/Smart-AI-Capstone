"""Safe, zero-import Python AST Math Sandbox for Program-Aided STEM Reasoning (PAL).

Allows Smart Study AI's local Edge GPU models (e.g. qwen3.5:9b-stem) to offload
trigonometry, quadratics, logarithms, and multi-step physics/chemistry arithmetic
to exact IEEE-754 Python execution in < 1 ms, with zero filesystem/network/import access.
"""
from __future__ import annotations

import ast
import json
import math
import re

_SAFE_MATH: dict = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
_SAFE_MATH.update(
    {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sum": sum,
        "len": len,
        "range": range,
        "zip": zip,
        "float": float,
        "int": int,
        "str": str,
        "bool": bool,
        "list": list,
        "sorted": sorted,
        "enumerate": enumerate,
    }
)

_ALLOWED_NODES = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.IfExp,
    ast.For,
    ast.If,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Break,
    ast.Continue,
)

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_block(text: str) -> str:
    m = _CODE_BLOCK_RE.search(text or "")
    return m.group(1).strip() if m else ""


def safe_exec_math(code: str) -> str:
    """Execute a pure math Python snippet inside a strict AST whitelist."""
    lines = [
        ln
        for ln in code.strip().splitlines()
        if not ln.strip().startswith(("import ", "from "))
    ]
    clean = "\n".join(lines).replace("math.", "")
    if not clean.strip():
        return ""
    tree = ast.parse(clean, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or (
                node.func.id not in _SAFE_MATH and node.func.id != "print"
            ):
                raise ValueError(f"Disallowed call: {getattr(node.func, 'id', type(node.func).__name__)}")

    printed: list[str] = []
    env = dict(_SAFE_MATH)
    env["print"] = lambda *args: printed.append(" ".join(str(a) for a in args))
    exec(compile(tree, "<pal_math>", "exec"), {"__builtins__": {}}, env)
    if printed:
        return " | ".join(printed)
    vals = {
        k: round(v, 6) if isinstance(v, float) else v
        for k, v in env.items()
        if k not in _SAFE_MATH and k != "print" and isinstance(v, (int, float))
    }
    return json.dumps(vals)
