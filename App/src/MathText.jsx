import { Fragment, useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

const MATH_TOKEN_RE = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$(?!\s)(?:\\\$|[^$\n])+?(?<!\s)\$)/g;
const MATH_SIGNAL_RE = /[\\^_=+\-*/<>{}()[\]|]/;
const PROSE_TOKEN_RE = /(\*\*[^*\n]+?\*\*|`[^`\n]+?`|\[\d{1,2}\])/g;

function looksLikeCurrencySpan(inner) {
  const s = inner.trim();
  if (!s) return true;
  // Pure number or price like "$100" or "$19.99"
  if (/^\d[\d,.\s]*$/.test(s)) return true;
  // Starts with digits and a space (e.g. "$50 and $100") with no math symbols
  if (/^\d[\d,.]*\s+/.test(s) && !MATH_SIGNAL_RE.test(s)) return true;
  return false;
}

function renderKatex(tex, displayMode) {
  try {
    return katex.renderToString(tex.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
      trust: false,
    });
  } catch {
    return null;
  }
}

function renderProseSegment(text, keyPrefix) {
  if (!text) return null;
  const parts = text.split(PROSE_TOKEN_RE);
  return parts.map((part, idx) => {
    if (!part) return null;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={`${keyPrefix}-b-${idx}`}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={`${keyPrefix}-c-${idx}`} className="inline-code">{part.slice(1, -1)}</code>;
    }
    if (/^\[\d{1,2}\]$/.test(part)) {
      return <span key={`${keyPrefix}-r-${idx}`} className="cite-pill" dir="ltr">{part}</span>;
    }
    return <Fragment key={`${keyPrefix}-t-${idx}`}>{part}</Fragment>;
  });
}

function tokenizeMath(input) {
  const str = String(input ?? "");
  const out = [];
  let lastIdx = 0;
  MATH_TOKEN_RE.lastIndex = 0;
  let m;

  while ((m = MATH_TOKEN_RE.exec(str)) !== null) {
    const raw = m[0];
    const start = m.index;
    // Skip escaped \$
    if (raw.startsWith("$") && start > 0 && str[start - 1] === "\\") {
      continue;
    }
    let displayMode = false;
    let expr = "";
    if (raw.startsWith("$$") && raw.endsWith("$$")) {
      displayMode = true;
      expr = raw.slice(2, -2);
    } else if (raw.startsWith("\\[") && raw.endsWith("\\]")) {
      displayMode = true;
      expr = raw.slice(2, -2);
    } else if (raw.startsWith("\\(") && raw.endsWith("\\)")) {
      displayMode = false;
      expr = raw.slice(2, -2);
    } else if (raw.startsWith("$") && raw.endsWith("$")) {
      displayMode = false;
      expr = raw.slice(1, -1);
      if (looksLikeCurrencySpan(expr)) {
        // Rewind to just after opening '$' so a real later '$...$' is still matched
        MATH_TOKEN_RE.lastIndex = start + 1;
        continue;
      }
    }

    if (start > lastIdx) {
      out.push({ type: "text", value: str.slice(lastIdx, start) });
    }
    out.push({ type: "math", displayMode, value: expr, raw });
    lastIdx = start + raw.length;
  }

  if (lastIdx < str.length) {
    out.push({ type: "text", value: str.slice(lastIdx) });
  }
  return out;
}

export default function MathText({ text, inline = false, className = "", dir }) {
  const tokens = useMemo(() => tokenizeMath(text), [text]);
  const Wrapper = inline ? "span" : "div";

  return (
    <Wrapper
      dir={dir}
      className={`math-text ${inline ? "math-text-inline" : ""} ${className}`.trim()}
    >
      {tokens.map((tok, i) => {
        if (tok.type === "text") {
          return <Fragment key={i}>{renderProseSegment(tok.value, `p-${i}`)}</Fragment>;
        }
        const html = renderKatex(tok.value, tok.displayMode && !inline);
        if (!html) {
          return <Fragment key={i}>{tok.raw}</Fragment>;
        }
        if (tok.displayMode && !inline) {
          return (
            <div
              key={i}
              dir="ltr"
              className="math-block"
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        }
        return (
          <span
            key={i}
            dir="ltr"
            className="math-inline"
            dangerouslySetInnerHTML={{ __html: html }}
          />
        );
      })}
    </Wrapper>
  );
}
