"""
Automated style, unit, and terminology audit for QIP LaTeX and Response files.
"""

from __future__ import annotations

import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    os.path.join(PROJECT_ROOT, "QIP", "main.tex"),
    os.path.join(PROJECT_ROOT, "QIP", "main_standard.tex"),
]

AI_WORDS = [
    "delve", "underscore", "showcase", "leverage", "seamless", "paramount",
    "meticulous", "groundbreaking", "interplay", "tapestry", "pivotal",
    "holistic", "testament", "harness", "foster", "realm", "embark", "beacon",
    "remarkable", "dominates", "dominate",
]

PATCH_PHRASES = [
    "this time", "now performs well", "as requested", "we fixed", "placeholder",
    "exp b", "exp c", "exp d", "theories a", "continuation check",
    "upper-boundary verification", "revalidated", "rather than claiming",
    "systematic plateau escape", "conditional local curvature alignment",
    "unconditional guarantee", "for three reasons", "sampled iterative gradient",
]


def audit_file(path: str) -> list[str]:
    if not os.path.exists(path):
        return [f"[MISSING] {path}"]
    issues = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    in_math = False
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if line.startswith("%"):
            continue
        if "\\begin{table" in line or "\\begin{tabular" in line:
            in_table = True
        if "\\end{table" in line or "\\end{tabular" in line:
            in_table = False
        if "\\begin{equation" in line or "\\begin{align" in line or line.startswith("\\["):
            in_math = True
        if "\\end{equation" in line or "\\end{align" in line or line.startswith("\\]"):
            in_math = False

        low = line.lower()
        for w in AI_WORDS:
            if re.search(rf"\b{re.escape(w)}\w*\b", low):
                issues.append(f"{os.path.basename(path)}:{lineno} [AI_WORD '{w}'] {line[:100]}")
        for p in PATCH_PHRASES:
            if p in low:
                # ignore if explicitly quoting reviewer phrasing inside response doc quotation
                if not (os.path.basename(path).startswith(("RESPONSE", "response")) and line.startswith(">")):
                    issues.append(f"{os.path.basename(path)}:{lineno} [META_PHRASE '{p}'] {line[:100]}")

        # Check Ha on TFIM/XXZ lines (outside lines that explicitly report molecular LiH/H4 values or unit policy)
        if ("tfim" in low or "xxz" in low) and not ("lih" in low or "h_4" in low or "h4" in low):
            if re.search(r"(?:\\text\{\s*m?ha\}|\bm?ha\b)", low):
                if "hartree" not in low and "exclusively for molecular" not in low:
                    issues.append(f"{os.path.basename(path)}:{lineno} [SPIN_HA_UNIT] {line[:110]}")

        # Check prose multiplier expressions like 21.5x or 200\times (ignoring scientific notation X \times 10^Y & tables)
        if not in_table and not in_math:
            cleaned = re.sub(r"\\times\s*10\^\{?-?\d+\}?", "", line)
            cleaned = re.sub(r"\d+\s*(?:\\times|x)\s*\d+", "", cleaned)
            if re.search(r"\d(?:\.\d+)?\s*(?:\\times|×)", cleaned):
                issues.append(f"{os.path.basename(path)}:{lineno} [PROSE_MULTIPLIER] {line[:110]}")
            if re.search(r"\d+(?:\.\d+)?\\?%(?:--|-|–)\d+(?:\.\d+)?\\?%", cleaned):
                issues.append(f"{os.path.basename(path)}:{lineno} [PROSE_PCT_RANGE] {line[:110]}")

    return issues


def main():
    total = 0
    for path in FILES:
        iss = audit_file(path)
        for msg in iss:
            print(msg)
        total += len(iss)
    print(f"Total issues flagged: {total}")
    return 1 if total > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
