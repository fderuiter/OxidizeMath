#!/usr/bin/env python3
"""Fail when README-facing prose picks up dash punctuation or stock filler words.

Checks README.md, CONTRIBUTING.md, SECURITY.md, and the generated SVGs in
docs/assets/ for:

* em dashes (U+2014), en dashes (U+2013), and ``&mdash;`` / ``&ndash;``
* `` -- `` used as punctuation in prose (code spans and fences are skipped)
* a short list of filler words that tend to replace a concrete claim
* ``<img>`` tags in README.md without a non-empty ``alt`` attribute

Usage: python3 scripts/readme/check_readme_prose.py [files...]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILES = ["README.md", "CONTRIBUTING.md", "SECURITY.md"]

DASHES = {"—": "em dash", "–": "en dash", "&mdash;": "&mdash;", "&ndash;": "&ndash;"}
BANNED = re.compile(
    r"\b(delve|seamless|seamlessly|elevate|unlock|empower|supercharge|revolutionize|game-changer|"
    r"cutting-edge|robust|comprehensive|streamline|streamlined|foster|holistic|harness|pivotal|"
    r"testament|landscape|realm|embark|effortless|effortlessly|next-generation|blazing-fast)\b",
    re.IGNORECASE,
)
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE = re.compile(r"`[^`]*`")
IMG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
ALT = re.compile(r'\balt="([^"]*)"', re.IGNORECASE)


def prose_lines(text: str) -> list[tuple[int, str]]:
    """Yield (line number, text) for Markdown lines outside code fences, minus inline code."""
    out = []
    in_fence = False
    for num, line in enumerate(text.splitlines(), 1):
        if FENCE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((num, INLINE_CODE.sub("", line)))
    return out


def check_text(name: str, text: str, markdown: bool) -> list[str]:
    """Return problems found in one file."""
    problems = []
    for num, line in enumerate(text.splitlines(), 1):
        problems += [
            f"{name}:{num}: {label}" for mark, label in DASHES.items() if mark in line
        ]
    lines = prose_lines(text) if markdown else list(enumerate(text.splitlines(), 1))
    for num, line in lines:
        problems += [f"{name}:{num}: filler word '{m}'" for m in BANNED.findall(line)]
        if markdown and re.search(r"(^|\s)--(\s|$)", line):
            problems.append(f"{name}:{num}: '--' used as punctuation")
    return problems


def check_alt_text(name: str, text: str) -> list[str]:
    """Every <img> needs descriptive alt text."""
    problems = []
    for tag in IMG.findall(text):
        alt = ALT.search(tag)
        if alt is None or len(alt.group(1).strip()) < 4:
            problems.append(f"{name}: <img> without descriptive alt text: {tag[:80]}")
    return problems


def main(argv: list[str]) -> int:
    files = [ROOT / f for f in (argv or DEFAULT_FILES)]
    if not argv:
        files += sorted((ROOT / "docs" / "assets").glob("*.svg"))
    problems = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        name = str(path.relative_to(ROOT))
        problems += check_text(name, text, markdown=path.suffix == ".md")
        if path.name == "README.md":
            problems += check_alt_text(name, text)
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} prose problem(s) found.")
        return 1
    print(f"Prose check passed for {len(files)} file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
