#!/usr/bin/env python3
"""Humanization, punctuation, and Markdown anchor verifier for root docs and SVGs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOC_FILES = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "CONTRIBUTING.md",
    REPO_ROOT / "SECURITY.md",
)
DEFAULT_SVG_DIR = REPO_ROOT / "docs" / "assets"

BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("em dash (U+2014)", re.compile(r"\u2014")),
    ("HTML em dash (&mdash;)", re.compile(r"&mdash;|&#8212;|&#x2014;", re.IGNORECASE)),
    ("en dash (U+2013)", re.compile(r"\u2013")),
    ("HTML en dash (&ndash;)", re.compile(r"&ndash;|&#8211;|&#x2013;", re.IGNORECASE)),
    (
        "banned AI vocabulary",
        re.compile(
            r"\b(?:"
            r"delve|delves|delving|seamlessly|seamless|elevate|elevates|elevating|"
            r"unlock|unlocks|unlocking|empower|empowers|empowering|"
            r"supercharge|supercharges|revolutionize|revolutionizes|"
            r"game-changer|cutting-edge|robust|comprehensive|streamlined|streamline|"
            r"leverage|leverages|leveraging|foster|fosters|holistic|"
            r"harness|harnesses|pivotal|testament|landscape|realm|embark|"
            r"effortless|effortlessly|next-generation|blazing-fast|battle-tested|"
            r"orchestrate|orchestrates|orchestrating"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "banned marketing phrase",
        re.compile(
            r"(?:"
            r"in today's fast-paced world|say goodbye to|look no further|"
            r"designed with .{1,40} in mind|bridging the gap between|bridges the gap between|"
            r"we're excited to|we're thrilled to|not just .{1,60}, it's|"
            r"whether you're .{1,60} or"
            r")",
            re.IGNORECASE,
        ),
    ),
)

PROSE_DOUBLE_HYPHEN_RE = re.compile(r"(?:^|\s)--(?:\s|$)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MD_ANCHOR_LINK_RE = re.compile(r"\]\(#([a-z0-9][a-z0-9_-]*)\)")
HTML_ANCHOR_LINK_RE = re.compile(r'href="#([a-z0-9][a-z0-9_-]*)"')


def _strip_inline_code_and_comments(line: str) -> str:
    cleaned = HTML_COMMENT_RE.sub("", line)
    return INLINE_CODE_RE.sub("", cleaned)


def _is_table_divider(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and set(stripped) <= set("|-: ")


def _scan_line(path: Path, lineno: int, line: str, in_code_fence: bool) -> list[str]:
    issues: list[str] = []
    for label, pattern in BANNED_PATTERNS:
        match = pattern.search(line)
        if match:
            issues.append(f"{path}:{lineno}: found {label}: {match.group(0)!r}")
    if not in_code_fence and not _is_table_divider(line):
        prose = _strip_inline_code_and_comments(line)
        if PROSE_DOUBLE_HYPHEN_RE.search(prose):
            issues.append(f"{path}:{lineno}: found prose double hyphen '--'")
    return issues


def scan_file(path: Path) -> list[str]:
    """Scan a single Markdown or SVG file for banned punctuation and vocabulary."""
    issues: list[str] = []
    in_fence = False
    is_svg = path.suffix.lower() == ".svg"
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not is_svg and stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        issues.extend(_scan_line(path, lineno, raw_line, in_fence))
    return issues


def _github_slug(heading: str) -> str:
    text = re.sub(r"<[^>]+>", "", heading).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", "-", text)


def verify_readme_anchors(readme_path: Path) -> list[str]:
    """Ensure every internal #anchor link in README.md resolves to a heading."""
    content = readme_path.read_text(encoding="utf-8")
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in content.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = MD_HEADING_RE.match(line)
        if match:
            base = _github_slug(match.group(2))
            seen = counts.get(base, 0)
            slug = base if seen == 0 else f"{base}-{seen}"
            counts[base] = seen + 1
            anchors.add(slug)
        for html_id in re.findall(r'id="([^"]+)"', line):
            anchors.add(html_id)

    issues: list[str] = []
    for target in MD_ANCHOR_LINK_RE.findall(content) + HTML_ANCHOR_LINK_RE.findall(content):
        if target not in anchors:
            issues.append(f"{readme_path}: broken internal anchor '#{target}'")
    return issues


def collect_targets(root: Path) -> list[Path]:
    targets = [root / "README.md", root / "CONTRIBUTING.md", root / "SECURITY.md"]
    svg_dir = root / "docs" / "assets"
    if svg_dir.is_dir():
        targets.extend(sorted(svg_dir.glob("*.svg")))
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify README/governance humanization and anchors.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    all_issues: list[str] = []
    for target in collect_targets(args.root):
        if not target.is_file():
            all_issues.append(f"{target}: required file is missing")
            continue
        all_issues.extend(scan_file(target))

    readme = args.root / "README.md"
    if readme.is_file():
        all_issues.extend(verify_readme_anchors(readme))

    if all_issues:
        for issue in all_issues:
            print(f"[FAIL] {issue}", file=sys.stderr)
        return 1

    print("[PASS] Humanization, punctuation, and README anchor checks passed with zero hits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
