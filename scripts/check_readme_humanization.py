#!/usr/bin/env python3
"""Humanization, punctuation, and Markdown anchor verifier for root docs and SVGs."""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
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
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
MD_ANCHOR_LINK_RE = re.compile(r"\]\(#([a-z0-9][a-z0-9_-]*)\)")
HTML_ANCHOR_LINK_RE = re.compile(r'href="#([a-z0-9][a-z0-9_-]*)"')
DOMAIN_HEADING_RE = re.compile(r"<h3>(\d+)\s+Feature-Gated Domains</h3>\s*<p>(.*?)</p>", re.DOTALL)
HTML_CODE_RE = re.compile(r"<code>([^<]+)</code>")
MD_CODE_RE = re.compile(r"`([^`]+)`")


def _strip_html_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """Strip HTML comment spans from a line while tracking multi-line state."""
    parts: list[str] = []
    pos = 0
    length = len(line)
    while pos < length:
        if in_comment:
            end = line.find("-->", pos)
            if end == -1:
                return "".join(parts), True
            pos = end + 3
            in_comment = False
        else:
            start = line.find("<!--", pos)
            if start == -1:
                parts.append(line[pos:])
                break
            parts.append(line[pos:start])
            pos = start + 4
            in_comment = True
    return "".join(parts), in_comment


def _is_table_divider(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and set(stripped) <= set("|-: ")


def _scan_line(
    path: Path,
    lineno: int,
    line: str,
    uncommented_line: str,
    in_code_fence: bool,
) -> list[str]:
    issues: list[str] = []
    for label, pattern in BANNED_PATTERNS:
        match = pattern.search(line)
        if match:
            issues.append(f"{path}:{lineno}: found {label}: {match.group(0)!r}")
    if not in_code_fence and not _is_table_divider(line):
        prose = INLINE_CODE_RE.sub("", uncommented_line)
        if PROSE_DOUBLE_HYPHEN_RE.search(prose):
            issues.append(f"{path}:{lineno}: found prose double hyphen '--'")
    return issues


def scan_file(path: Path) -> list[str]:
    """Scan a single Markdown or SVG file for banned punctuation and vocabulary."""
    issues: list[str] = []
    in_fence = False
    in_html_comment = False
    is_svg = path.suffix.lower() == ".svg"
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not is_svg and not in_html_comment and stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        uncommented, in_html_comment = _strip_html_comments(raw_line, in_html_comment)
        issues.extend(_scan_line(path, lineno, raw_line, uncommented, in_fence))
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


def _discover_domain_features(domains_dir: Path) -> list[str]:
    return sorted(
        entry.name.removeprefix("domain_")
        for entry in domains_dir.iterdir()
        if entry.is_dir() and entry.name.startswith("domain_") and (entry / "Cargo.toml").is_file()
    )


def _check_domain_card(
    readme_path: Path, content: str, domain_features: list[str]
) -> list[str]:
    heading_match = DOMAIN_HEADING_RE.search(content)
    if not heading_match:
        return [f"{readme_path}: missing '<h3>N Feature-Gated Domains</h3>' section"]
    issues: list[str] = []
    advertised = int(heading_match.group(1))
    expected_count = len(domain_features)
    if advertised != expected_count:
        issues.append(
            f"{readme_path}: advertises {advertised} Feature-Gated Domains, "
            f"expected {expected_count} from crates/03_domains/"
        )
    card_tokens = set(HTML_CODE_RE.findall(heading_match.group(2)))
    for feat in domain_features:
        if feat not in card_tokens:
            issues.append(f"{readme_path}: Features domain card missing domain feature '{feat}'")
    return issues


def verify_readme_domain_parity(root: Path, readme_path: Path) -> list[str]:
    """Verify README.md domain count and feature names match crates/03_domains/ and oxidizemath/Cargo.toml."""
    domains_dir = root / "crates" / "03_domains"
    facade_toml = root / "crates" / "04_bindings" / "oxidizemath" / "Cargo.toml"
    if not domains_dir.is_dir():
        return [f"{domains_dir}: missing domains directory"]
    if not facade_toml.is_file():
        return [f"{facade_toml}: missing oxidizemath facade manifest"]

    domain_features = _discover_domain_features(domains_dir)
    manifest = tomllib.loads(facade_toml.read_text(encoding="utf-8"))
    features_table = manifest.get("features", {})
    if not isinstance(features_table, dict):
        return [f"{facade_toml}: missing [features] table"]

    issues = [
        f"{facade_toml}: feature '{feat}' missing expected 'dep:domain_{feat}' entry"
        for feat in domain_features
        if not isinstance(features_table.get(feat), list)
        or f"dep:domain_{feat}" not in features_table[feat]
    ]
    content = readme_path.read_text(encoding="utf-8")
    issues.extend(_check_domain_card(readme_path, content, domain_features))

    prose_only = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
    all_code_tokens = set(HTML_CODE_RE.findall(prose_only)) | set(MD_CODE_RE.findall(prose_only))
    for feat in sorted(k for k in features_table if k != "default"):
        if feat not in all_code_tokens:
            issues.append(
                f"{readme_path}: missing oxidizemath Cargo feature '{feat}' from {facade_toml}"
            )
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
        all_issues.extend(verify_readme_domain_parity(args.root, readme))

    if all_issues:
        for issue in all_issues:
            print(f"[FAIL] {issue}", file=sys.stderr)
        return 1

    print("[PASS] Humanization, punctuation, anchor, and domain parity checks passed with zero hits.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
