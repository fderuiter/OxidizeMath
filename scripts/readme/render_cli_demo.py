#!/usr/bin/env python3
"""Run oxidize-cli and render its real output as a theme-aware terminal SVG.

The SVG is written to docs/assets/cli-demo.svg. Nothing in it is typed by
hand: every line after a prompt is captured stdout from the binary.

Usage:
    cargo build -p oxidize-cli --all-features
    python3 scripts/readme/render_cli_demo.py --cli target/debug/oxidize-cli
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

# (arguments, maximum number of output lines to keep)
SESSION = [
    (["list-solvers"], 8),
    (["run", "--solver", "physics_quantum_cg"], 12),
]

LINE_H = 20
CHAR_W = 8.4
PAD = 24
TOP = 52

CSS = (
    f"text{{font-family:{MONO};font-size:14px;white-space:pre}}"
    ".bg{fill:#f6f8fa;stroke:#d0d7de}.bar{fill:#eaeef2}.out{fill:#1f2328}"
    ".prompt{fill:#0550ae}.cmd{fill:#1f2328;font-weight:600}.dim{fill:#57606a}"
    "@media (prefers-color-scheme: dark){.bg{fill:#0d1117;stroke:#30363d}.bar{fill:#161b22}"
    ".out{fill:#e6edf3}.prompt{fill:#79c0ff}.cmd{fill:#e6edf3}.dim{fill:#8b949e}}"
)


def run(cli: Path, args: list[str], keep: int) -> list[str]:
    """Run one CLI invocation and return its first `keep` stdout lines."""
    proc = subprocess.run(
        [str(cli), *args], capture_output=True, text=True, check=True, cwd=ROOT
    )
    lines = [ANSI.sub("", line).rstrip() for line in proc.stdout.splitlines()]
    if len(lines) > keep:
        lines = lines[:keep] + [f"... {len(lines) - keep} more lines"]
    return lines


def build_lines(cli: Path) -> list[tuple[str, str]]:
    """Return (css class, text) rows for the whole session."""
    rows: list[tuple[str, str]] = []
    for args, keep in SESSION:
        rows.append(("cmd", "oxidize-cli " + " ".join(args)))
        rows.extend(
            ("dim" if t.startswith("... ") else "out", t) for t in run(cli, args, keep)
        )
        rows.append(("out", ""))
    return rows[:-1]


def render(rows: list[tuple[str, str]]) -> str:
    """Render terminal rows into an SVG window."""
    width = int(max(len(t) + 2 for _, t in rows) * CHAR_W + 2 * PAD)
    height = TOP + len(rows) * LINE_H + PAD
    body = []
    for i, (cls, text) in enumerate(rows):
        y = TOP + (i + 1) * LINE_H - 4
        if cls == "cmd":
            body.append(
                f'<text x="{PAD}" y="{y}"><tspan class="prompt">$ </tspan>'
                f'<tspan class="cmd">{html.escape(text)}</tspan></text>'
            )
        elif text:
            body.append(
                f'<text class="{cls}" x="{PAD}" y="{y}">{html.escape(text)}</text>'
            )
    dots = "".join(
        f'<circle cx="{PAD + i * 18}" cy="18" r="5.5" fill="{c}"/>'
        for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840"))
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t">'
        '<title id="t">Terminal session: oxidize-cli lists its solvers, then computes a '
        "Clebsch-Gordan coefficient and prints JSON.</title>"
        f"<style>{CSS}</style>"
        f'<rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12"/>'
        f'<path class="bar" d="M1 13A12 12 0 0 1 13 1H{width - 13}A12 12 0 0 1 {width - 1} 13V36H1Z"/>'
        f"{dots}{''.join(body)}</svg>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cli", type=Path, default=ROOT / "target" / "debug" / "oxidize-cli"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs" / "assets" / "cli-demo.svg"
    )
    args = parser.parse_args()
    if not args.cli.is_file():
        print(
            f"{args.cli} not found; run `cargo build -p oxidize-cli --all-features` first"
        )
        return 1
    svg = render(build_lines(args.cli.resolve()))
    args.out.write_text(svg, encoding="utf-8")
    print(f"wrote {args.out.relative_to(ROOT)} ({len(svg.encode())} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
