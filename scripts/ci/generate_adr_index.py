#!/usr/bin/env python3
"""Generate the deploy-time Architectural Decision Records HTML index."""

from __future__ import annotations

import html
import pathlib
import urllib.parse

ADR_DIR = pathlib.Path("docs/adr")
OUTPUT_PATH = pathlib.Path("pages_dist/adr/index.html")
GITHUB_ADR_BASE = "https://github.com/fderuiter/OxidizeMath/blob/main/docs/adr/"


def strip_frontmatter(text: str) -> str:
    """Remove leading YAML frontmatter block if present."""
    cleaned = text.lstrip("\ufeff")
    if not (cleaned.startswith("---\n") or cleaned.startswith("---\r\n")):
        return cleaned
    end_fm = cleaned.find("\n---", 3)
    if end_fm == -1:
        return cleaned
    nl = cleaned.find("\n", end_fm + 4)
    return cleaned[nl + 1 :] if nl != -1 else ""


def parse_adr_file(md_path: pathlib.Path) -> tuple[str, str, str]:
    """Extract (filename, title, status) from a single ADR markdown file."""
    text = strip_frontmatter(md_path.read_text(encoding="utf-8"))
    in_fence = False
    title = md_path.stem
    status = "Accepted"
    in_status = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("# ") and title == md_path.stem:
            title = stripped[2:].strip()
        elif stripped == "## Status" or stripped.startswith("## Status "):
            in_status = True
        elif in_status:
            if stripped.startswith("#"):
                in_status = False
            elif stripped:
                status = stripped
                in_status = False

    return (md_path.name, title, status)


def render_adr_html(records: list[tuple[str, str, str]]) -> str:
    """Render the ADR table HTML document."""
    rows = []
    for name, title, status in records:
        href = GITHUB_ADR_BASE + urllib.parse.quote(name, safe="-._~")
        rows.append(
            f"<tr><td><code>{html.escape(name)}</code></td>"
            f'<td><a href="{href}">{html.escape(title)}</a></td>'
            f"<td>{html.escape(status)}</td></tr>"
        )

    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">\n'
        "<title>OxidizeMath Architectural Decision Records</title>\n"
        "<style>body{font-family:system-ui,sans-serif;max-width:1040px;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1f2328}"
        "table{width:100%;border-collapse:collapse;margin-top:1rem}th,td{border:1px solid #d0d7de;padding:0.5rem 0.75rem;text-align:left}"
        "th{background:#f6f8fa}code{font-size:0.9em}</style>\n"
        "</head>\n<body>\n"
        "<h1>OxidizeMath Architectural Decision Records</h1>\n"
        '<p><a href="../">Math Explorer Web App</a> | <a href="../papers/index.html">Academic Papers Catalog</a></p>\n'
        f"<p>Generated at deploy time from <code>docs/adr/</code> ({len(records)} records).</p>\n"
        "<table><thead><tr><th>Record</th><th>Title</th><th>Status</th></tr></thead><tbody>\n"
        + "\n".join(rows)
        + "\n</tbody></table>\n</body>\n</html>\n"
    )


def main() -> None:
    """Discover ADRs in docs/adr/ and write pages_dist/adr/index.html."""
    records = [
        parse_adr_file(md_path)
        for md_path in sorted(ADR_DIR.glob("*.md"), reverse=True)
        if md_path.name != "README.md"
    ]
    if not records:
        raise SystemExit("No ADR files discovered in docs/adr/")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(render_adr_html(records), encoding="utf-8")


if __name__ == "__main__":
    main()
