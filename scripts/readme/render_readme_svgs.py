#!/usr/bin/env python3
"""Render the theme-aware README graphics in docs/assets/ from code.

Every asset is generated deterministically so a regenerated file only changes
when this script changes. Each graphic is written three ways:

* ``<name>.svg``: one file that follows ``prefers-color-scheme`` on its own.
* ``<name>-light.svg`` / ``<name>-dark.svg``: fixed variants for the
  ``<picture>`` sources in README.md, which GitHub matches against the
  viewer's GitHub theme rather than the OS theme.

The palette mirrors the web shell tokens in apps/math_explorer_gui/shell_themes.css
and the brand mark in apps/math_explorer_gui/icons/favicon.svg.

Usage: python3 scripts/readme/render_readme_svgs.py [--out docs/assets] [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

LIGHT = {
    "fg": "#0f172a",
    "muted": "#475569",
    "card": "#f8fafc",
    "border": "#cbd5e1",
    "grid": "#e2e8f0",
    "accent": "#2563eb",
    "accent-soft": "#dbeafe",
    "trace": "#2563eb",
    "trace-2": "#0e7490",
    "badge": "#eff6ff",
    "badge-stroke": "#2563eb",
    "axes": "#60a5fa",
    "wave": "#1d4ed8",
    "node": "#2563eb",
}
DARK = {
    "fg": "#e2e8f0",
    "muted": "#94a3b8",
    "card": "#161b22",
    "border": "#30363d",
    "grid": "#21262d",
    "accent": "#60a5fa",
    "accent-soft": "#172554",
    "trace": "#60a5fa",
    "trace-2": "#38bdf8",
    "badge": "#172554",
    "badge-stroke": "#3b82f6",
    "axes": "#60a5fa",
    "wave": "#ffffff",
    "node": "#38bdf8",
}

RULES = {
    "fg": "fill:{fg}",
    "muted": "fill:{muted}",
    "accent-text": "fill:{accent}",
    "card": "fill:{card};stroke:{border}",
    "grid": "stroke:{grid}",
    "tier": "fill:{accent-soft};stroke:{accent}",
    "trace": "stroke:{trace}",
    "trace-2": "stroke:{trace-2}",
    "arrow": "stroke:{muted};fill:none",
    "badge": "fill:{badge};stroke:{badge-stroke}",
    "axes": "stroke:{axes}",
    "wave": "stroke:{wave}",
    "node": "fill:{node}",
}


def css_block(palette: dict[str, str]) -> str:
    """Return one CSS rule per class for the given palette."""
    return "".join(f".{cls}{{{rule.format(**palette)}}}" for cls, rule in RULES.items())


def style(mode: str) -> str:
    """Build the <style> element for a light, dark, or adaptive asset."""
    if mode == "light":
        body = css_block(LIGHT)
    elif mode == "dark":
        body = css_block(DARK)
    else:
        body = (
            css_block(LIGHT)
            + "@media (prefers-color-scheme: dark){"
            + css_block(DARK)
            + "}"
        )
    return f"<style>text{{font-family:{SANS}}}.mono{{font-family:{MONO}}}{body}</style>"


def svg_open(width: int, height: int, title: str, desc: str) -> str:
    """Open an accessible SVG document with a title and description."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">'
        f'<title id="t">{title}</title><desc id="d">{desc}</desc>'
    )


def lorenz_points(steps: int = 9000, dt: float = 0.005) -> list[tuple[float, float]]:
    """Integrate the classic Lorenz system with RK4 and return (x, z) pairs."""
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def deriv(s: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = s
        return (sigma * (y - x), x * (rho - z) - y, x * y - beta * z)

    state = (1.0, 1.0, 1.0)
    out: list[tuple[float, float]] = []
    for i in range(steps):
        k1 = deriv(state)
        k2 = deriv(tuple(s + 0.5 * dt * k for s, k in zip(state, k1, strict=True)))
        k3 = deriv(tuple(s + 0.5 * dt * k for s, k in zip(state, k2, strict=True)))
        k4 = deriv(tuple(s + dt * k for s, k in zip(state, k3, strict=True)))
        state = tuple(
            s + dt / 6.0 * (a + 2 * b + 2 * c + d)
            for s, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True)
        )
        if i > 400 and i % 4 == 0:
            out.append((state[0], state[2]))
    return out


def polyline(points: list[tuple[float, float]]) -> str:
    """Encode points as a compact SVG path."""
    head, *rest = points
    return f"M{head[0]:.1f} {head[1]:.1f}" + "".join(
        f"L{x:.1f} {y:.1f}" for x, y in rest
    )


def brand_mark(x: float, y: float, size: float) -> str:
    """Place the favicon brand mark (64-unit grid) at (x, y) scaled to size."""
    s = size / 64.0
    return (
        f'<g transform="translate({x} {y}) scale({s:.4f})">'
        '<rect class="badge" x="4" y="4" width="56" height="56" rx="14" stroke-width="3"/>'
        '<line class="axes" x1="14" y1="32" x2="50" y2="32" stroke-width="2" stroke-linecap="round" stroke-opacity="0.6"/>'
        '<line class="axes" x1="32" y1="14" x2="32" y2="50" stroke-width="2" stroke-linecap="round" stroke-opacity="0.6"/>'
        '<path class="wave" d="M14 36C20 18 26 18 32 32C38 46 44 46 50 28" fill="none" stroke-width="4.5" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle class="node" cx="32" cy="32" r="4"/></g>'
    )


def grid(x0: int, y0: int, x1: int, y1: int, step: int) -> str:
    """Draw a faint plotting grid inside a rectangle."""
    lines = [f"M{x} {y0}V{y1}" for x in range(x0 + step, x1, step)]
    lines += [f"M{x0} {y}H{x1}" for y in range(y0 + step, y1, step)]
    return f'<path class="grid" d="{"".join(lines)}" stroke-width="1" fill="none"/>'


def lorenz_path(box: tuple[float, float, float, float]) -> str:
    """Fit the Lorenz (x, z) projection into box = (x, y, w, h)."""
    bx, by, bw, bh = box
    pts = lorenz_points()
    xs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    sx = bw / (max(xs) - min(xs))
    sz = bh / (max(zs) - min(zs))
    scaled = [(bx + (x - min(xs)) * sx, by + bh - (z - min(zs)) * sz) for x, z in pts]
    return (
        f'<path class="trace" d="{polyline(scaled)}" fill="none" stroke-width="1.1" '
        'stroke-opacity="0.85" stroke-linejoin="round"/>'
    )


def damped_wave(x0: float, x1: float, mid: float, amp: float) -> str:
    """Draw an underdamped oscillator response between x0 and x1."""
    import math

    pts = []
    n = 220
    for i in range(n + 1):
        t = i / n
        y = mid - amp * math.exp(-3.2 * t) * math.cos(2 * math.pi * 5.5 * t)
        pts.append((x0 + (x1 - x0) * t, y))
    return f'<path class="trace-2" d="{polyline(pts)}" fill="none" stroke-width="2.5" stroke-linecap="round"/>'


def banner(mode: str) -> str:
    """Hero banner: brand mark, Lorenz projection, and a damped oscillator trace."""
    w, h = 1280, 320
    parts = [
        svg_open(
            w,
            h,
            "OxidizeMath",
            "The OxidizeMath mark beside a Lorenz attractor and a damped oscillator trace.",
        ),
        style(mode),
        f'<rect class="card" x="1" y="1" width="{w - 2}" height="{h - 2}" rx="16" stroke-width="1.5"/>',
        grid(1, 1, w - 1, h - 1, 40),
        damped_wave(300, 760, 160, 96),
        lorenz_path((800, 36, 420, 248)),
        brand_mark(72, 64, 192),
        "</svg>",
    ]
    return "".join(parts)


def social_preview(mode: str) -> str:
    """1280x640 repository social preview card."""
    w, h = 1280, 640
    parts = [
        svg_open(
            w,
            h,
            "OxidizeMath social preview",
            "OxidizeMath: verified scientific computing in Rust.",
        ),
        style(mode),
        f'<rect class="card" x="0" y="0" width="{w}" height="{h}" stroke-width="0"/>',
        grid(0, 0, w, h, 40),
        lorenz_path((760, 120, 440, 400)),
        brand_mark(96, 120, 160),
        '<text class="fg" x="96" y="380" font-size="76" font-weight="700">OxidizeMath</text>',
        '<text class="muted" x="98" y="440" font-size="32">Verified scientific computing in Rust.</text>',
        '<text class="muted" x="98" y="488" font-size="32">Library, CLI, desktop app, and browser app.</text>',
        '<text class="accent-text mono" x="98" y="560" font-size="24">github.com/fderuiter/OxidizeMath</text>',
        "</svg>",
    ]
    return "".join(parts)


TIERS = [
    (
        "apps",
        "Applications",
        "math_explorer_gui, gui_workbench_*, oxidize-cli, benchmarks, xtask",
    ),
    (
        "04_bindings",
        "Bindings",
        "oxidizemath facade, oxidize_wasm, oxidize_py, oxidize_ffi",
    ),
    (
        "03_domains",
        "Domains",
        "domain_physics, domain_biology, domain_finance, domain_ai, and 9 more",
    ),
    (
        "02_engines",
        "Engines",
        "engine_linalg, engine_diffeq, engine_pde, engine_prob, engine_opt",
    ),
    ("01_pure", "Pure math", "math_commons, pure_math, oxidize_core, diagnostics"),
    (
        "00_foundation",
        "Foundation",
        "math_scalars, math_memory, math_rng, verified_engine",
    ),
]


def tier_row(index: int, tier: tuple[str, str, str]) -> str:
    """Draw one tier band with its directory, label, and example crates."""
    y = 64 + index * 84
    folder, label, crates = tier
    return (
        f'<rect class="tier" x="40" y="{y}" width="760" height="64" rx="12" stroke-width="1.5"/>'
        f'<text class="accent-text mono" x="64" y="{y + 27}" font-size="15">{folder}/</text>'
        f'<text class="fg" x="64" y="{y + 50}" font-size="19" font-weight="600">{label}</text>'
        f'<text class="muted" x="250" y="{y + 39}" font-size="15">{crates}</text>'
    )


def architecture(mode: str) -> str:
    """Tier stack diagram with the verification gate running beside it."""
    w, h = 1040, 580
    rows = "".join(tier_row(i, t) for i, t in enumerate(TIERS))
    arrows = "".join(
        f'<path class="arrow" d="M420 {129 + i * 84}V{145 + i * 84}M414 {139 + i * 84}L420 {146 + i * 84}'
        f'L426 {139 + i * 84}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        for i in range(len(TIERS) - 1)
    )
    gate = (
        '<rect class="card" x="840" y="64" width="160" height="484" rx="12" stroke-width="1.5"/>'
        '<text class="fg" x="920" y="100" font-size="17" font-weight="600" text-anchor="middle">Gates</text>'
        + "".join(
            f'<text class="muted" x="920" y="{150 + i * 42}" font-size="14" text-anchor="middle">{t}</text>'
            for i, t in enumerate(
                [
                    "tier DAG",
                    "rustfmt + clippy",
                    "500-line files",
                    "60-line functions",
                    "API baseline",
                    "traceability",
                    "Lean 4 proofs",
                    "WASM budget",
                    "doctests",
                ]
            )
        )
    )
    parts = [
        svg_open(
            w,
            h,
            "OxidizeMath crate tiers",
            "Five crate tiers plus apps, from applications down to foundation. Dependencies only point downward. "
            "A verification column lists the CI gates applied to every tier.",
        ),
        style(mode),
        '<text class="fg" x="40" y="40" font-size="20" font-weight="600">Crate tiers (dependencies point down)</text>',
        rows,
        arrows,
        gate,
        "</svg>",
    ]
    return "".join(parts)


ASSETS = {
    "banner": banner,
    "social-preview": social_preview,
    "architecture": architecture,
}


def render_all() -> dict[str, str]:
    """Render every asset in adaptive, light, and dark form."""
    out: dict[str, str] = {}
    for name, fn in ASSETS.items():
        out[f"{name}.svg"] = fn("auto") + "\n"
        if name != "social-preview":
            out[f"{name}-light.svg"] = fn("light") + "\n"
            out[f"{name}-dark.svg"] = fn("dark") + "\n"
    out["social-preview-dark.svg"] = social_preview("dark") + "\n"
    return out


def write_social_png(out: Path) -> None:
    """Rasterize the dark social preview to the 1280x640 PNG GitHub expects (needs Playwright)."""
    import os

    from playwright.sync_api import sync_playwright

    svg = (out / "social-preview-dark.svg").resolve()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE") or None
        )
        page = browser.new_page(
            viewport={"width": 1280, "height": 640}, device_scale_factor=1
        )
        page.goto(svg.as_uri())
        png = page.screenshot()
        browser.close()
    import io

    from PIL import Image

    with Image.open(io.BytesIO(png)) as img:
        img.convert("RGB").quantize(colors=128).save(
            out / "social-preview.png", optimize=True
        )
    print(f"wrote {(out / 'social-preview.png').relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "assets")
    parser.add_argument(
        "--check", action="store_true", help="fail if committed files are stale"
    )
    parser.add_argument(
        "--social-png", action="store_true", help="also rasterize social-preview.png"
    )
    args = parser.parse_args()
    stale = []
    for name, body in render_all().items():
        path = args.out / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != body:
                stale.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(body.encode())} bytes)")
    if args.social_png and not args.check:
        write_social_png(args.out)
    if stale:
        print(
            "stale README assets, rerun scripts/readme/render_readme_svgs.py: "
            + ", ".join(stale)
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
