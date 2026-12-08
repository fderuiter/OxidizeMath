"""Vector SDF and cubic Bezier rasterization for Math Explorer brand icons."""

from __future__ import annotations

import math

from .encode import encode_png_rgba

# Dark .brand-mark palette from math_explorer_gui/index.html:L83-L99
SHELL_BG = (18, 18, 20, 255)        # #121214
BADGE_FILL = (23, 37, 84, 255)      # #172554
BADGE_STROKE = (59, 130, 246, 255)  # #3b82f6
AXES_RGB = (96, 165, 250)           # #60a5fa (stroke-opacity: 0.5)
WAVE_STROKE = (255, 255, 255, 255)  # #ffffff
NODE_FILL = (56, 189, 248, 255)     # #38bdf8
GRID_RGB = (59, 130, 246)           # subtle OG coordinate grid


def clamp01(val: float) -> float:
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def blend_over(
    dst: tuple[int, int, int, int],
    src_rgb: tuple[int, int, int],
    src_alpha: float,
) -> tuple[int, int, int, int]:
    """Porter-Duff source-over compositing in straight RGBA."""
    sa = clamp01(src_alpha)
    if sa <= 0.0:
        return dst
    if sa >= 1.0:
        return (src_rgb[0], src_rgb[1], src_rgb[2], 255)
    da = dst[3] / 255.0
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-9:
        return (0, 0, 0, 0)
    inv = 1.0 - sa
    r = round((src_rgb[0] * sa + dst[0] * da * inv) / out_a)
    g = round((src_rgb[1] * sa + dst[1] * da * inv) / out_a)
    b = round((src_rgb[2] * sa + dst[2] * da * inv) / out_a)
    a = round(out_a * 255.0)
    return (
        max(0, min(255, r)),
        max(0, min(255, g)),
        max(0, min(255, b)),
        max(0, min(255, a)),
    )


def sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        w0 = mt * mt * mt
        w1 = 3.0 * mt * mt * t
        w2 = 3.0 * mt * t * t
        w3 = t * t * t
        pts.append((
            w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
            w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
        ))
    return pts


def build_wave_segments(
    cx: float,
    cy: float,
    scale: float,
    steps_per_curve: int = 48,
) -> list[tuple[float, float, float, float, float, float, float]]:
    """Precompute line segments (ax, ay, dx, dy, len2, x_lo, x_hi) in pixel space.

    Matches <path d="M 14 36 C 20 18, 26 18, 32 32 C 38 46, 44 46, 50 28"/>
    centered around (32, 32) in the 64x64 viewBox.
    """
    def tr(pt: tuple[float, float]) -> tuple[float, float]:
        return (cx + (pt[0] - 32.0) * scale, cy + (pt[1] - 32.0) * scale)

    c1 = sample_cubic_bezier(tr((14.0, 36.0)), tr((20.0, 18.0)), tr((26.0, 18.0)), tr((32.0, 32.0)), steps_per_curve)
    c2 = sample_cubic_bezier(tr((32.0, 32.0)), tr((38.0, 46.0)), tr((44.0, 46.0)), tr((50.0, 28.0)), steps_per_curve)
    pts = c1 + c2[1:]
    segs: list[tuple[float, float, float, float, float, float, float]] = []
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx = bx - ax
        dy = by - ay
        len2 = dx * dx + dy * dy
        segs.append((ax, ay, dx, dy, len2, min(ax, bx), max(ax, bx)))
    return segs


def min_dist_to_wave(
    x: float,
    y: float,
    limit: float,
    segs: list[tuple[float, float, float, float, float, float, float]],
) -> float:
    best_d2 = (limit + 1.0) * (limit + 1.0)
    for ax, ay, dx, dy, len2, x_lo, x_hi in segs:
        if x < x_lo - limit or x > x_hi + limit:
            continue
        wx = x - ax
        wy = y - ay
        if len2 > 1e-12:
            t = max(0.0, min(1.0, (wx * dx + wy * dy) / len2))
            px = wx - t * dx
            py = wy - t * dy
        else:
            px = wx
            py = wy
        d2 = px * px + py * py
        best_d2 = min(best_d2, d2)
    return math.sqrt(best_d2)


def rounded_rect_sdf(
    x: float,
    y: float,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    radius: float,
) -> float:
    qx = abs(x - cx) - (hx - radius)
    qy = abs(y - cy) - (hy - radius)
    out = math.hypot(max(qx, 0.0), max(qy, 0.0))
    inside = min(max(qx, qy), 0.0)
    return out + inside - radius


def render_emblem_overlay(
    buf: bytearray,
    width: int,
    height: int,
    cx: float,
    cy: float,
    emblem_scale: float,
) -> None:
    """Composite .brand-axes, .brand-wave, and .brand-node centered at (cx, cy)."""
    hw_axis = max(1.0 * emblem_scale, 0.65)
    hw_wave = max(2.25 * emblem_scale, 0.85)
    r_node = max(4.0 * emblem_scale, 1.35)

    span = 18.0 * emblem_scale
    ax_x1, ax_x2 = cx - span, cx + span
    ax_y1, ax_y2 = cy - span, cy + span

    segs = build_wave_segments(cx, cy, emblem_scale)
    bound_pad = max(hw_wave, hw_axis, r_node) + 2.0
    x_min = max(0, math.floor(cx - span - bound_pad))
    x_max = min(width, math.ceil(cx + span + bound_pad) + 1)
    y_min = max(0, math.floor(cy - span - bound_pad))
    y_max = min(height, math.ceil(cy + span + bound_pad) + 1)

    wave_y_lo = cy - 11.5 * emblem_scale - hw_wave - 1.5
    wave_y_hi = cy + 11.5 * emblem_scale + hw_wave + 1.5

    for py in range(y_min, y_max):
        y = py + 0.5
        row_off = py * width * 4
        in_wave_y = wave_y_lo <= y <= wave_y_hi
        dy_h = abs(y - cy)
        dy_v = max(ax_y1 - y, 0.0, y - ax_y2)
        for px in range(x_min, x_max):
            x = px + 0.5
            idx = row_off + px * 4
            px_rgba = (buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3])

            if dy_h <= hw_axis + 0.6:
                dx_h = max(ax_x1 - x, 0.0, x - ax_x2)
                d_h = math.hypot(dx_h, dy_h) - hw_axis
                if d_h < 0.5:
                    px_rgba = blend_over(px_rgba, AXES_RGB, 0.5 * (0.5 - d_h))

            dx_v = abs(x - cx)
            if dx_v <= hw_axis + 0.6:
                d_v = math.hypot(dx_v, dy_v) - hw_axis
                if d_v < 0.5:
                    px_rgba = blend_over(px_rgba, AXES_RGB, 0.5 * (0.5 - d_v))

            if in_wave_y:
                d_wave = min_dist_to_wave(x, y, hw_wave + 0.6, segs) - hw_wave
                if d_wave < 0.5:
                    px_rgba = blend_over(px_rgba, WAVE_STROKE[:3], 0.5 - d_wave)

            d_node = math.hypot(x - cx, y - cy) - r_node
            if d_node < 0.5:
                px_rgba = blend_over(px_rgba, NODE_FILL[:3], 0.5 - d_node)

            buf[idx] = px_rgba[0]
            buf[idx + 1] = px_rgba[1]
            buf[idx + 2] = px_rgba[2]
            buf[idx + 3] = px_rgba[3]


def render_standard_icon(size: int) -> bytes:
    """Render transparent-corner .brand-mark icon at size x size."""
    buf = bytearray(size * size * 4)
    scale = size / 64.0
    cx = cy = size * 0.5
    half_box = 28.0 * scale
    radius = 14.0 * scale
    hw_stroke = max(1.5 * scale, 1.05 if size <= 32 else 1.5 * scale)

    for py in range(size):
        y = py + 0.5
        row_off = py * size * 4
        for px in range(size):
            x = px + 0.5
            d_rect = rounded_rect_sdf(x, y, cx, cy, half_box, half_box, radius)
            if d_rect >= hw_stroke + 0.5:
                continue
            px_rgba = (0, 0, 0, 0)
            if d_rect < 0.5:
                px_rgba = blend_over(px_rgba, BADGE_FILL[:3], 0.5 - d_rect)
            d_stroke = abs(d_rect) - hw_stroke
            if d_stroke < 0.5:
                px_rgba = blend_over(px_rgba, BADGE_STROKE[:3], 0.5 - d_stroke)
            idx = row_off + px * 4
            buf[idx] = px_rgba[0]
            buf[idx + 1] = px_rgba[1]
            buf[idx + 2] = px_rgba[2]
            buf[idx + 3] = px_rgba[3]

    render_emblem_overlay(buf, size, size, cx, cy, scale)
    return encode_png_rgba(size, size, bytes(buf))


def render_apple_touch_icon(size: int = 180) -> bytes:
    """Render opaque 180x180 apple-touch-icon with full-bleed #172554 background."""
    buf = bytearray(BADGE_FILL * (size * size))
    cx = cy = size * 0.5
    scale = size / 64.0
    half_box = 26.5 * scale
    radius = 13.0 * scale
    hw_stroke = 1.5 * scale

    for py in range(size):
        y = py + 0.5
        row_off = py * size * 4
        for px in range(size):
            x = px + 0.5
            d_rect = rounded_rect_sdf(x, y, cx, cy, half_box, half_box, radius)
            d_stroke = abs(d_rect) - hw_stroke
            if d_stroke < 0.5:
                idx = row_off + px * 4
                px_rgba = blend_over(BADGE_FILL, BADGE_STROKE[:3], 0.5 - d_stroke)
                buf[idx] = px_rgba[0]
                buf[idx + 1] = px_rgba[1]
                buf[idx + 2] = px_rgba[2]
                buf[idx + 3] = 255

    render_emblem_overlay(buf, size, size, cx, cy, scale * 0.94)
    return encode_png_rgba(size, size, bytes(buf))


def render_maskable_icon(size: int = 512) -> bytes:
    """Render opaque 512x512 maskable icon keeping badge/wave/axes inside inner 80% safe circle."""
    buf = bytearray(BADGE_FILL * (size * size))
    cx = cy = size * 0.5
    emblem_scale = (size / 64.0) * 0.70
    half_box = 28.0 * emblem_scale
    radius = 14.0 * emblem_scale
    hw_stroke = 1.5 * emblem_scale
    bound = math.ceil(half_box + hw_stroke + 2.0)
    lo = max(0, int(cx) - bound)
    hi = min(size, int(cx) + bound + 1)

    for py in range(lo, hi):
        y = py + 0.5
        row_off = py * size * 4
        for px in range(lo, hi):
            x = px + 0.5
            d_rect = rounded_rect_sdf(x, y, cx, cy, half_box, half_box, radius)
            d_stroke = abs(d_rect) - hw_stroke
            if d_stroke < 0.5:
                idx = row_off + px * 4
                px_rgba = blend_over(BADGE_FILL, BADGE_STROKE[:3], 0.5 - d_stroke)
                buf[idx] = px_rgba[0]
                buf[idx + 1] = px_rgba[1]
                buf[idx + 2] = px_rgba[2]
                buf[idx + 3] = 255

    render_emblem_overlay(buf, size, size, cx, cy, emblem_scale)
    return encode_png_rgba(size, size, bytes(buf))


def _render_og_grid(buf: bytearray, width: int, height: int, cx: float, cy: float) -> None:
    grid_step = 90
    grid_pixel = blend_over(SHELL_BG, GRID_RGB, 0.14)
    axis_pixel = blend_over(SHELL_BG, AXES_RGB, 0.24)

    for py in range(height):
        row_off = py * width * 4
        is_mid_h = abs(py - int(cy)) <= 1
        is_grid_h = (py - 45) % grid_step == 0
        if is_mid_h or is_grid_h:
            p = axis_pixel if is_mid_h else grid_pixel
            buf[row_off : row_off + width * 4] = bytes(p) * width

    for px in range(60, width, grid_step):
        is_mid_v = abs(px - int(cx)) <= 1
        p = bytes(axis_pixel if is_mid_v else grid_pixel)
        for py in range(height):
            idx = (py * width + px) * 4
            buf[idx : idx + 4] = p


def render_og_image(width: int = 1200, height: int = 630) -> bytes:
    """Render deterministic 1200x630 Open Graph preview banner (<20 KB PNG)."""
    buf = bytearray(SHELL_BG * (width * height))
    cx = width * 0.5
    cy = height * 0.5
    _render_og_grid(buf, width, height, cx, cy)

    badge_size = 384.0
    scale = badge_size / 64.0
    half_box = 28.0 * scale
    radius = 14.0 * scale
    hw_stroke = 1.5 * scale

    bx_min = max(0, math.floor(cx - half_box - hw_stroke - 2.0))
    bx_max = min(width, math.ceil(cx + half_box + hw_stroke + 2.0) + 1)
    by_min = max(0, math.floor(cy - half_box - hw_stroke - 2.0))
    by_max = min(height, math.ceil(cy + half_box + hw_stroke + 2.0) + 1)

    for py in range(by_min, by_max):
        y = py + 0.5
        row_off = py * width * 4
        for px in range(bx_min, bx_max):
            x = px + 0.5
            d_rect = rounded_rect_sdf(x, y, cx, cy, half_box, half_box, radius)
            if d_rect >= hw_stroke + 0.5:
                continue
            idx = row_off + px * 4
            px_rgba = (buf[idx], buf[idx + 1], buf[idx + 2], 255)
            if d_rect < 0.5:
                px_rgba = blend_over(px_rgba, BADGE_FILL[:3], 0.5 - d_rect)
            d_stroke = abs(d_rect) - hw_stroke
            if d_stroke < 0.5:
                px_rgba = blend_over(px_rgba, BADGE_STROKE[:3], 0.5 - d_stroke)
            buf[idx] = px_rgba[0]
            buf[idx + 1] = px_rgba[1]
            buf[idx + 2] = px_rgba[2]
            buf[idx + 3] = 255

    render_emblem_overlay(buf, width, height, cx, cy, scale)
    return encode_png_rgba(width, height, bytes(buf))
