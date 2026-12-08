"""Deterministic PNG, ICO, and ICNS encoding and asset generation."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _filter_sub_row(row: bytes, bpp: int = 4) -> bytes:
    out = bytearray(len(row) + 1)
    out[0] = 1  # Sub filter
    out[1 : 1 + bpp] = row[:bpp]
    for i in range(bpp, len(row)):
        out[1 + i] = (row[i] - row[i - bpp]) & 0xFF
    return bytes(out)


def _filter_up_row(row: bytes, prev: bytes) -> bytes:
    out = bytearray(len(row) + 1)
    out[0] = 2  # Up filter
    for i in range(len(row)):
        out[1 + i] = (row[i] - prev[i]) & 0xFF
    return bytes(out)


def _filter_paeth_row(row: bytes, prev: bytes, bpp: int = 4) -> bytes:
    out = bytearray(len(row) + 1)
    out[0] = 4  # Paeth filter
    for i in range(bpp):
        out[1 + i] = (row[i] - prev[i]) & 0xFF
    for i in range(bpp, len(row)):
        a = row[i - bpp]
        b = prev[i]
        c = prev[i - bpp]
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
        out[1 + i] = (row[i] - pr) & 0xFF
    return bytes(out)


def encode_png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    """Deterministically encode RGBA8888 pixels to PNG without timestamp chunks."""
    stride = width * 4
    if len(rgba) != stride * height:
        raise ValueError(f"Expected {stride * height} RGBA bytes, got {len(rgba)}")

    raw_rows = bytearray()
    prev_row = bytes(stride)
    for y in range(height):
        row = rgba[y * stride : (y + 1) * stride]
        if row == prev_row:
            raw_rows.append(2)
            raw_rows.extend(bytes(stride))
        else:
            cand_none = b"\x00" + row
            cand_sub = _filter_sub_row(row, 4)
            cand_up = _filter_up_row(row, prev_row)
            cand_paeth = _filter_paeth_row(row, prev_row, 4)
            best = min(
                (cand_paeth, cand_up, cand_sub, cand_none),
                key=lambda c: sum(b if b < 128 else 256 - b for b in c[1:]),
            )
            raw_rows.extend(best)
        prev_row = row

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def encode_ico(frames: list[tuple[int, bytes]]) -> bytes:
    """Pack PNG-encoded icon frames into a Windows .ico container."""
    header = struct.pack("<HHH", 0, 1, len(frames))
    entries = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(frames)

    for dim, png_bytes in frames:
        w_byte = 0 if dim == 256 else dim
        h_byte = 0 if dim == 256 else dim
        entries.extend(
            struct.pack(
                "<BBBBHHII",
                w_byte,
                h_byte,
                0,
                0,
                1,
                32,
                len(png_bytes),
                offset,
            )
        )
        payload.extend(png_bytes)
        offset += len(png_bytes)

    return header + bytes(entries) + bytes(payload)


def encode_icns(chunks: list[tuple[bytes, bytes]]) -> bytes:
    """Pack PNG-encoded icon chunks into a macOS .icns container."""
    body = bytearray()
    for ostype, png_bytes in chunks:
        if len(ostype) != 4:
            raise ValueError(f"ICNS OSType must be 4 bytes, got {ostype!r}")
        body.extend(ostype)
        body.extend(struct.pack(">I", 8 + len(png_bytes)))
        body.extend(png_bytes)
    return b"icns" + struct.pack(">I", 8 + len(body)) + bytes(body)


def generate_all(icons_dir: Path) -> None:
    """Generate all PNG, ICO, and ICNS brand icons into icons_dir."""
    from .render import (
        render_apple_touch_icon,
        render_maskable_icon,
        render_og_image,
        render_standard_icon,
    )

    icons_dir.mkdir(parents=True, exist_ok=True)

    png_16 = render_standard_icon(16)
    png_32 = render_standard_icon(32)
    png_48 = render_standard_icon(48)
    png_128 = render_standard_icon(128)
    png_192 = render_standard_icon(192)
    png_256 = render_standard_icon(256)
    png_512 = render_standard_icon(512)

    png_180 = render_apple_touch_icon(180)
    png_512_maskable = render_maskable_icon(512)
    png_og = render_og_image(1200, 630)

    ico_bytes = encode_ico([
        (16, png_16),
        (32, png_32),
        (48, png_48),
        (256, png_256),
    ])
    icns_bytes = encode_icns([
        (b"icp4", png_16),
        (b"icp5", png_32),
        (b"ic07", png_128),
        (b"ic08", png_256),
        (b"ic09", png_512),
    ])

    outputs = {
        "32x32.png": png_32,
        "128x128.png": png_128,
        "180x180.png": png_180,
        "192x192.png": png_192,
        "256x256.png": png_256,
        "512x512.png": png_512,
        "512x512-maskable.png": png_512_maskable,
        "og-image.png": png_og,
        "icon.ico": ico_bytes,
        "icon.icns": icns_bytes,
    }

    for filename, data in outputs.items():
        (icons_dir / filename).write_bytes(data)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    generate_all(repo_root / "math_explorer_gui" / "icons")
