"""WebAssembly binary inspection for wasm-bindgen and Rust libtest descriptors."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DiscoveredTest:
    canonical_name: str
    crate_qualified_name: str
    export_name: str | None
    ignored: bool = False


@dataclass(frozen=True)
class WasmBinarySummary:
    crate_name: str
    has_wbindgen_imports: bool
    has_main_export: bool
    wbgt_tests: list[DiscoveredTest]
    unit_tests: list[DiscoveredTest]


def _infer_crate_name(wasm_path: Path) -> str:
    stem = wasm_path.stem
    if "-" in stem:
        prefix, suffix = stem.rsplit("-", 1)
        if len(suffix) == 16 and all(c in "0123456789abcdef" for c in suffix.lower()):
            return prefix
    return stem


def _read_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7


def _read_sleb128(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if (byte & 0x80) == 0:
            if shift < 64 and (byte & 0x40) != 0:
                result |= -(1 << shift)
            return result, pos


def _read_wasm_string(buf: bytes, pos: int) -> tuple[str, int]:
    length, pos = _read_uleb128(buf, pos)
    text = buf[pos : pos + length].decode("utf-8", errors="replace")
    return text, pos + length


def _skip_limits(buf: bytes, pos: int) -> int:
    flags, pos = _read_uleb128(buf, pos)
    _, pos = _read_uleb128(buf, pos)
    if flags & 0x01:
        _, pos = _read_uleb128(buf, pos)
    return pos


def _parse_const_i32_expr(buf: bytes, pos: int) -> tuple[int | None, int]:
    opcode = buf[pos]
    pos += 1
    offset: int | None = None
    if opcode == 0x41:  # i32.const
        offset, pos = _read_sleb128(buf, pos)
    elif opcode == 0x42:  # i64.const
        _, pos = _read_sleb128(buf, pos)
    elif opcode == 0x23:  # global.get
        _, pos = _read_uleb128(buf, pos)
    while pos < len(buf) and buf[pos] != 0x0B:
        pos += 1
    return offset, pos + 1


def _read_linear_mem(
    active_segments: list[tuple[int, bytes]],
    ptr: int,
    length: int,
) -> bytes | None:
    for base, seg in active_segments:
        if base <= ptr and ptr + length <= base + len(seg):
            rel = ptr - base
            return seg[rel : rel + length]
    return None


def _decode_libtest_descriptor_at(
    seg: bytes,
    pos: int,
    active_segments: list[tuple[int, bytes]],
    crate_name: str,
) -> DiscoveredTest | None:
    (
        name_ptr,
        name_len,
        name_tag,
        src_ptr,
        src_len,
        msg_ptr,
        msg_len,
        start_line,
        start_col,
        end_line,
        end_col,
        flags,
    ) = struct.unpack_from("<12I", seg, pos)
    if name_tag != 0 or not (1 <= name_len <= 256 and 4 <= src_len <= 256):
        return None
    if not (
        1 <= start_line <= end_line <= 200_000
        and 1 <= start_col <= 10_000
        and 1 <= end_col <= 10_000
    ):
        return None
    if msg_ptr == 0 and msg_len != 0:
        return None
    src_bytes = _read_linear_mem(active_segments, src_ptr, src_len)
    if not src_bytes or not src_bytes.endswith(b".rs"):
        return None
    name_bytes = _read_linear_mem(active_segments, name_ptr, name_len)
    if not name_bytes:
        return None
    try:
        src_str = src_bytes.decode("utf-8")
        name_str = name_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not src_str or not all(c.isalnum() or c in "_:" for c in name_str):
        return None
    ignored = msg_ptr != 0 or ((flags >> 8) & 0xFF) == 1
    crate_qual = (
        name_str if name_str.startswith(f"{crate_name}::") else f"{crate_name}::{name_str}"
    )
    return DiscoveredTest(
        canonical_name=name_str,
        crate_qualified_name=crate_qual,
        export_name=None,
        ignored=ignored,
    )


def _extract_libtest_descriptors(
    active_segments: list[tuple[int, bytes]],
    crate_name: str,
) -> list[DiscoveredTest]:
    seen: set[str] = set()
    discovered: list[DiscoveredTest] = []
    for _base, seg in active_segments:
        limit = len(seg) - 48
        for pos in range(0, max(0, limit + 1), 4):
            item = _decode_libtest_descriptor_at(seg, pos, active_segments, crate_name)
            if item is None or item.canonical_name in seen:
                continue
            seen.add(item.canonical_name)
            discovered.append(item)
    return discovered


def _parse_import_section(data: bytes, idx: int) -> bool:
    has_wbindgen = False
    count, p = _read_uleb128(data, idx)
    for _ in range(count):
        mod_name, p = _read_wasm_string(data, p)
        field_name, p = _read_wasm_string(data, p)
        if mod_name.startswith("__wbindgen") or field_name.startswith("__wbindgen"):
            has_wbindgen = True
        kind = data[p]
        p += 1
        if kind == 0x00:
            _, p = _read_uleb128(data, p)
        elif kind == 0x01:
            p = _skip_limits(data, p + 1)
        elif kind == 0x02:
            p = _skip_limits(data, p)
        elif kind == 0x03:
            p += 2
        elif kind == 0x04:
            _, p = _read_uleb128(data, p + 1)
    return has_wbindgen


def _parse_export_section(
    data: bytes,
    idx: int,
    crate_name: str,
) -> tuple[bool, list[DiscoveredTest]]:
    has_main = False
    wbgt_tests: list[DiscoveredTest] = []
    count, p = _read_uleb128(data, idx)
    for _ in range(count):
        exp_name, p = _read_wasm_string(data, p)
        kind = data[p]
        p += 1
        _, p = _read_uleb128(data, p)
        if kind != 0x00:
            continue
        if exp_name == "main":
            has_main = True
        elif exp_name.startswith("__wbgt_"):
            prefix = "__wbgt__" if exp_name.startswith("__wbgt__") else "__wbgt_"
            raw_path = exp_name[len(prefix) :]
            canonical = raw_path
            if canonical.startswith(f"{crate_name}::"):
                canonical = canonical[len(crate_name) + 2 :]
            crate_qual = (
                raw_path if raw_path.startswith(f"{crate_name}::") else f"{crate_name}::{canonical}"
            )
            wbgt_tests.append(
                DiscoveredTest(
                    canonical_name=canonical,
                    crate_qualified_name=crate_qual,
                    export_name=exp_name,
                    ignored=False,
                )
            )
    return has_main, wbgt_tests


def _parse_data_section(data: bytes, idx: int) -> list[tuple[int, bytes]]:
    active_segments: list[tuple[int, bytes]] = []
    count, p = _read_uleb128(data, idx)
    for _ in range(count):
        mode, p = _read_uleb128(data, p)
        if mode == 0:
            offset, p = _parse_const_i32_expr(data, p)
            seg_len, p = _read_uleb128(data, p)
            if offset is not None:
                active_segments.append((offset, data[p : p + seg_len]))
            p += seg_len
        elif mode == 1:
            seg_len, p = _read_uleb128(data, p)
            p += seg_len
        elif mode == 2:
            _, p = _read_uleb128(data, p)
            offset, p = _parse_const_i32_expr(data, p)
            seg_len, p = _read_uleb128(data, p)
            if offset is not None:
                active_segments.append((offset, data[p : p + seg_len]))
            p += seg_len
    return active_segments


def inspect_wasm_binary(wasm_path: Path) -> WasmBinarySummary:
    data = wasm_path.read_bytes()
    if len(data) < 8 or data[:4] != b"\x00asm":
        raise RuntimeError(f"Invalid WebAssembly binary header in {wasm_path}")

    crate_name = _infer_crate_name(wasm_path)
    has_wbindgen_imports = False
    has_main_export = False
    wbgt_tests: list[DiscoveredTest] = []
    active_segments: list[tuple[int, bytes]] = []

    idx = 8
    while idx < len(data):
        section_id = data[idx]
        idx += 1
        section_len, idx = _read_uleb128(data, idx)
        section_end = idx + section_len

        if section_id == 2:
            has_wbindgen_imports = has_wbindgen_imports or _parse_import_section(data, idx)
        elif section_id == 7:
            found_main, found_wbgt = _parse_export_section(data, idx, crate_name)
            has_main_export = has_main_export or found_main
            wbgt_tests.extend(found_wbgt)
        elif section_id == 11:
            active_segments.extend(_parse_data_section(data, idx))

        idx = section_end

    unit_tests = _extract_libtest_descriptors(active_segments, crate_name) if has_main_export else []
    return WasmBinarySummary(
        crate_name=crate_name,
        has_wbindgen_imports=has_wbindgen_imports,
        has_main_export=has_main_export,
        wbgt_tests=wbgt_tests,
        unit_tests=unit_tests,
    )
