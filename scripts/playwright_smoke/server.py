"""CSP verification, stamped dist artifact checks, and custom HTTP test server."""

from __future__ import annotations

import gzip
import html.parser
import http.server
import mimetypes
import re
import subprocess
import time
import tomllib
import urllib.parse
from pathlib import Path


class MetaCspParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.csp_values: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "meta":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if attr_map.get("http-equiv", "").lower() == "content-security-policy":
            self.csp_values.append(attr_map.get("content", ""))


class CspDistRequestHandler(http.server.SimpleHTTPRequestHandler):
    csp_header: str = ""
    truncated_br_chunk: bytes = b""

    def _referer_query_param(self, key: str) -> str:
        referer = self.headers.get("Referer", "")
        if not referer:
            return ""
        parsed = urllib.parse.urlsplit(referer)
        vals = urllib.parse.parse_qs(parsed.query).get(key)
        return vals[0] if vals else ""

    def _serve_dropped_wasm(self, payload: bytes, prefix_len: int, encoding: str | None) -> None:
        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "application/wasm")
        if encoding is not None:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload[:prefix_len])
        self.wfile.flush()
        self.close_connection = True

    def _serve_truncated_chunked_wasm(
        self,
        parts: tuple[bytes, ...],
        encoding: str | None,
    ) -> None:
        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "application/wasm")
        if encoding is not None:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for part in parts:
            self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    def _serve_streamed_compressed_wasm(self, payload: bytes, encoding: str, is_chunked: bool) -> None:
        slices = 4 if is_chunked else 8
        step = max(1, (len(payload) + slices - 1) // slices)

        self.protocol_version = "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "application/wasm")
        self.send_header("Content-Encoding", encoding)
        if is_chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()

        for offset in range(0, len(payload), step):
            chunk = payload[offset : offset + step]
            if is_chunked:
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            else:
                self.wfile.write(chunk)
            self.wfile.flush()
            if offset + step < len(payload):
                time.sleep(0.03)
        if is_chunked:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True

    def _serve_custom_wasm_mode(self, mode: str) -> bool:
        dist_root = Path(self.directory)
        wasm_path = dist_root / "math_explorer_gui_bg.wasm"
        br_path = dist_root / "math_explorer_gui_bg.wasm.br"
        gz_path = dist_root / "math_explorer_gui_bg.wasm.gz"

        if mode == "drop_identity":
            self._serve_dropped_wasm(wasm_path.read_bytes(), 131072, None)
            return True
        if mode == "drop_brotli":
            self._serve_dropped_wasm(br_path.read_bytes(), 65536, "br")
            return True
        if mode == "truncated_chunked":
            raw = wasm_path.read_bytes()
            self._serve_truncated_chunked_wasm((raw[:65536], raw[65536:131072]), None)
            return True
        if mode == "truncated_brotli_chunked":
            self._serve_truncated_chunked_wasm((self.truncated_br_chunk,), "br")
            return True
        if mode in ("full_br", "full_gz", "chunked_br", "chunked_gz"):
            is_br = "br" in mode
            payload = (br_path if is_br else gz_path).read_bytes()
            self._serve_streamed_compressed_wasm(
                payload,
                "br" if is_br else "gzip",
                mode.startswith("chunked_"),
            )
            return True
        return False

    def do_GET(self) -> None:
        clean_path = self.path.split("?")[0]
        referer = self.headers.get("Referer", "")
        if "stall_timeout_ms=" in referer and clean_path.endswith(".wasm"):
            time.sleep(0.9)
            try:
                body = b"\x00asm\x01\x00\x00\x00"
                self.send_response(200)
                self.send_header("Content-Type", "application/wasm")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass
            return
        if clean_path.endswith(".wasm"):
            wasm_mode = self._referer_query_param("wasm_mode")
            if wasm_mode:
                try:
                    if self._serve_custom_wasm_mode(wasm_mode):
                        return
                except OSError:
                    return
        try:
            super().do_GET()
        except OSError:
            pass

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", self.csp_header)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args: object) -> None:
        return


def verify_stamped_dist_artifacts(dist_dir: Path) -> tuple[int, int, int]:
    wasm_path = dist_dir / "math_explorer_gui_bg.wasm"
    br_path = dist_dir / "math_explorer_gui_bg.wasm.br"
    gz_path = dist_dir / "math_explorer_gui_bg.wasm.gz"
    bootstrap_path = dist_dir / "bootstrap.js"
    bootstrap_gz = dist_dir / "bootstrap.js.gz"
    bootstrap_br = dist_dir / "bootstrap.js.br"

    for artifact in (wasm_path, br_path, gz_path, bootstrap_path, bootstrap_gz, bootstrap_br):
        if not artifact.is_file():
            raise RuntimeError(f"Expected staged artifact missing at {artifact}")

    wasm_size = wasm_path.stat().st_size
    br_size = br_path.stat().st_size
    gz_size = gz_path.stat().st_size
    bootstrap_bytes = bootstrap_path.read_bytes()
    bootstrap_text = bootstrap_bytes.decode("utf-8")

    for const_name, expected_val in (
        ("WASM_SOURCE_SIZE", wasm_size),
        ("WASM_BROTLI_SIZE", br_size),
        ("WASM_GZIP_SIZE", gz_size),
    ):
        match = re.search(rf"^const {const_name} = (\d+);$", bootstrap_text, flags=re.MULTILINE)
        if not match or int(match.group(1)) != expected_val:
            raise AssertionError(
                f"Expected {const_name} = {expected_val} in {bootstrap_path}, got {match.group(0) if match else None!r}"
            )

    if gzip.decompress(bootstrap_gz.read_bytes()) != bootstrap_bytes:
        raise AssertionError("bootstrap.js.gz does not match stamped bootstrap.js")
    br_decoded = subprocess.run(
        ["brotli", "-d", "-c", str(bootstrap_br)], capture_output=True, check=True
    ).stdout
    if br_decoded != bootstrap_bytes:
        raise AssertionError("bootstrap.js.br does not match stamped bootstrap.js")

    print(
        f"[PASS] dist_stamping: source={wasm_size}B, brotli={br_size}B, gzip={gz_size}B (.gz/.br bootstrap match)"
    )
    return wasm_size, br_size, gz_size


def load_and_verify_production_csp(trunk_toml: Path, dist_dir: Path) -> str:
    config = tomllib.loads(trunk_toml.read_text(encoding="utf-8"))
    csp = config.get("serve", {}).get("headers", {}).get("Content-Security-Policy", "").strip()
    if not csp:
        raise RuntimeError(f"Missing [serve.headers].Content-Security-Policy in {trunk_toml}")

    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        raise RuntimeError(f"Built index.html not found at {index_html}")

    parser = MetaCspParser()
    parser.feed(index_html.read_text(encoding="utf-8"))
    if not parser.csp_values:
        raise RuntimeError(f"No <meta http-equiv='Content-Security-Policy'> found in {index_html}")
    expected_meta_csp = csp.replace(" frame-ancestors 'self';", "").strip()
    if parser.csp_values[0].strip() != expected_meta_csp:
        raise RuntimeError(
            f"CSP drift between {trunk_toml} ({expected_meta_csp!r}) and {index_html} ({parser.csp_values[0]!r})"
        )
    return csp


def configure_mimetypes() -> None:
    mimetypes.add_type("application/wasm", ".wasm")
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("application/json", ".json")
    mimetypes.add_type("image/svg+xml", ".svg")
    mimetypes.add_type("application/manifest+json", ".webmanifest")
