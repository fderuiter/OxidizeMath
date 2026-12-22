"""Unit tests for cacheable origin path containment and ETag generation in pwa_cache.py."""

from __future__ import annotations

import http.client
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from playwright_smoke.pwa_cache import _make_cacheable_origin_handler  # noqa: E402
from web_test_common import ReusableThreadingTCPServer  # noqa: E402

HEX_ETAG_RE = re.compile(r'^"[0-9a-f]{64}"$')


class CacheableOriginHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self.dist_dir = root / "dist"
        self.dist_dir.mkdir()
        (self.dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
        (self.dist_dir / "bootstrap.js").write_text("console.log('boot');", encoding="utf-8")

        # Sibling directory sharing the exact 'dist' string prefix.
        self.sibling_dir = root / "dist_backup"
        self.sibling_dir.mkdir()
        (self.sibling_dir / "secret.txt").write_text("top-secret", encoding="utf-8")

        self.origin_hits: list[tuple[str, int]] = []
        self.origin_lock = threading.Lock()
        self.revision_state = {"rev": 1}
        self.throttle_state: dict[str, object] = {"enabled": False, "no_store_wasm": False}

        handler_cls = _make_cacheable_origin_handler(
            self.dist_dir,
            "default-src 'self'",
            self.origin_hits,
            self.origin_lock,
            self.revision_state,
            self.throttle_state,
        )
        self.server = ReusableThreadingTCPServer(("127.0.0.1", 0), handler_cls)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmpdir.cleanup()

    def _get(
        self, path: str, headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, body
        finally:
            conn.close()

    def test_blocks_sibling_prefix_directory_traversal(self) -> None:
        status, _, body = self._get("/../dist_backup/secret.txt")
        self.assertEqual(status, 404)
        self.assertNotIn(b"top-secret", body)

    def test_emits_quoted_sha256_hex_etag_and_revalidates_304(self) -> None:
        status, headers, body = self._get("/bootstrap.js?v=1")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"console.log('boot');")
        etag = headers.get("etag", "")
        self.assertRegex(etag, HEX_ETAG_RE)

        status_304, headers_304, body_304 = self._get(
            "/bootstrap.js", headers={"If-None-Match": etag}
        )
        self.assertEqual(status_304, 304)
        self.assertEqual(headers_304.get("etag"), etag)
        self.assertEqual(body_304, b"")

        # Revision bump changes the hashed ETag and returns 200.
        self.revision_state["rev"] = 2
        status_rev2, headers_rev2, body_rev2 = self._get(
            "/bootstrap.js", headers={"If-None-Match": etag}
        )
        self.assertEqual(status_rev2, 200)
        self.assertIn(b"// origin-rev-2", body_rev2)
        etag_rev2 = headers_rev2.get("etag", "")
        self.assertRegex(etag_rev2, HEX_ETAG_RE)
        self.assertNotEqual(etag_rev2, etag)


if __name__ == "__main__":
    unittest.main()
