"""Shared primitives for headless Chromium web test and smoke harnesses."""

from __future__ import annotations

import http.server

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

CONTAINER_SAFE_ARGS = [
    "--no-sandbox",
    "--disable-dev-shm-usage",
]

WEBGL_SWIFTSHADER_ARGS = [
    *CONTAINER_SAFE_ARGS,
    "--enable-webgl",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
]

WEBGL_DISABLED_ARGS = [
    *CONTAINER_SAFE_ARGS,
    "--disable-webgl",
    "--disable-webgl2",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
]


def raise_nofile_limit() -> None:
    """Raise the soft open-file-descriptor limit to the hard limit when supported."""
    if resource is None:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (OSError, ValueError):
        return


class ReusableThreadingTCPServer(http.server.ThreadingHTTPServer):
    """Threading HTTP/TCP server configured for fast local test restarts."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128
