// Post-boot app-shell + runtime bundle Service Worker for Math Explorer GUI.
// Caches shell HTML/CSS/JS, stamped .wasm/JS/manifest bundle assets, and PWA icons
// (while excluding .pdf papers) with Content-Type and \0asm magic-byte validation
// before cache.put so offline PWA reloads serve HTTP 200 without HTML cache poisoning.
const SHELL_CACHE_NAME = 'math-explorer-shell-v1';
const SHELL_CACHE_PREFIX = 'math-explorer-shell-';

const CORE_SHELL_PATHS = [
    './',
    './index.html',
    './shell_themes.css',
    './shell_base.css',
    './shell_recovery.css',
    './shell_a11y.css',
    './shell_contract_data.js',
    './shell_storage.js',
    './error_catalog.js',
    './webgl_recovery_ui.js',
    './reload.js',
    './bootstrap_fallback.js',
    './bootstrap_stream.js',
    './bootstrap.js',
    './initializer.js',
    './sw.js',
];

const STAMPED_BUNDLE_PATHS = [
    './math_explorer_gui.js',
    './math_explorer_gui_bg.wasm',
    './traceability_manifest.json',
];

const OPTIONAL_SHELL_PATHS = [
    './site.webmanifest',
    './favicon.ico',
    './favicon.svg',
    './32x32.png',
    './128x128.png',
    './180x180.png',
    './192x192.png',
    './256x256.png',
    './512x512.png',
    './512x512-maskable.png',
];

const SHELL_PATH_SET = new Set(
    CORE_SHELL_PATHS.concat(STAMPED_BUNDLE_PATHS, OPTIONAL_SHELL_PATHS).map((relPath) =>
        relPath.replace(/^\.\//, '')
    )
);

function scopeBaseUrl() {
    return (self.registration && self.registration.scope) || self.location.href;
}

function indexCacheKey() {
    return new URL('./index.html', scopeBaseUrl()).href;
}

function normalizeRelativeShellPath(requestUrl) {
    const scopePath = new URL('./', scopeBaseUrl()).pathname;
    if (!requestUrl.pathname.startsWith(scopePath)) {
        return null;
    }
    return requestUrl.pathname.slice(scopePath.length);
}

function isShellNavigationPath(relPath) {
    return relPath === '' || relPath === 'index.html';
}

function isShellAssetPath(relPath) {
    if (relPath === null) {
        return false;
    }
    if (/\.pdf$/i.test(relPath)) {
        return false;
    }
    return SHELL_PATH_SET.has(relPath);
}

async function isCacheableResponse(relPath, response, isNavigate) {
    if (!response || !response.ok || response.type === 'opaque') {
        return false;
    }
    const contentType = (response.headers.get('content-type') || '').toLowerCase();
    if (isNavigate || isShellNavigationPath(relPath)) {
        return contentType.includes('text/html');
    }
    if (/\.wasm$/i.test(relPath)) {
        if (!contentType.includes('application/wasm')) {
            return false;
        }
        try {
            const buf = await response.clone().arrayBuffer();
            const bytes = new Uint8Array(buf);
            return (
                bytes.length >= 4 &&
                bytes[0] === 0x00 &&
                bytes[1] === 0x61 &&
                bytes[2] === 0x73 &&
                bytes[3] === 0x6d
            );
        } catch (_err) {
            return false;
        }
    }
    if (/\.js$/i.test(relPath)) {
        return contentType.includes('javascript') || contentType.includes('ecmascript');
    }
    if (/\.css$/i.test(relPath)) {
        return contentType.includes('text/css');
    }
    if (/\.json$/i.test(relPath)) {
        return contentType.includes('application/json') || contentType.includes('text/json');
    }
    if (/\.webmanifest$/i.test(relPath)) {
        return contentType.includes('manifest+json') || contentType.includes('application/json');
    }
    if (/\.svg$/i.test(relPath)) {
        return contentType.includes('image/svg+xml');
    }
    if (/\.png$/i.test(relPath)) {
        return contentType.includes('image/png');
    }
    if (/\.ico$/i.test(relPath)) {
        return contentType.includes('icon') || contentType.includes('image/ico');
    }
    return false;
}

function buildOfflineUnavailableResponse() {
    return new Response('Offline: resource unavailable in Math Explorer app shell cache.', {
        status: 503,
        statusText: 'Service Unavailable',
        headers: {
            'Content-Type': 'text/plain; charset=utf-8',
            'Cache-Control': 'no-store',
        },
    });
}

async function precachePathList(cache, base, paths) {
    for (const relPath of paths) {
        const targetUrl = new URL(relPath, base).href;
        const normalized = relPath.replace(/^\.\//, '');
        try {
            const response = await fetch(targetUrl);
            if (await isCacheableResponse(normalized, response, isShellNavigationPath(normalized))) {
                await cache.put(targetUrl, response);
            }
        } catch (_err) {
            // Best-effort during install; runtime fetch populates cache on online loads
        }
    }
}

async function precacheShell() {
    const cache = await caches.open(SHELL_CACHE_NAME);
    const base = scopeBaseUrl();
    await precachePathList(cache, base, CORE_SHELL_PATHS);
    await precachePathList(cache, base, STAMPED_BUNDLE_PATHS);
    await precachePathList(cache, base, OPTIONAL_SHELL_PATHS);
}

self.addEventListener('install', (event) => {
    event.waitUntil(
        precacheShell().then(() => self.skipWaiting())
    );
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        (async () => {
            const keys = await caches.keys();
            await Promise.all(
                keys
                    .filter((key) => key.startsWith(SHELL_CACHE_PREFIX) && key !== SHELL_CACHE_NAME)
                    .map((staleKey) => caches.delete(staleKey))
            );
            await self.clients.claim();
        })()
    );
});

async function handleShellOrNavigateFetch(request, isNavigate, relPath) {
    const cacheKey = isNavigate
        ? indexCacheKey()
        : new URL(request.url).origin + new URL(request.url).pathname;

    try {
        const networkResponse = await fetch(request);
        if (await isCacheableResponse(relPath, networkResponse, isNavigate)) {
            try {
                const cache = await caches.open(SHELL_CACHE_NAME);
                await cache.put(cacheKey, networkResponse.clone());
            } catch (_cacheErr) {
                // Storage quota errors must never discard a valid network response
            }
        }
        return networkResponse;
    } catch (_networkErr) {
        const cache = await caches.open(SHELL_CACHE_NAME);
        const cached =
            (await cache.match(cacheKey)) ||
            (await cache.match(request, { ignoreSearch: true })) ||
            (isNavigate ? await cache.match(new URL('./', scopeBaseUrl()).href) : undefined);
        if (cached) {
            return cached;
        }
        return buildOfflineUnavailableResponse();
    }
}

async function handleUncachedRuntimeFetch(request) {
    try {
        return await fetch(request);
    } catch (_networkErr) {
        return buildOfflineUnavailableResponse();
    }
}

self.addEventListener('fetch', (event) => {
    const request = event.request;
    if (!request || request.method !== 'GET') {
        return;
    }
    if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') {
        return;
    }

    let requestUrl;
    try {
        requestUrl = new URL(request.url);
    } catch (_err) {
        return;
    }
    if (requestUrl.origin !== self.location.origin) {
        return;
    }

    const relPath = normalizeRelativeShellPath(requestUrl);
    const isShellNavigate =
        (request.mode === 'navigate' || request.destination === 'document') &&
        isShellNavigationPath(relPath);

    if (isShellNavigate || isShellAssetPath(relPath)) {
        event.respondWith(handleShellOrNavigateFetch(request, isShellNavigate, relPath));
        return;
    }

    event.respondWith(handleUncachedRuntimeFetch(request));
});
