// Lightweight post-boot app-shell Service Worker for Math Explorer GUI.
// Caches only lightweight shell HTML/JS/metadata (excluding the multi-MB .wasm bundle)
// while honoring fresh HTTP cache entries on normal navigations so offline reloads
// render #error_container cleanly instead of failing navigation with net::ERR_FAILED.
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

const OPTIONAL_SHELL_PATHS = [
    './site.webmanifest',
    './favicon.ico',
    './favicon.svg',
    './32x32.png',
    './180x180.png',
];

const SHELL_PATH_SET = new Set(
    CORE_SHELL_PATHS.concat(OPTIONAL_SHELL_PATHS).map((relPath) =>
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
    if (
        /\.wasm$/i.test(relPath) ||
        /\.pdf$/i.test(relPath) ||
        /(^|\/)math_explorer_gui\.js$/i.test(relPath)
    ) {
        return false;
    }
    return SHELL_PATH_SET.has(relPath);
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

async function precacheShell() {
    const cache = await caches.open(SHELL_CACHE_NAME);
    const base = scopeBaseUrl();

    for (const relPath of CORE_SHELL_PATHS) {
        const targetUrl = new URL(relPath, base).href;
        try {
            const response = await fetch(targetUrl);
            if (response && response.ok) {
                await cache.put(targetUrl, response);
            }
        } catch (_err) {
            // Best-effort during install; runtime fetch populates cache on online loads
        }
    }

    for (const relPath of OPTIONAL_SHELL_PATHS) {
        const targetUrl = new URL(relPath, base).href;
        try {
            const response = await fetch(targetUrl);
            if (response && response.ok) {
                await cache.put(targetUrl, response);
            }
        } catch (_err) {
            // Optional icon/manifest errors never block service worker installation
        }
    }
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

async function handleShellOrNavigateFetch(request, isNavigate) {
    const cacheKey = isNavigate
        ? indexCacheKey()
        : new URL(request.url).origin + new URL(request.url).pathname;

    try {
        const networkResponse = await fetch(request);
        if (networkResponse && networkResponse.ok) {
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
        event.respondWith(handleShellOrNavigateFetch(request, isShellNavigate));
        return;
    }

    event.respondWith(handleUncachedRuntimeFetch(request));
});
