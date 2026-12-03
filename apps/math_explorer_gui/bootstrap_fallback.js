// Standalone fallback recovery renderer for bootstrap.js when reload.js is unavailable.
'use strict';
{
    const FALLBACK_CATEGORY_COPY = {
        network: {
            title: 'Network Error Loading Math Explorer',
            message:
                'Math Explorer could not finish downloading its WebAssembly application files. Your connection may have been interrupted or the server returned an error.',
            heading: 'Recovery Steps',
            steps: [
                'Check your internet connection and verify that firewalls, proxies, or content blockers allow .js and .wasm requests.',
                'Select Reload Page below (or perform a hard refresh) to retry downloading the application.',
                'If the server is temporarily unavailable, wait a moment and reload.',
            ],
        },
        compile: {
            title: 'WebAssembly Startup Error',
            message:
                'Your browser downloaded the application bundle, but failed to compile, instantiate, or start the WebAssembly module.',
            heading: 'Recovery Steps',
            steps: [
                'Select Reload Page or perform a hard refresh to bypass stale or corrupted cached files.',
                'Ensure you are using a current browser release with WebAssembly enabled.',
                'Verify that browser extensions or enterprise policies do not block WebAssembly execution.',
            ],
        },
        runtime: {
            title: 'Application Runtime Error',
            message:
                'Math Explorer encountered an unexpected runtime error or WebAssembly panic and halted safely to protect your session.',
            heading: 'Recovery Steps',
            steps: [
                'Select Reload Page below to restart the simulation engine.',
                'Select Reset Workspace & Reload to quarantine saved local state if the crash repeats.',
            ],
        },
        isolation: {
            title: 'Browser Isolation & Shared Memory Unavailable',
            message:
                'Math Explorer encountered an operation requiring SharedArrayBuffer or browser isolation that is unavailable in this context.',
            heading: 'Recovery Steps',
            steps: [
                'Open Math Explorer over HTTPS or localhost in a standard browser window.',
                'Allow site data and standard WebAssembly memory features, then select Reload Page.',
            ],
        },
        timeout: {
            title: 'Startup Timed Out',
            message:
                'Loading Math Explorer timed out before startup could complete. Select Reload Page to retry.',
            heading: 'Recovery Steps',
            steps: [
                'Confirm your network connection is active and select Reload Page below to retry cleanly.',
            ],
        },
        webgl: {
            title: 'WebGL Initialization Failed',
            message:
                'Math Explorer requires WebGL and hardware acceleration to render interactive simulations.',
            heading: 'Enable Hardware Acceleration & WebGL',
            steps: [],
        },
    };

    const STREAM_TRUNCATION_PATTERN =
        /stream truncated|truncated stream|stream interrupted|stream closed early|ended early|empty response|0 bytes received|unexpected eof|unexpected end of|premature eof|incomplete download|incomplete transfer|err_incomplete_chunked_encoding|err_content_decoding_failed|err_http2_protocol_error|failed to read from a readablestream|buffersource argument is empty|fell off end|extends past end of the module/i;

    const NON_WASM_RESPONSE_PATTERN =
        /unexpected content-type|unexpected response mime type|unsupported mime type|incorrect response mime type|disallowed mime type|not a valid javascript mime type|mime type of|expected ['"]?application\/wasm['"]?|non-webassembly response|lacks \\0asm binary header/i;

    const FIREFOX_INTERNAL_ERROR_PATTERN =
        /internalerror|out of memory|too much recursion|allocation size overflow/i;

    const RUNTIME_TRAP_PATTERN =
        /webassembly\.runtimeerror|runtimeerror|unreachable|panicked at|thread panicked|index out of bounds|memory access out of bounds/i;

    function markBootInitialized() {
        const root = document.documentElement;
        if (root && !root.hasAttribute('data-boot-initialized')) {
            root.setAttribute('data-boot-initialized', 'true');
        }
    }

    function bindFallbackReloadButton() {
        const reloadButton =
            document.getElementById('webgl_reload_button') ||
            document.querySelector('.reload-btn');
        if (reloadButton && !reloadButton.dataset.reloadBound) {
            reloadButton.dataset.reloadBound = 'true';
            reloadButton.addEventListener('click', (event) => {
                if (event && typeof event.preventDefault === 'function') {
                    event.preventDefault();
                }
                window.location.reload();
            });
        }
        return reloadButton;
    }

    function bindFallbackResetButton() {
        const resetBtn = document.getElementById('reset_workspace_button');
        if (resetBtn && !resetBtn.dataset.resetBound) {
            resetBtn.dataset.resetBound = 'true';
            resetBtn.addEventListener('click', (event) => {
                if (event && typeof event.preventDefault === 'function') {
                    event.preventDefault();
                }
                const shell = window.__mathExplorerShell;
                if (shell && typeof shell.resetWorkspaceAndReload === 'function') {
                    shell.resetWorkspaceAndReload();
                } else {
                    window.location.reload();
                }
            });
        }
    }

    function formatError(err) {
        if (!err) {
            return 'Unknown initialization error.';
        }
        if (typeof err === 'string') {
            return err;
        }
        if (err instanceof Error) {
            return err.name ? `${err.name}: ${err.message}` : err.message;
        }
        if (typeof err.message === 'string' && err.message.length > 0) {
            return err.name ? `${err.name}: ${err.message}` : err.message;
        }
        try {
            return JSON.stringify(err);
        } catch (_) {
            return String(err);
        }
    }

    function assetBaseName(assetPath) {
        if (!assetPath || typeof assetPath !== 'string') {
            return '';
        }
        const cleaned = assetPath.replace(/^\.\//, '').split(/[?#]/)[0];
        const parts = cleaned.split('/');
        return parts[parts.length - 1] || cleaned;
    }

    function lookupResourceHttpStatus(assetPath) {
        const boot = window.__mathExplorerBoot;
        if (boot && typeof boot.findFailedStartupResource === 'function') {
            const entry = boot.findFailedStartupResource(assetPath);
            if (entry && entry.status >= 400) {
                return entry.status;
            }
        }
        if (typeof performance === 'undefined' || typeof performance.getEntriesByType !== 'function') {
            return 0;
        }
        const targetName = assetBaseName(assetPath);
        if (!targetName) {
            return 0;
        }
        const entries = performance.getEntriesByType('resource') || [];
        for (let i = entries.length - 1; i >= 0; i -= 1) {
            const entry = entries[i];
            if (
                entry &&
                typeof entry.name === 'string' &&
                entry.name.indexOf(targetName) !== -1 &&
                typeof entry.responseStatus === 'number' &&
                entry.responseStatus >= 400
            ) {
                return entry.responseStatus;
            }
        }
        return 0;
    }

    function enrichAssetError(err, assetPath) {
        const baseText = formatError(err);
        const name = assetBaseName(assetPath);
        const statusCode = lookupResourceHttpStatus(assetPath);
        if (statusCode >= 400 && name) {
            const statusToken = `HTTP ${statusCode}`;
            if (baseText.indexOf(statusToken) !== -1 && baseText.indexOf(name) !== -1) {
                return baseText;
            }
            return `Failed to load startup asset ${name} (${statusToken}): ${baseText}`;
        }
        if (
            name &&
            baseText.indexOf(name) === -1 &&
            /failed to fetch|dynamically imported module|importing a module|load failed|networkerror/i.test(
                baseText,
            )
        ) {
            return `Failed to load startup asset ${name}: ${baseText}`;
        }
        return baseText;
    }

    function isFirefoxInternalError(err, detailText) {
        if (typeof InternalError !== 'undefined' && err instanceof InternalError) {
            return true;
        }
        if (err && typeof err === 'object' && err.name === 'InternalError') {
            return true;
        }
        return FIREFOX_INTERNAL_ERROR_PATTERN.test(detailText || formatError(err));
    }

    function classifyFallbackCategory(err, detailText, assetPath) {
        if (/timeout|timed out|stalled/i.test(detailText)) {
            return 'timeout';
        }
        if (lookupResourceHttpStatus(assetPath) >= 400) {
            return 'network';
        }
        if (
            STREAM_TRUNCATION_PATTERN.test(detailText) ||
            NON_WASM_RESPONSE_PATTERN.test(detailText) ||
            /http\s+[45]\d\d|status code is not ok|failed to fetch|networkerror|network error|load failed|dynamically imported module|importing a module script failed|failed to load startup|aborted|aborterror|err_aborted|err_failed|err_connection|err_internet|err_content_length_mismatch/i.test(
                detailText,
            )
        ) {
            return 'network';
        }
        if (/webgl|hardware acceleration|rendering context/i.test(detailText)) {
            return 'webgl';
        }
        if (/sharedarraybuffer|cross-origin isolat|crossoriginisolated/i.test(detailText)) {
            return 'isolation';
        }
        if (
            (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) ||
            RUNTIME_TRAP_PATTERN.test(detailText)
        ) {
            return 'runtime';
        }
        if (
            isFirefoxInternalError(err, detailText) ||
            (typeof WebAssembly !== 'undefined' &&
                (err instanceof WebAssembly.CompileError || err instanceof WebAssembly.LinkError)) ||
            err instanceof SyntaxError ||
            err instanceof RangeError ||
            err instanceof ReferenceError ||
            err instanceof TypeError
        ) {
            return 'compile';
        }
        return 'compile';
    }

    function hideBootSurfaceForFallback() {
        markBootInitialized();
        const root = document.documentElement;
        if (root) {
            root.setAttribute('data-boot-failed', 'true');
        }
        try {
            delete window.wasmBindings;
        } catch (_) {
            window.wasmBindings = undefined;
        }
        const loading = document.getElementById('loading_indicator');
        if (loading) {
            loading.setAttribute('aria-busy', 'false');
            loading.remove();
        }
        const canvas = document.getElementById('the_canvas_id');
        if (canvas) {
            canvas.setAttribute('style', 'display: none;');
        }
    }

    function populateFallbackDom(category, copy, detailText) {
        hideBootSurfaceForFallback();
        const errorContainer = document.getElementById('error_container');
        if (errorContainer) {
            errorContainer.setAttribute('role', 'region');
            errorContainer.removeAttribute('aria-live');
            errorContainer.setAttribute('data-error-category', category);
            errorContainer.setAttribute('data-error-active', 'true');
            errorContainer.setAttribute('style', 'display: flex;');
        }
        const assertiveSlot0 = document.getElementById('aria-live-assertive-slot-0');
        const assertiveSlot1 = document.getElementById('aria-live-assertive-slot-1');
        if (assertiveSlot1) {
            assertiveSlot1.textContent = '';
        }
        if (assertiveSlot0) {
            assertiveSlot0.textContent = `${copy.title}. ${copy.message}`;
        }
        const titleEl = document.getElementById('error_title');
        if (titleEl) {
            titleEl.textContent = copy.title;
        }
        const messageEl = document.getElementById('error_message');
        if (messageEl) {
            messageEl.textContent = copy.message;
        }
        if (category !== 'webgl') {
            const headingEl = document.getElementById('error_recovery_heading');
            if (headingEl) {
                headingEl.textContent = copy.heading;
            }
            const listEl = document.getElementById('error_recovery_list');
            if (listEl && Array.isArray(copy.steps)) {
                while (listEl.firstChild) {
                    listEl.removeChild(listEl.firstChild);
                }
                for (let i = 0; i < copy.steps.length; i += 1) {
                    const li = document.createElement('li');
                    li.textContent = copy.steps[i];
                    listEl.appendChild(li);
                }
            }
        }
        const detailsEl = document.getElementById('error_details');
        if (detailsEl && detailText) {
            detailsEl.textContent = detailText;
            detailsEl.setAttribute('style', 'display: block;');
        }
        bindFallbackResetButton();
        const reloadButton = bindFallbackReloadButton();
        if (reloadButton && typeof reloadButton.focus === 'function') {
            reloadButton.focus();
        }
    }

    function showBootstrapRecovery(err, assetPath) {
        const detailText = err ? 'Initialization error: ' + enrichAssetError(err, assetPath) : '';
        const category = classifyFallbackCategory(err, detailText, assetPath);
        if (category !== 'runtime') {
            window.__mathExplorerShell?.clearBootSentinel?.();
        }
        const copy = FALLBACK_CATEGORY_COPY[category] || FALLBACK_CATEGORY_COPY.compile;
        const apply = () => populateFallbackDom(category, copy, detailText);
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', apply, { once: true });
        } else {
            apply();
        }
    }

    window.__mathExplorerBootstrapFallback = {
        markBootInitialized: markBootInitialized,
        bindFallbackReloadButton: bindFallbackReloadButton,
        bindFallbackResetButton: bindFallbackResetButton,
        formatError: formatError,
        assetBaseName: assetBaseName,
        lookupResourceHttpStatus: lookupResourceHttpStatus,
        enrichAssetError: enrichAssetError,
        showBootstrapRecovery: showBootstrapRecovery,
    };
}
