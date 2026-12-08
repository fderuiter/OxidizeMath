// Standalone fallback recovery renderer for bootstrap.js when reload.js is unavailable.
'use strict';
{
    const CONTRACT =
        (typeof window !== 'undefined' && window.__mathExplorerContract) || {};
    const DEFAULT_CATEGORY = CONTRACT.default_category || 'network';
    const DOM_IDS = CONTRACT.dom_ids || {};

    function escapeRegex(text) {
        return String(text).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    const FALLBACK_DEFAULT_COPY = {
        title: 'Network Error Loading Math Explorer',
        message:
            'Math Explorer could not finish downloading its WebAssembly application files. Your connection may have been interrupted or the server returned an error.',
        heading: 'Recovery Steps',
        steps: [
            'Check your internet connection and verify that firewalls, proxies, or content blockers allow .js and .wasm requests.',
            'Select Reload Page below (or perform a hard refresh) to retry downloading the application.',
            'If the server is temporarily unavailable, wait a moment and reload.',
        ],
    };

    const STREAM_TRUNCATION_PATTERN =
        /stream truncated|truncated stream|stream interrupted|stream closed early|ended early|empty response|0 bytes received|unexpected eof|unexpected end of|premature eof|incomplete download|incomplete transfer|err_incomplete_chunked_encoding|err_content_decoding_failed|err_http2_protocol_error|failed to read from a readablestream|buffersource argument is empty|fell off end|extends past end of the module/i;

    const NON_WASM_RESPONSE_PATTERN =
        /unexpected content-type|unexpected response mime type|unsupported mime type|incorrect response mime type|disallowed mime type|not a valid javascript mime type|mime type of|expected ['"]?application\/wasm['"]?|non-webassembly response|lacks \\0asm binary header/i;

    const FIREFOX_INTERNAL_ERROR_PATTERN =
        /internalerror|out of memory|too much recursion|allocation size overflow/i;

    const RUNTIME_TRAP_PATTERN = new RegExp(
        (Array.isArray(CONTRACT.runtime_trap_tokens) && CONTRACT.runtime_trap_tokens.length > 0
            ? CONTRACT.runtime_trap_tokens
            : [
                  'webassembly.runtimeerror',
                  'runtimeerror',
                  'unreachable',
                  'panicked at',
                  'thread panicked',
                  'index out of bounds',
                  'integer overflow',
                  'attempt to divide by zero',
                  'unwrap()` on an',
                  'memory access out of bounds',
                  'call_indirect to a null',
                  'indirect call signature mismatch',
                  'stack overflow',
                  'maximum call stack size exceeded',
              ]
        )
            .map(escapeRegex)
            .join('|'),
        'i',
    );

    function markBootInitialized() {
        const root = document.documentElement;
        if (root && !root.hasAttribute('data-boot-initialized')) {
            root.setAttribute('data-boot-initialized', 'true');
        }
    }

    function bindFallbackReloadButton() {
        const reloadButton =
            document.getElementById(DOM_IDS.reload_button || 'webgl_reload_button') ||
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
        const resetBtn = document.getElementById(
            DOM_IDS.reset_workspace_button || 'reset_workspace_button',
        );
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
        const errorsApi = window.__mathExplorerErrors;
        if (errorsApi && typeof errorsApi.formatReason === 'function') {
            return errorsApi.formatReason(err) || 'Unknown initialization error.';
        }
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
        const errorsApi = window.__mathExplorerErrors;
        if (errorsApi && typeof errorsApi.getFailedResourceStatus === 'function') {
            return errorsApi.getFailedResourceStatus(assetPath);
        }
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
        const errorsApi = window.__mathExplorerErrors;
        if (errorsApi && typeof errorsApi.classifyError === 'function') {
            return errorsApi.classifyError(err || detailText, assetPath, {});
        }
        const text = detailText || formatError(err);
        if (/timeout|timed out|stalled/i.test(text)) {
            return 'timeout';
        }
        if (lookupResourceHttpStatus(assetPath) >= 400) {
            return 'network';
        }
        if (
            STREAM_TRUNCATION_PATTERN.test(text) ||
            NON_WASM_RESPONSE_PATTERN.test(text) ||
            /http\s+[45]\d\d|status code is not ok|failed to fetch|networkerror|network error|load failed|dynamically imported module|importing a module script failed|failed to load module|failed to load required startup|failed to load startup|aborted|aborterror|err_aborted|err_failed|err_connection|err_internet|err_content_length_mismatch/i.test(
                text,
            )
        ) {
            return 'network';
        }
        if (/webgl|hardware acceleration|rendering context/i.test(text)) {
            return 'webgl';
        }
        if (/sharedarraybuffer|cross-origin isolat|crossoriginisolated|atomics\.wait/i.test(text)) {
            return 'isolation';
        }
        if (
            (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) ||
            (err && typeof err === 'object' && err.name === 'RuntimeError') ||
            RUNTIME_TRAP_PATTERN.test(text)
        ) {
            return 'runtime';
        }
        if (
            isFirefoxInternalError(err, text) ||
            (typeof WebAssembly !== 'undefined' &&
                (err instanceof WebAssembly.CompileError || err instanceof WebAssembly.LinkError)) ||
            err instanceof SyntaxError ||
            err instanceof RangeError ||
            err instanceof ReferenceError ||
            err instanceof TypeError ||
            /compileerror|linkerror|magic word|magic number|webassembly\.instantiate|webassembly\.compile|integrity|content security policy|rangeerror|referenceerror|typeerror|wasm/i.test(
                text,
            )
        ) {
            return 'compile';
        }
        return DEFAULT_CATEGORY;
    }

    function selectFallbackCopy(category, detailText) {
        const errorsApi = window.__mathExplorerErrors;
        if (errorsApi && typeof errorsApi.selectCategoryConfig === 'function') {
            return errorsApi.selectCategoryConfig(category, detailText || '', {});
        }
        const categories =
            CONTRACT.error_categories && typeof CONTRACT.error_categories === 'object'
                ? CONTRACT.error_categories
                : {};
        return categories[category] || categories[DEFAULT_CATEGORY] || FALLBACK_DEFAULT_COPY;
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
        const loading = document.getElementById(DOM_IDS.loading_indicator || 'loading_indicator');
        if (loading) {
            loading.setAttribute('aria-busy', 'false');
            loading.remove();
        }
        const canvas = document.getElementById(DOM_IDS.canvas || 'the_canvas_id');
        if (canvas) {
            canvas.setAttribute('style', 'display: none;');
        }
    }

    function populateFallbackDom(category, copy, detailText) {
        hideBootSurfaceForFallback();
        const errorContainer = document.getElementById(
            DOM_IDS.error_container || 'error_container',
        );
        if (errorContainer) {
            errorContainer.setAttribute('role', 'region');
            errorContainer.removeAttribute('aria-live');
            errorContainer.setAttribute('data-error-category', category);
            errorContainer.setAttribute('data-error-active', 'true');
            errorContainer.setAttribute('style', 'display: flex;');
        }
        const assertiveSlot0 = document.getElementById(
            DOM_IDS.aria_live_assertive_slot_0 || 'aria-live-assertive-slot-0',
        );
        const assertiveSlot1 = document.getElementById(
            DOM_IDS.aria_live_assertive_slot_1 || 'aria-live-assertive-slot-1',
        );
        if (assertiveSlot1) {
            assertiveSlot1.textContent = '';
        }
        if (assertiveSlot0) {
            assertiveSlot0.textContent = `${copy.title}. ${copy.message}`;
        }
        const titleEl = document.getElementById(DOM_IDS.error_title || 'error_title');
        if (titleEl) {
            titleEl.textContent = copy.title;
        }
        const messageEl = document.getElementById(DOM_IDS.error_message || 'error_message');
        if (messageEl) {
            messageEl.textContent = copy.message;
        }
        if (category !== 'webgl') {
            const headingEl = document.getElementById(
                DOM_IDS.error_recovery_heading || 'error_recovery_heading',
            );
            if (headingEl) {
                headingEl.textContent = copy.heading;
            }
            const listEl = document.getElementById(
                DOM_IDS.error_recovery_list || 'error_recovery_list',
            );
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
        const detailsEl = document.getElementById(DOM_IDS.error_details || 'error_details');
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
        const copy = selectFallbackCopy(category, detailText);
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
        classifyFallbackCategory: classifyFallbackCategory,
        selectFallbackCopy: selectFallbackCopy,
        showBootstrapRecovery: showBootstrapRecovery,
    };
}
