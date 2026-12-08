// Error category catalog, ResourceTiming HTTP status inspection, and fault classification
// for pre-boot asset/compile errors and post-boot WebAssembly runtime panics/rejections.
'use strict';
{
    const CONTRACT =
        (typeof window !== 'undefined' && window.__mathExplorerContract) || {};
    const DEFAULT_CATEGORY = CONTRACT.default_category || 'network';
    const DOM_IDS = CONTRACT.dom_ids || {};

    function escapeRegex(text) {
        return String(text).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    function buildAssetPattern(assets) {
        const list =
            Array.isArray(assets) && assets.length > 0
                ? assets
                : [
                      'shell_contract_data.js',
                      'shell_storage.js',
                      'error_catalog.js',
                      'webgl_recovery_ui.js',
                      'reload.js',
                      'bootstrap_fallback.js',
                      'bootstrap_stream.js',
                      'bootstrap.js',
                      'initializer.js',
                      'math_explorer_gui.js',
                      'math_explorer_gui_bg.wasm',
                  ];
        return new RegExp('(?:^|\\/)(' + list.map(escapeRegex).join('|') + ')(?:[?#]|$)', 'i');
    }

    function buildTrapPattern(tokens) {
        const list =
            Array.isArray(tokens) && tokens.length > 0
                ? tokens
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
                  ];
        return new RegExp(list.map(escapeRegex).join('|'), 'i');
    }

    const STARTUP_ASSET_PATTERN = buildAssetPattern(
        CONTRACT.shell_paths && CONTRACT.shell_paths.startup_assets,
    );

    const FALLBACK_NETWORK_COPY = {
        title: 'Network Error Loading Math Explorer',
        message:
            'Math Explorer could not finish downloading its WebAssembly application files. Your connection may have been interrupted or the server returned an error.',
        heading: 'Recovery Steps',
        steps: [
            'Check your internet connection and verify that firewalls, proxies, or content blockers allow .js and .wasm requests.',
            'Select Reload Page below (or perform a hard refresh) to retry downloading the application.',
            'If the server is temporarily unavailable, wait a moment and reload.',
        ],
        alert:
            'Network error loading Math Explorer. Check your internet connection and select Reload Page to retry.',
    };

    const ERROR_CATEGORIES =
        CONTRACT.error_categories && typeof CONTRACT.error_categories === 'object'
            ? CONTRACT.error_categories
            : { network: FALLBACK_NETWORK_COPY };

    const COMPILE_TIMEOUT_COPY =
        CONTRACT.compile_timeout_copy || ERROR_CATEGORIES.timeout || FALLBACK_NETWORK_COPY;

    const rawWebglLost = CONTRACT.webgl_context_lost_copy || {};
    const WEBGL_CONTEXT_LOST_COPY = {
        title: rawWebglLost.title || 'WebGL Graphics Context Lost',
        message:
            rawWebglLost.message ||
            'Your browser lost its WebGL graphics context and could not restore hardware rendering automatically.',
        blockedStorageMessage:
            rawWebglLost.blocked_storage_message ||
            'Your browser lost its WebGL graphics context and blocked local storage writes.',
        alert:
            rawWebglLost.alert ||
            'WebGL graphics context lost and could not be restored automatically. Select Reload Page to recover.',
        blockedStorageAlert:
            rawWebglLost.blocked_storage_alert ||
            'WebGL graphics context lost and browser storage blocked saving. Download your saved workspace envelope before selecting Reload Page.',
    };

    const STREAM_TRUNCATION_PATTERN =
        /stream truncated|truncated stream|stream interrupted|stream closed early|ended early|empty response|0 bytes received|unexpected eof|unexpected end of|premature eof|incomplete download|incomplete transfer|err_incomplete_chunked_encoding|err_content_decoding_failed|err_http2_protocol_error|failed to read from a readablestream|buffersource argument is empty|fell off end|extends past end of the module/i;

    const NON_WASM_RESPONSE_PATTERN =
        /unexpected content-type|unexpected response mime type|unsupported mime type|incorrect response mime type|disallowed mime type|not a valid javascript mime type|mime type of|expected ['"]?application\/wasm['"]?|non-webassembly response|lacks \\0asm binary header/i;

    const FIREFOX_INTERNAL_ERROR_PATTERN =
        /internalerror|out of memory|too much recursion|allocation size overflow/i;

    const RUNTIME_TRAP_PATTERN = buildTrapPattern(CONTRACT.runtime_trap_tokens);

    function formatReason(reason) {
        if (!reason) {
            return '';
        }
        if (typeof reason === 'string') {
            return reason;
        }
        if (reason instanceof Error) {
            return reason.name ? reason.name + ': ' + reason.message : reason.message;
        }
        if (typeof reason.message === 'string' && reason.message.length > 0) {
            return reason.name ? reason.name + ': ' + reason.message : reason.message;
        }
        try {
            return JSON.stringify(reason);
        } catch (_err) {
            return String(reason);
        }
    }

    function normalizeHintToken(urlHint) {
        if (!urlHint || typeof urlHint !== 'string') {
            return '';
        }
        const stripped = urlHint.replace(/^\.\//, '').split(/[?#]/)[0];
        const parts = stripped.split('/');
        return parts[parts.length - 1] || stripped;
    }

    function findFailedStartupResource(urlHint) {
        if (typeof performance === 'undefined' || typeof performance.getEntriesByType !== 'function') {
            return null;
        }
        const entries = performance.getEntriesByType('resource') || [];
        const hintToken = normalizeHintToken(urlHint);
        for (let i = entries.length - 1; i >= 0; i -= 1) {
            const entry = entries[i];
            if (!entry || typeof entry.name !== 'string') {
                continue;
            }
            const matchesTarget = hintToken
                ? entry.name.indexOf(hintToken) !== -1
                : STARTUP_ASSET_PATTERN.test(entry.name);
            if (matchesTarget && typeof entry.responseStatus === 'number' && entry.responseStatus >= 400) {
                const nameMatch = entry.name.split(/[?#]/)[0].split('/').pop() || entry.name;
                return { url: entry.name, name: nameMatch, status: entry.responseStatus };
            }
        }
        return null;
    }

    function getFailedResourceStatus(urlHint) {
        const failed = findFailedStartupResource(urlHint);
        return failed ? failed.status : 0;
    }

    function hasFailedResourceStatus(urlHint) {
        return getFailedResourceStatus(urlHint) >= 400;
    }

    function isBenignRuntimeNoise(reason) {
        const text = formatReason(reason);
        return /resizeobserver loop (?:completed with undelivered notifications|limit exceeded)/i.test(
            text,
        );
    }

    function isFirefoxInternalError(reason, text) {
        if (typeof InternalError !== 'undefined' && reason instanceof InternalError) {
            return true;
        }
        if (reason && typeof reason === 'object' && reason.name === 'InternalError') {
            return true;
        }
        return FIREFOX_INTERNAL_ERROR_PATTERN.test(text);
    }

    function isRuntimeTrap(reason, text) {
        if (typeof WebAssembly !== 'undefined' && reason instanceof WebAssembly.RuntimeError) {
            return true;
        }
        if (reason && typeof reason === 'object' && reason.name === 'RuntimeError') {
            return true;
        }
        return RUNTIME_TRAP_PATTERN.test(text);
    }

    function isCompileOrLinkFailure(reason, text) {
        if (isFirefoxInternalError(reason, text)) {
            return true;
        }
        if (
            typeof WebAssembly !== 'undefined' &&
            (reason instanceof WebAssembly.CompileError || reason instanceof WebAssembly.LinkError)
        ) {
            return true;
        }
        if (reason instanceof SyntaxError) {
            return true;
        }
        return /compileerror|linkerror|magic word|magic number|webassembly\.instantiate|webassembly\.compile|integrity|content security policy/i.test(
            text,
        );
    }

    function classifyError(reason, resourceUrl, context) {
        const ctx = context && typeof context === 'object' ? context : {};
        const text = formatReason(reason);
        if (/timeout|timed out|stalled/i.test(text)) {
            return 'timeout';
        }
        if (resourceUrl && hasFailedResourceStatus(resourceUrl)) {
            return 'network';
        }
        if (
            STREAM_TRUNCATION_PATTERN.test(text) ||
            NON_WASM_RESPONSE_PATTERN.test(text) ||
            /http\s+[45]\d\d|status code is not ok|failed to fetch|networkerror|network error|load failed|error loading dynamically imported module|importing a module script failed|failed to load module|dynamically imported module|aborted|aborterror|err_aborted|err_failed|err_connection|err_internet|err_content_length_mismatch|failed to load required startup|failed to load startup/i.test(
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
        if (ctx.hasFatalPanic || isRuntimeTrap(reason, text)) {
            return 'runtime';
        }
        if (isCompileOrLinkFailure(reason, text)) {
            return 'compile';
        }
        if (ctx.bootCompleted || ctx.sentinelArmed) {
            return 'runtime';
        }
        if (
            reason instanceof RangeError ||
            reason instanceof ReferenceError ||
            reason instanceof TypeError ||
            /rangeerror|referenceerror|typeerror|wasm/i.test(text)
        ) {
            return 'compile';
        }
        return DEFAULT_CATEGORY;
    }

    function selectCategoryConfig(resolvedCategory, detailText, state) {
        const st = state && typeof state === 'object' ? state : {};
        if (
            resolvedCategory === 'timeout' &&
            (st.currentPhase === 'compile' || /compil|graphics|webrunner/i.test(detailText))
        ) {
            return COMPILE_TIMEOUT_COPY;
        }
        if (resolvedCategory === 'webgl' && (st.bootCompleted || st.webglContextLostOccurred)) {
            return {
                title: WEBGL_CONTEXT_LOST_COPY.title,
                message: st.storageWriteBlocked
                    ? WEBGL_CONTEXT_LOST_COPY.blockedStorageMessage
                    : WEBGL_CONTEXT_LOST_COPY.message,
                heading: (ERROR_CATEGORIES.webgl && ERROR_CATEGORIES.webgl.heading) || 'Enable Hardware Acceleration & WebGL',
                steps: [],
                alert: st.storageWriteBlocked
                    ? WEBGL_CONTEXT_LOST_COPY.blockedStorageAlert
                    : WEBGL_CONTEXT_LOST_COPY.alert,
            };
        }
        return ERROR_CATEGORIES[resolvedCategory] || ERROR_CATEGORIES[DEFAULT_CATEGORY] || FALLBACK_NETWORK_COPY;
    }

    function enrichFailureReason(reason, resourceUrl) {
        const text = formatReason(reason);
        const failed = findFailedStartupResource(resourceUrl);
        if (!failed) {
            return reason;
        }
        const statusLabel = 'HTTP ' + failed.status;
        if (text.indexOf(statusLabel) !== -1 && text.indexOf(failed.name) !== -1) {
            return reason;
        }
        return (
            'Failed to load required startup asset ' +
            failed.name +
            ' (' +
            statusLabel +
            ')' +
            (text ? ': ' + text : '')
        );
    }

    function resolveTimeoutParam(globalOverrideName, queryParamName, defaultMs, minimumMs) {
        const floorMs = typeof minimumMs === 'number' ? minimumMs : 100;
        const overrideVal = window[globalOverrideName];
        if (typeof overrideVal === 'number' && Number.isFinite(overrideVal) && overrideVal >= floorMs) {
            return Math.floor(overrideVal);
        }
        try {
            const params = new URLSearchParams(window.location.search);
            const raw = params.get(queryParamName);
            if (raw !== null) {
                const parsed = Number(raw);
                if (Number.isFinite(parsed) && parsed >= floorMs) {
                    return Math.floor(parsed);
                }
            }
        } catch (_err) {
            // Ignore URL parsing errors in constrained environments
        }
        return defaultMs;
    }

    function mergeDuplicateHttpErrorDetails(details) {
        const extraDetail = formatReason(details);
        const detailsEl = extraDetail ? document.getElementById(DOM_IDS.error_details || 'error_details') : null;
        if (!detailsEl) {
            return;
        }
        const existing = detailsEl.textContent || '';
        if (/http\s+[45]\d\d/i.test(extraDetail) && !/http\s+[45]\d\d/i.test(existing)) {
            detailsEl.textContent = extraDetail;
            detailsEl.style.display = 'block';
        }
    }

    window.__mathExplorerErrors = {
        DEFAULT_CATEGORY: DEFAULT_CATEGORY,
        ERROR_CATEGORIES: ERROR_CATEGORIES,
        formatReason: formatReason,
        findFailedStartupResource: findFailedStartupResource,
        getFailedResourceStatus: getFailedResourceStatus,
        hasFailedResourceStatus: hasFailedResourceStatus,
        isBenignRuntimeNoise: isBenignRuntimeNoise,
        classifyError: classifyError,
        selectCategoryConfig: selectCategoryConfig,
        enrichFailureReason: enrichFailureReason,
        resolveTimeoutParam: resolveTimeoutParam,
        mergeDuplicateHttpErrorDetails: mergeDuplicateHttpErrorDetails,
    };
}
