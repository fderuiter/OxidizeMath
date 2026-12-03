// External WebAssembly bootstrap module for Math Explorer GUI under strict CSP ('self').
// Dynamically imports initializer.js and math_explorer_gui.js, streams WebAssembly download
// progress with AbortSignal cancellation, arms the boot sentinel, and routes failures cleanly.

const WASM_SOURCE_SIZE = 0;
const WASM_BROTLI_SIZE = 0;
const WASM_GZIP_SIZE = 0;
const INITIALIZER_PATH = './initializer.js';
const MODULE_PATH = './math_explorer_gui.js';
const WASM_PATH = './math_explorer_gui_bg.wasm';
const FALLBACK_STALL_TIMEOUT_MS = 12000;
const FALLBACK_COMPILE_TIMEOUT_MS = 45000;

const fallbackApi = window.__mathExplorerBootstrapFallback;
const streamApi = window.__mathExplorerBootstrapStream;

streamApi.configureStampedSizes({
    source: WASM_SOURCE_SIZE,
    brotli: WASM_BROTLI_SIZE,
    gzip: WASM_GZIP_SIZE,
});

const {
    markBootInitialized,
    bindFallbackReloadButton,
    bindFallbackResetButton,
    assetBaseName,
    lookupResourceHttpStatus,
    enrichAssetError,
    showBootstrapRecovery,
} = fallbackApi;

const { isBootAborted, fetchWasmWithProgress, createStartupProgressProxy } = streamApi;

function attachAssetPath(promise, assetPath) {
    return promise.then(
        (value) => value,
        (error) => Promise.reject({ __startupAssetFailure: true, error, assetPath }),
    );
}

function resolveFallbackTimeout(paramName, fallbackMs) {
    try {
        const params = new URLSearchParams(window.location.search);
        const raw = params.get(paramName);
        if (raw !== null) {
            const parsed = Number(raw);
            if (Number.isFinite(parsed) && parsed >= 100) {
                return Math.floor(parsed);
            }
        }
    } catch (_) {
        // Ignore URL parsing errors
    }
    return fallbackMs;
}

function createFallbackWatchdog(boot, localAbort) {
    let fallbackTimerId = null;
    return {
        arm(ms, label) {
            if (boot || !localAbort) {
                return;
            }
            if (fallbackTimerId !== null) {
                window.clearTimeout(fallbackTimerId);
            }
            fallbackTimerId = window.setTimeout(() => {
                fallbackTimerId = null;
                if (!document.getElementById('loading_indicator')) {
                    return;
                }
                const err = new Error(`Startup stalled for ${ms} ms without progress (${label}).`);
                try {
                    localAbort.abort(err);
                } catch (_) {
                    localAbort.abort();
                }
                showBootstrapRecovery(err, label);
            }, ms);
        },
        clear() {
            if (fallbackTimerId !== null) {
                window.clearTimeout(fallbackTimerId);
                fallbackTimerId = null;
            }
        },
    };
}

function armWasmBootSentinel(boot) {
    if (boot && typeof boot.armBootSentinel === 'function') {
        boot.armBootSentinel('wasm_init');
        return;
    }
    window.__mathExplorerShell?.armBootSentinel?.('wasm_init');
}

function handleBootstrapFailure(caught, state) {
    const unwrappedError = caught && caught.__startupAssetFailure ? caught.error : caught;
    const failedAssetPath = state.capturedStreamError
        ? WASM_PATH
        : (caught && caught.__startupAssetFailure && caught.assetPath) || state.currentAssetPath;
    const effectiveError = state.capturedStreamError || unwrappedError;

    if (
        !state.capturedStreamError &&
        isBootAborted(state.signal) &&
        (unwrappedError === (state.signal && state.signal.reason) ||
            (unwrappedError && unwrappedError.name === 'AbortError'))
    ) {
        return;
    }
    if (!window.__mathExplorerBoot && isBootAborted(state.signal)) {
        return;
    }
    if (state.localAbort && !state.localAbort.signal.aborted) {
        try {
            state.localAbort.abort(effectiveError);
        } catch (_) {
            state.localAbort.abort();
        }
    }

    console.error('Failed to bootstrap Math Explorer WebAssembly bundle:', effectiveError);

    const activeBoot = window.__mathExplorerBoot;
    const enrichedDetail = enrichAssetError(effectiveError, failedAssetPath);
    if (
        activeBoot &&
        typeof activeBoot.showError === 'function' &&
        typeof activeBoot.classifyError === 'function'
    ) {
        const category = activeBoot.classifyError(effectiveError, failedAssetPath);
        activeBoot.showError(category, enrichedDetail);
        if (lookupResourceHttpStatus(failedAssetPath) === 0) {
            window.setTimeout(() => {
                const lateDetail = enrichAssetError(effectiveError, failedAssetPath);
                if (lateDetail !== enrichedDetail) {
                    activeBoot.showError('network', lateDetail);
                }
            }, 0);
        }
    } else {
        showBootstrapRecovery(effectiveError, failedAssetPath);
    }
}

async function loadBootstrapArtifacts(hooksProxy, signal, recordStreamError) {
    let hooks = null;
    const initializerTask = attachAssetPath(
        import(INITIALIZER_PATH).then((initializerModule) => {
            if (!hooksProxy.isCancelled() && !isBootAborted(signal)) {
                const createInitializer = initializerModule?.default;
                hooks = typeof createInitializer === 'function' ? createInitializer() : null;
                hooks?.onStart?.();
                hooksProxy.attach(hooks);
            }
            return initializerModule;
        }),
        INITIALIZER_PATH,
    );
    const bindingsTask = attachAssetPath(import(MODULE_PATH), MODULE_PATH);
    const wasmResponseTask = attachAssetPath(
        fetchWasmWithProgress(WASM_PATH, hooksProxy, signal, recordStreamError),
        WASM_PATH,
    );
    const [, bindings, wasmResponse] = await Promise.all([
        initializerTask,
        bindingsTask,
        wasmResponseTask,
    ]);
    return { hooks, bindings, wasmResponse };
}

async function bootstrap() {
    markBootInitialized();
    bindFallbackReloadButton();
    bindFallbackResetButton();

    const boot = window.__mathExplorerBoot;
    const localAbort =
        !boot && typeof AbortController !== 'undefined' ? new AbortController() : null;
    const signal =
        (boot && typeof boot.getAbortSignal === 'function' && boot.getAbortSignal()) ||
        (localAbort ? localAbort.signal : undefined);

    if (isBootAborted(signal)) {
        return;
    }

    const fallbackWatchdog = createFallbackWatchdog(boot, localAbort);
    const stallTimeoutMs = resolveFallbackTimeout('stall_timeout_ms', FALLBACK_STALL_TIMEOUT_MS);
    const compileTimeoutMs = resolveFallbackTimeout('compile_timeout_ms', FALLBACK_COMPILE_TIMEOUT_MS);

    let activeHooks = null;
    let currentAssetPath = WASM_PATH;
    let capturedStreamError = null;
    const recordStreamError = (streamErr) => {
        if (streamErr && !capturedStreamError) {
            capturedStreamError = streamErr;
        }
    };
    const hooksProxy = createStartupProgressProxy(boot, (progress) => {
        const targetMs = progress.total > 0 && progress.current >= progress.total ? compileTimeoutMs : stallTimeoutMs;
        const label = targetMs === compileTimeoutMs ? 'Compiling WebAssembly module' : WASM_PATH;
        fallbackWatchdog.arm(targetMs, label);
    });

    try {
        boot?.enterPhase?.('transfer', `Downloading ${assetBaseName(WASM_PATH)}`);
        fallbackWatchdog.arm(stallTimeoutMs, WASM_PATH);

        const loaded = await loadBootstrapArtifacts(hooksProxy, signal, recordStreamError);
        activeHooks = loaded.hooks;
        if (capturedStreamError) {
            throw capturedStreamError;
        }
        if (isBootAborted(signal)) {
            fallbackWatchdog.clear();
            return;
        }

        currentAssetPath = MODULE_PATH;
        const init = loaded.bindings?.default;
        if (typeof init !== 'function') {
            throw new Error('WebAssembly module initializer export is missing.');
        }

        currentAssetPath = WASM_PATH;
        if (hooksProxy.isTransferComplete()) {
            fallbackWatchdog.arm(compileTimeoutMs, 'Compiling WebAssembly module');
        }

        armWasmBootSentinel(boot);
        const wasm = await init({ module_or_path: loaded.wasmResponse });
        fallbackWatchdog.clear();

        if (isBootAborted(signal)) {
            try {
                delete window.wasmBindings;
            } catch (_) {
                window.wasmBindings = undefined;
            }
            return;
        }

        activeHooks?.onComplete?.();
        activeHooks?.onSuccess?.(wasm);
        if (!isBootAborted(signal)) {
            window.wasmBindings = loaded.bindings;
            window.dispatchEvent(new CustomEvent('TrunkApplicationStarted', { detail: { wasm } }));
        }
    } catch (caught) {
        fallbackWatchdog.clear();
        hooksProxy.cancelPendingAnnouncements();
        activeHooks?.cancelPendingAnnouncements?.();
        handleBootstrapFailure(caught, { signal, localAbort, currentAssetPath, capturedStreamError });
    }
}

markBootInitialized();

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        void bootstrap();
    }, { once: true });
} else {
    void bootstrap();
}
