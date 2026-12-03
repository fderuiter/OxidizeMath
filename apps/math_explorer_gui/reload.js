// Pre-boot and post-boot error boundary coordinator, split stall/compile watchdog,
// Rust panic summary collector, and persistent global error/rejection listeners.
'use strict';
{
    const DEFAULT_STALL_TIMEOUT_MS = 12000;
    const DEFAULT_COMPILE_TIMEOUT_MS = 45000;

    const shell = window.__mathExplorerShell;
    const errors = window.__mathExplorerErrors;
    const recoveryUi = window.__mathExplorerRecoveryUi;

    let bootFailed = false;
    let errorBoundaryActive = false;
    let bootCompleted = false;
    let firstFrameRendered = false;
    let isUnloading = false;
    let stallTimerId = null;
    let savedWorkspaceEnvelope = '';
    let savedWorkspaceFilename = shell.DEFAULT_RECOVERY_FILENAME;
    let storageWriteBlocked = false;
    let currentPhase = 'transfer';
    let lastStageLabel = 'Initializing startup scripts';
    let lastFatalPanic = null;
    let pendingActions = [];
    const bootAbortController =
        typeof AbortController !== 'undefined' ? new AbortController() : null;

    shell.markBootManaged();
    shell.checkAndQuarantineAbortedBoot();
    shell.syncShellThemeFromStorage();

    function runWhenDomReady(fn) {
        if (document.readyState === 'loading') {
            pendingActions.push(fn);
        } else {
            fn();
        }
    }

    function announce(message, priority) {
        if (!message) {
            return;
        }
        runWhenDomReady(function () {
            recoveryUi.announceImmediate(message, priority);
        });
    }

    function isBootFailed() {
        const root = document.documentElement;
        return (
            bootFailed ||
            Boolean(root && root.getAttribute('data-boot-failed') === 'true') ||
            Boolean(bootAbortController && bootAbortController.signal && bootAbortController.signal.aborted)
        );
    }

    function isBootPending() {
        if (isBootFailed() || bootCompleted) {
            return false;
        }
        if (document.readyState === 'loading') {
            return true;
        }
        const loading = document.getElementById('loading_indicator');
        if (!loading || loading.hidden || loading.style.display === 'none') {
            return false;
        }
        return loading.getAttribute('aria-busy') !== 'false';
    }

    function clearWatchdog() {
        if (stallTimerId !== null) {
            window.clearTimeout(stallTimerId);
            stallTimerId = null;
        }
    }

    function abortBoot(reason) {
        if (bootAbortController && !bootAbortController.signal.aborted) {
            try {
                bootAbortController.abort(reason || 'Startup aborted');
            } catch (_err) {
                bootAbortController.abort();
            }
        }
    }

    function syncDownloadButton() {
        const stored = shell.resolveStoredWorkspace(savedWorkspaceEnvelope);
        return recoveryUi.syncDownloadWorkspaceButton(stored.payload.length > 0, storageWriteBlocked);
    }

    function downloadSavedWorkspace() {
        const stored = shell.resolveStoredWorkspace(savedWorkspaceEnvelope);
        return shell.triggerBlobDownload(stored.payload, savedWorkspaceFilename, announce);
    }

    function bindActionButtons() {
        const reloadBtn = recoveryUi.bindReloadButton(function () {
            webglController.clearWebglRestoreTimer();
        });
        recoveryUi.bindDownloadWorkspaceButton(downloadSavedWorkspace);
        recoveryUi.bindResetWorkspaceButton(function () {
            shell.resetWorkspaceAndReload(function () {
                webglController.clearWebglRestoreTimer();
            });
        });
        return reloadBtn;
    }

    function setSavedWorkspaceEnvelope(envelopeJson, filename, storageBlocked) {
        if (typeof envelopeJson === 'string' && envelopeJson.length > 0) {
            savedWorkspaceEnvelope = envelopeJson;
        }
        if (filename) {
            savedWorkspaceFilename = shell.sanitizeRecoveryFilename(filename);
        }
        storageWriteBlocked = Boolean(storageBlocked);
        runWhenDomReady(function () {
            bindActionButtons();
            syncDownloadButton();
        });
    }

    const webglController = recoveryUi.configureWebglRecoveryController({
        defaultFilename: shell.DEFAULT_RECOVERY_FILENAME,
        resolveTimeoutParam: errors.resolveTimeoutParam,
        runWhenDomReady: runWhenDomReady,
        bindActionButtons: bindActionButtons,
        syncDownloadButton: syncDownloadButton,
        setSavedWorkspaceEnvelope: setSavedWorkspaceEnvelope,
        announce: announce,
        showError: function (cat, det) {
            showError(cat, det);
        },
        isUnloading: function () {
            return isUnloading;
        },
        isBootFailed: isBootFailed,
        isBootCompleted: function () {
            return bootCompleted;
        },
        isStorageWriteBlocked: function () {
            return storageWriteBlocked;
        },
    });

    function recordFatalPanic(message, location, summary) {
        if (lastFatalPanic !== null) {
            return;
        }
        const msg = typeof message === 'string' && message.length > 0 ? message : 'Rust panic';
        const loc = typeof location === 'string' ? location : '';
        const text =
            typeof summary === 'string' && summary.length > 0
                ? summary
                : loc
                  ? 'Rust panic at ' + loc + ': ' + msg
                  : 'Rust panic: ' + msg;
        lastFatalPanic = { message: msg, location: loc, summary: text };
    }

    function collectRuntimeDiagnosticDetails(baseText) {
        const parts = [];
        if (lastFatalPanic && lastFatalPanic.summary) {
            parts.push(lastFatalPanic.summary);
        }
        const handlers = webglController.getHandlers();
        if (handlers && typeof handlers.inspectPanicSummary === 'function') {
            try {
                const runnerSummary = handlers.inspectPanicSummary();
                if (typeof runnerSummary === 'string' && runnerSummary.trim().length > 0) {
                    if (parts.join('\n').indexOf(runnerSummary.trim()) === -1) {
                        parts.push(runnerSummary.trim());
                    }
                }
            } catch (_err) {
                // WebRunner borrow or WASM instance may already be poisoned
            }
        }
        if (baseText && parts.join('\n').indexOf(baseText) === -1) {
            parts.push(baseText);
        }
        return parts.join('\n');
    }

    function teardownRunnerAfterRuntimeCrash() {
        const handlers = webglController.getHandlers();
        if (handlers && typeof handlers.onRuntimeFailure === 'function') {
            try {
                handlers.onRuntimeFailure();
            } catch (_err) {
                // Ignore secondary trap during best-effort runner.destroy()
            }
        }
    }

    function showError(category, details) {
        if (isUnloading) {
            return;
        }
        const resolvedCategory = Object.prototype.hasOwnProperty.call(errors.ERROR_CATEGORIES, category)
            ? category
            : 'network';
        if (errorBoundaryActive || (!bootCompleted && !webglController.hasContextLostOccurred() && isBootFailed())) {
            runWhenDomReady(function () {
                errors.mergeDuplicateHttpErrorDetails(details);
            });
            return;
        }
        errorBoundaryActive = true;
        bootFailed = true;
        clearWatchdog();
        webglController.clearWebglRestoreTimer();
        const rawDetail = errors.formatReason(details);
        const detailText =
            resolvedCategory === 'runtime' || lastFatalPanic !== null
                ? collectRuntimeDiagnosticDetails(rawDetail)
                : rawDetail;
        abortBoot(detailText || resolvedCategory);
        if (resolvedCategory === 'runtime') {
            teardownRunnerAfterRuntimeCrash();
        } else {
            shell.clearBootSentinel();
        }
        if (!bootCompleted) {
            try {
                delete window.wasmBindings;
            } catch (_err) {
                window.wasmBindings = undefined;
            }
        }
        const root = document.documentElement;
        if (root) {
            root.setAttribute('data-boot-initialized', 'true');
            root.setAttribute('data-boot-failed', 'true');
        }
        const cfg = errors.selectCategoryConfig(resolvedCategory, detailText, {
            currentPhase: currentPhase,
            bootCompleted: bootCompleted,
            webglContextLostOccurred: webglController.hasContextLostOccurred(),
            storageWriteBlocked: storageWriteBlocked,
        });
        runWhenDomReady(function () {
            recoveryUi.renderErrorBoundaryDom(resolvedCategory, cfg, detailText, storageWriteBlocked);
            const reloadBtn = bindActionButtons();
            syncDownloadButton();
            announce(cfg.alert, 'assertive');
            if (reloadBtn && typeof reloadBtn.focus === 'function') {
                reloadBtn.focus();
            }
        });
    }

    function classifyWithBootContext(reason, resourceUrl) {
        return errors.classifyError(reason, resourceUrl, {
            bootCompleted: bootCompleted,
            sentinelArmed: shell.isSentinelArmed() || shell.hasPersistedBootSentinel(),
            hasFatalPanic: lastFatalPanic !== null,
        });
    }

    function handleFailure(reason, resourceUrl) {
        const enriched = errors.enrichFailureReason(reason, resourceUrl);
        showError(classifyWithBootContext(enriched, resourceUrl), enriched);
    }

    function armWatchdog() {
        if (bootFailed || bootCompleted || isUnloading) {
            clearWatchdog();
            return;
        }
        clearWatchdog();
        const isCompile = currentPhase === 'compile';
        const timeoutMs = isCompile
            ? errors.resolveTimeoutParam('__MATH_EXPLORER_COMPILE_TIMEOUT_MS', 'compile_timeout_ms', DEFAULT_COMPILE_TIMEOUT_MS, 100)
            : errors.resolveTimeoutParam('__MATH_EXPLORER_STALL_TIMEOUT_MS', 'stall_timeout_ms', DEFAULT_STALL_TIMEOUT_MS, 100);
        stallTimerId = window.setTimeout(function () {
            stallTimerId = null;
            if (!isBootPending() || isUnloading) {
                return;
            }
            const detail = isCompile
                ? 'WebAssembly compilation or graphics initialization timed out after ' + timeoutMs + ' ms (' + lastStageLabel + ').'
                : 'Startup stalled for ' + timeoutMs + ' ms without progress (' + lastStageLabel + ').';
            showError('timeout', detail);
        }, timeoutMs);
    }

    function enterPhase(phase, stageLabel) {
        if (phase === 'complete') {
            markBootComplete();
            return;
        }
        if (bootCompleted || bootFailed) {
            clearWatchdog();
            return;
        }
        if (!document.getElementById('loading_indicator') && document.readyState !== 'loading') {
            markBootComplete();
            return;
        }
        if (stageLabel) {
            lastStageLabel = String(stageLabel);
        }
        currentPhase = phase === 'compile' ? 'compile' : 'transfer';
        armWatchdog();
    }

    function markBootComplete() {
        if (bootFailed) {
            return;
        }
        bootCompleted = true;
        currentPhase = 'complete';
        clearWatchdog();
        shell.markBootManaged();
        shell.registerAppShellServiceWorker();
        runWhenDomReady(function () {
            shell.syncSafeModeBanner(announce, true);
        });
    }

    function markFirstFrameRendered() {
        if (bootFailed) {
            return;
        }
        firstFrameRendered = true;
        shell.clearBootSentinel();
        const root = document.documentElement;
        if (root) {
            root.setAttribute('data-first-frame-rendered', 'true');
        }
        runWhenDomReady(function () {
            shell.syncSafeModeBanner(announce, false);
        });
    }

    function scanStartupResourceErrors() {
        if (!isBootPending() || isUnloading) {
            return false;
        }
        const failed = errors.findFailedStartupResource();
        if (!failed) {
            return false;
        }
        showError('network', 'Failed to load required startup asset: ' + failed.name + ' (HTTP ' + failed.status + ')');
        return true;
    }

    function attachDomBindings() {
        shell.markBootManaged();
        bindActionButtons();
        webglController.bindCanvasContextGuard();
        const queued = pendingActions.slice();
        pendingActions = [];
        for (let i = 0; i < queued.length; i += 1) {
            queued[i]();
        }
        scanStartupResourceErrors();
        if (typeof MutationObserver !== 'undefined' && document.body) {
            const observer = new MutationObserver(function () {
                if (!document.getElementById('loading_indicator')) {
                    if (!isBootFailed()) {
                        markBootComplete();
                    } else {
                        bootFailed = true;
                        clearWatchdog();
                    }
                    observer.disconnect();
                }
            });
            observer.observe(document.body, { childList: true });
        }
    }

    function handleCaptureWindowError(event) {
        if (isUnloading) {
            return;
        }
        const target = event && event.target;
        if (target && target !== window && target.tagName) {
            if (!isBootPending()) {
                return;
            }
            const tag = String(target.tagName).toUpperCase();
            const rel = String(target.rel || '').toLowerCase();
            if (tag === 'SCRIPT' || (tag === 'LINK' && (rel === 'modulepreload' || rel === 'preload'))) {
                const assetUrl = target.src || target.href || 'startup resource';
                const statusCode = errors.getFailedResourceStatus(assetUrl);
                const suffix = statusCode >= 400 ? ' (HTTP ' + statusCode + ')' : '';
                showError('network', 'Failed to load required startup asset: ' + assetUrl + suffix);
                if (statusCode < 400) {
                    window.setTimeout(function () {
                        const lateStatus = errors.getFailedResourceStatus(assetUrl);
                        if (lateStatus >= 400) {
                            showError('network', 'Failed to load required startup asset: ' + assetUrl + ' (HTTP ' + lateStatus + ')');
                        }
                    }, 0);
                }
            }
            return;
        }
        const reason = (event && (event.error || event.message)) || 'Unexpected runtime error';
        if (!errors.isBenignRuntimeNoise(reason)) {
            handleFailure(reason);
        }
    }

    window.addEventListener('beforeunload', function () {
        isUnloading = true;
        clearWatchdog();
        webglController.clearWebglRestoreTimer();
    });

    window.addEventListener('error', handleCaptureWindowError, true);

    window.addEventListener('unhandledrejection', function (event) {
        if (isUnloading) {
            return;
        }
        const reason = (event && event.reason) || 'Unhandled promise rejection';
        if (errors.isBenignRuntimeNoise(reason) || (errorBoundaryActive && reason && reason.name === 'AbortError')) {
            return;
        }
        handleFailure(reason);
    });

    window.addEventListener('securitypolicyviolation', function (event) {
        if (!isBootPending() || isUnloading) {
            return;
        }
        const directive = (event && event.violatedDirective) || 'Content-Security-Policy';
        const blocked = (event && event.blockedURI) || 'inline';
        showError('compile', 'Content Security Policy blocked ' + blocked + ' (' + directive + ').');
    });

    window.__mathExplorerBoot = {
        announce: announce,
        recordProgress: function (stageLabel) {
            if (stageLabel) {
                lastStageLabel = String(stageLabel);
            }
            armWatchdog();
        },
        enterPhase: enterPhase,
        getPhase: function () {
            return currentPhase;
        },
        armBootSentinel: shell.armBootSentinel,
        clearBootSentinel: shell.clearBootSentinel,
        markBootComplete: markBootComplete,
        markFirstFrameRendered: markFirstFrameRendered,
        hasRenderedFirstFrame: function () {
            return firstFrameRendered;
        },
        recordFatalPanic: recordFatalPanic,
        isBootFailed: isBootFailed,
        abortController: bootAbortController,
        getAbortSignal: function () {
            return bootAbortController ? bootAbortController.signal : undefined;
        },
        abortBoot: abortBoot,
        findFailedStartupResource: errors.findFailedStartupResource,
        classifyError: classifyWithBootContext,
        showError: showError,
        handleFailure: handleFailure,
        clearWatchdog: clearWatchdog,
        syncShellThemeFromStorage: shell.syncShellThemeFromStorage,
        resetWorkspaceAndReload: shell.resetWorkspaceAndReload,
        getWebglRestoreTimeoutMs: webglController.resolveWebglRestoreTimeoutMs,
        setSavedWorkspaceEnvelope: setSavedWorkspaceEnvelope,
        downloadSavedWorkspace: downloadSavedWorkspace,
        beginWebglContextRecovery: webglController.beginWebglContextRecovery,
        completeWebglContextRecovery: webglController.completeWebglContextRecovery,
        failWebglContextRecovery: webglController.failWebglContextRecovery,
        registerWebglRecoveryHandlers: webglController.registerHandlers,
    };

    if (!scanStartupResourceErrors()) {
        enterPhase('transfer', 'Loading startup scripts');
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', attachDomBindings, { once: true });
    } else {
        attachDomBindings();
    }

    window.addEventListener('load', scanStartupResourceErrors, { once: true });
}
