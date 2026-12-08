// DOM recovery action bindings, twin-slot ARIA announcer, error-card renderer, canvas
// inertness management, and post-boot WebGL context restoration overlay controller.
'use strict';
{
    const DEFAULT_WEBGL_RESTORE_TIMEOUT_MS = 8000;

    // Start pre-boot twin-slot toggles at slot 1 so slot 0 starts empty when Rust takes over.
    let politeSlotToggle = 1;
    let assertiveSlotToggle = 1;
    let webglRestoreTimerId = null;
    let webglContextLostOccurred = false;
    let webglRecoveryHandlers = null;
    let controllerDeps = null;

    function announceImmediate(message, priority) {
        const lower = String(priority).toLowerCase();
        const isAssertive = lower === 'assertive' || lower === 'alert';
        const containerId = isAssertive ? 'aria-live-assertive' : 'aria-live-polite';
        const slot0 = document.getElementById(containerId + '-slot-0');
        const slot1 = document.getElementById(containerId + '-slot-1');
        let slotIdx = isAssertive ? assertiveSlotToggle : politeSlotToggle;
        if (slot0 && slot1) {
            const slot0Busy = Boolean(slot0.textContent && slot0.textContent.length > 0);
            const slot1Busy = Boolean(slot1.textContent && slot1.textContent.length > 0);
            if (slot0Busy && !slot1Busy) {
                slotIdx = 1;
            } else if (slot1Busy && !slot0Busy) {
                slotIdx = 0;
            }
        }
        if (isAssertive) {
            assertiveSlotToggle = 1 - slotIdx;
        } else {
            politeSlotToggle = 1 - slotIdx;
        }
        const activeSlot = slotIdx === 0 ? slot0 : slot1;
        const siblingSlot = slotIdx === 0 ? slot1 : slot0;
        if (siblingSlot) {
            siblingSlot.textContent = '';
        }
        if (activeSlot) {
            activeSlot.textContent = String(message);
        }
    }

    function toggleElementInert(el, isInert) {
        if (!el) {
            return;
        }
        if (isInert) {
            el.inert = true;
            el.setAttribute('inert', '');
            el.setAttribute('aria-hidden', 'true');
        } else {
            el.inert = false;
            el.removeAttribute('inert');
            el.removeAttribute('aria-hidden');
        }
    }

    function setCanvasInertForRecovery(canvas, isInert) {
        const host =
            (canvas && canvas.parentElement && canvas.parentElement.id === 'canvas_host'
                ? canvas.parentElement
                : null) ||
            (typeof document !== 'undefined' && typeof document.getElementById === 'function'
                ? document.getElementById('canvas_host')
                : null);
        if (!canvas && !host) {
            return;
        }
        toggleElementInert(canvas, isInert);
        toggleElementInert(host, isInert);
        const shadowRoot = host && host.shadowRoot ? host.shadowRoot : null;
        const treeRoot =
            shadowRoot && typeof shadowRoot.getElementById === 'function'
                ? shadowRoot.getElementById('a11y_tree_root')
                : null;
        toggleElementInert(treeRoot, isInert);
        if (isInert) {
            if (canvas && document.activeElement === canvas && typeof canvas.blur === 'function') {
                canvas.blur();
            }
            if (
                shadowRoot &&
                shadowRoot.activeElement &&
                typeof shadowRoot.activeElement.blur === 'function'
            ) {
                shadowRoot.activeElement.blur();
            }
            if (host && document.activeElement === host && typeof host.blur === 'function') {
                host.blur();
            }
        }
    }

    function bindReloadElement(button, onBeforeReload) {
        if (button && !button.dataset.reloadBound) {
            button.dataset.reloadBound = 'true';
            button.addEventListener('click', function (event) {
                if (event && typeof event.preventDefault === 'function') {
                    event.preventDefault();
                }
                if (typeof onBeforeReload === 'function') {
                    onBeforeReload();
                }
                window.location.reload();
            });
        }
        return button;
    }

    function bindReloadButton(onBeforeReload) {
        const reloadButton =
            document.getElementById('webgl_reload_button') ||
            document.querySelector('.reload-btn');
        bindReloadElement(reloadButton, onBeforeReload);
        bindReloadElement(document.getElementById('webgl_recovery_reload_button'), onBeforeReload);
        return reloadButton;
    }

    function bindResetWorkspaceButton(onReset) {
        const btn = document.getElementById('reset_workspace_button');
        if (btn && !btn.dataset.resetBound) {
            btn.dataset.resetBound = 'true';
            btn.addEventListener('click', function (event) {
                if (event && typeof event.preventDefault === 'function') {
                    event.preventDefault();
                }
                if (typeof onReset === 'function') {
                    onReset();
                }
            });
        }
        return btn;
    }

    function bindDownloadButtonById(buttonId, onDownload) {
        const btn = document.getElementById(buttonId);
        if (btn && !btn.dataset.downloadBound) {
            btn.dataset.downloadBound = 'true';
            btn.addEventListener('click', function (event) {
                if (event && typeof event.preventDefault === 'function') {
                    event.preventDefault();
                }
                if (typeof onDownload === 'function') {
                    onDownload();
                }
            });
        }
        return btn;
    }

    function bindDownloadWorkspaceButton(onDownload) {
        const downloadButton = bindDownloadButtonById('download_workspace_button', onDownload);
        bindDownloadButtonById('webgl_recovery_download_button', onDownload);
        return downloadButton;
    }

    function syncDownloadWorkspaceButton(hasPayload, storageWriteBlocked) {
        const blockedValue = storageWriteBlocked ? 'true' : 'false';
        const ids = ['download_workspace_button', 'webgl_recovery_download_button'];
        let primaryBtn = null;
        for (let i = 0; i < ids.length; i += 1) {
            const btn = document.getElementById(ids[i]);
            if (btn) {
                btn.hidden = !hasPayload;
                btn.setAttribute('data-storage-blocked', blockedValue);
                if (i === 0) {
                    primaryBtn = btn;
                }
            }
        }
        return primaryBtn;
    }

    function hideSurfacesBeforeErrorCard() {
        const loading = document.getElementById('loading_indicator');
        if (loading) {
            loading.setAttribute('aria-busy', 'false');
            loading.hidden = true;
            loading.style.display = 'none';
        }
        const recoveryOverlay = document.getElementById('webgl_recovery_overlay');
        if (recoveryOverlay) {
            recoveryOverlay.setAttribute('aria-busy', 'false');
            recoveryOverlay.hidden = true;
            recoveryOverlay.style.display = 'none';
        }
        const safeBanner = document.getElementById('safe_mode_banner');
        if (safeBanner) {
            safeBanner.hidden = true;
        }
        const canvas = document.getElementById('the_canvas_id');
        if (canvas) {
            setCanvasInertForRecovery(canvas, true);
            canvas.style.display = 'none';
        }
    }

    function renderErrorBoundaryDom(resolvedCategory, cfg, detailText, storageBlocked) {
        hideSurfacesBeforeErrorCard();
        const errorContainer = document.getElementById('error_container');
        if (errorContainer) {
            errorContainer.setAttribute('role', 'region');
            errorContainer.removeAttribute('aria-live');
            errorContainer.setAttribute('data-error-category', resolvedCategory);
            errorContainer.setAttribute('data-error-active', 'true');
            errorContainer.setAttribute('data-storage-blocked', storageBlocked ? 'true' : 'false');
            errorContainer.style.display = 'flex';
        }
        const titleEl = document.getElementById('error_title');
        if (titleEl) {
            titleEl.textContent = cfg.title;
        }
        const msgEl = document.getElementById('error_message');
        if (msgEl) {
            msgEl.textContent = cfg.message;
        }
        if (resolvedCategory !== 'webgl') {
            const headingEl = document.getElementById('error_recovery_heading');
            if (headingEl) {
                headingEl.textContent = cfg.heading;
            }
            const listEl = document.getElementById('error_recovery_list');
            if (listEl) {
                while (listEl.firstChild) {
                    listEl.removeChild(listEl.firstChild);
                }
                for (let i = 0; i < cfg.steps.length; i += 1) {
                    const li = document.createElement('li');
                    li.textContent = cfg.steps[i];
                    listEl.appendChild(li);
                }
            }
        }
        const detailsEl = document.getElementById('error_details');
        if (detailsEl) {
            detailsEl.textContent = detailText || '';
            detailsEl.style.display = detailText ? 'block' : 'none';
        }
    }

    function focusActiveRecoveryOverlayControl(storageWriteBlocked) {
        const downloadBtn = document.getElementById('webgl_recovery_download_button');
        const reloadBtn = document.getElementById('webgl_recovery_reload_button');
        const preferred =
            storageWriteBlocked && downloadBtn && !downloadBtn.hidden
                ? downloadBtn
                : reloadBtn && !reloadBtn.hidden
                  ? reloadBtn
                  : downloadBtn && !downloadBtn.hidden
                    ? downloadBtn
                    : null;
        if (preferred && typeof preferred.focus === 'function') {
            preferred.focus();
        }
    }

    function resolveWebglRestoreTimeoutMs() {
        return controllerDeps.resolveTimeoutParam(
            '__MATH_EXPLORER_WEBGL_RESTORE_TIMEOUT_MS',
            'webgl_restore_timeout_ms',
            DEFAULT_WEBGL_RESTORE_TIMEOUT_MS,
            50,
        );
    }

    function clearWebglRestoreTimer() {
        if (webglRestoreTimerId !== null) {
            window.clearTimeout(webglRestoreTimerId);
            webglRestoreTimerId = null;
        }
    }

    function showWebglRecoveryOverlay() {
        controllerDeps.runWhenDomReady(function () {
            const canvas = document.getElementById('the_canvas_id');
            setCanvasInertForRecovery(canvas, true);
            controllerDeps.bindActionButtons();
            controllerDeps.syncDownloadButton();
            const overlay = document.getElementById('webgl_recovery_overlay');
            if (overlay) {
                overlay.hidden = false;
                overlay.setAttribute('aria-busy', 'true');
                overlay.style.display = 'flex';
            }
            focusActiveRecoveryOverlayControl(controllerDeps.isStorageWriteBlocked());
        });
    }

    function hideWebglRecoveryOverlay() {
        controllerDeps.runWhenDomReady(function () {
            const overlay = document.getElementById('webgl_recovery_overlay');
            if (overlay) {
                overlay.setAttribute('aria-busy', 'false');
                overlay.hidden = true;
                overlay.style.display = 'none';
            }
        });
    }

    function beginWebglContextRecovery(options) {
        if (controllerDeps.isUnloading() || controllerDeps.isBootFailed()) {
            return resolveWebglRestoreTimeoutMs();
        }
        webglContextLostOccurred = true;
        const opts = options && typeof options === 'object' ? options : {};
        if (
            typeof opts.envelopeJson === 'string' ||
            typeof opts.storageBlocked === 'boolean' ||
            opts.filename
        ) {
            controllerDeps.setSavedWorkspaceEnvelope(
                opts.envelopeJson || '',
                opts.filename || controllerDeps.defaultFilename,
                Boolean(opts.storageBlocked),
            );
        }
        clearWebglRestoreTimer();
        showWebglRecoveryOverlay();
        controllerDeps.announce(
            opts.statusMessage ||
                'WebGL graphics context lost. Attempting automatic restoration; your workspace is preserved.',
            'polite',
        );
        const timeoutMs = resolveWebglRestoreTimeoutMs();
        webglRestoreTimerId = window.setTimeout(function () {
            webglRestoreTimerId = null;
            if (controllerDeps.isUnloading()) {
                return;
            }
            const detail = 'WebGL context restoration timed out after ' + timeoutMs + ' ms.';
            if (webglRecoveryHandlers && typeof webglRecoveryHandlers.onTimeout === 'function') {
                webglRecoveryHandlers.onTimeout(detail);
            } else {
                failWebglContextRecovery(detail);
            }
        }, timeoutMs);
        return timeoutMs;
    }

    function completeWebglContextRecovery(statusMessage) {
        clearWebglRestoreTimer();
        hideWebglRecoveryOverlay();
        controllerDeps.runWhenDomReady(function () {
            const canvas = document.getElementById('the_canvas_id');
            if (canvas) {
                setCanvasInertForRecovery(canvas, false);
                canvas.style.display = '';
                if (typeof canvas.focus === 'function') {
                    canvas.focus();
                }
            }
        });
        controllerDeps.announce(
            statusMessage || 'WebGL graphics context restored. Simulation workspace resumed.',
            'polite',
        );
    }

    function failWebglContextRecovery(details) {
        webglContextLostOccurred = true;
        clearWebglRestoreTimer();
        hideWebglRecoveryOverlay();
        controllerDeps.showError(
            'webgl',
            details || 'WebGL context was lost and could not be restored automatically.',
        );
    }

    function bindCanvasContextGuard() {
        const canvas = document.getElementById('the_canvas_id');
        if (!canvas || canvas.dataset.webglGuardBound) {
            return;
        }
        canvas.dataset.webglGuardBound = 'true';
        canvas.addEventListener('webglcontextlost', function (event) {
            if (event && typeof event.preventDefault === 'function') {
                event.preventDefault();
            }
            if (!controllerDeps.isUnloading() && !controllerDeps.isBootFailed() && !webglRecoveryHandlers && controllerDeps.isBootCompleted()) {
                beginWebglContextRecovery({});
            }
        });
        canvas.addEventListener('webglcontextrestored', function () {
            if (!controllerDeps.isUnloading() && !controllerDeps.isBootFailed() && !webglRecoveryHandlers && controllerDeps.isBootCompleted()) {
                completeWebglContextRecovery();
            }
        });
    }

    function configureWebglRecoveryController(deps) {
        controllerDeps = deps;
        return {
            resolveWebglRestoreTimeoutMs: resolveWebglRestoreTimeoutMs,
            clearWebglRestoreTimer: clearWebglRestoreTimer,
            beginWebglContextRecovery: beginWebglContextRecovery,
            completeWebglContextRecovery: completeWebglContextRecovery,
            failWebglContextRecovery: failWebglContextRecovery,
            bindCanvasContextGuard: bindCanvasContextGuard,
            registerHandlers: function (handlers) {
                webglRecoveryHandlers = handlers && typeof handlers === 'object' ? handlers : null;
            },
            getHandlers: function () {
                return webglRecoveryHandlers;
            },
            hasContextLostOccurred: function () {
                return webglContextLostOccurred;
            },
        };
    }

    window.__mathExplorerRecoveryUi = {
        announceImmediate: announceImmediate,
        setCanvasInertForRecovery: setCanvasInertForRecovery,
        bindReloadButton: bindReloadButton,
        bindResetWorkspaceButton: bindResetWorkspaceButton,
        bindDownloadWorkspaceButton: bindDownloadWorkspaceButton,
        syncDownloadWorkspaceButton: syncDownloadWorkspaceButton,
        renderErrorBoundaryDom: renderErrorBoundaryDom,
        configureWebglRecoveryController: configureWebglRecoveryController,
    };
}
