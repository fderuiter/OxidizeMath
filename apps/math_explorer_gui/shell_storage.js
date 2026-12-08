// Pre-boot theme synchronization, boot-in-progress sentinel, automatic workspace quarantine,
// Safe Mode recovery banner, .mws export helpers, and app-shell Service Worker registration.
'use strict';
{
    const CONTRACT = (typeof window !== 'undefined' && window.__mathExplorerContract) || {};
    const SK = CONTRACT.storage_keys || {};
    const APP_STORAGE_KEY = SK.app || 'app';
    const BOOT_SENTINEL_KEY = SK.boot_sentinel || 'math_explorer_boot_sentinel';
    const QUARANTINE_APP_KEY = SK.quarantined_app || 'math_explorer_quarantined_app';
    const SAFE_MODE_KEY = SK.safe_mode || 'math_explorer_safe_mode';
    const DEFAULT_RECOVERY_FILENAME = SK.default_recovery_filename || 'math-explorer-recovery.mws';
    const DEFAULT_QUARANTINE_FILENAME =
        SK.default_quarantine_filename || 'math-explorer-quarantined-workspace.mws';
    const CT = CONTRACT.themes || {};
    const themeTok = (k, scheme, hex) => ({
        colorScheme: (CT[k] && CT[k].color_scheme) || scheme,
        themeColor: (CT[k] && CT[k].theme_color) || hex,
    });
    const SHELL_THEME_TOKENS = {
        dark: themeTok('dark', 'dark', '#121214'),
        light: themeTok('light', 'light', '#f8f8f8'),
        'high-contrast': themeTok('high_contrast', 'dark', '#000000'),
        'high-contrast-light': themeTok('high_contrast_light', 'light', '#ffffff'),
    };

    let swRegistered = false;
    let sentinelArmed = false;
    let activeSafeModeState = null;
    let safeModeAnnounced = false;

    function markBootManaged() {
        const root = document.documentElement;
        if (root && !root.hasAttribute('data-boot-initialized')) {
            root.setAttribute('data-boot-initialized', 'true');
        }
    }

    function normalizeSavedTheme(rawTheme) {
        if (typeof rawTheme !== 'string') return null;
        const n = rawTheme.trim().toLowerCase();
        if (n === 'dark' || n === 'light') return n;
        if (n === 'highcontrastlight' || n === 'high-contrast-light' || n === 'high_contrast_light') {
            return 'high-contrast-light';
        }
        if (n === 'highcontrast' || n === 'high-contrast' || n === 'high_contrast') {
            return 'high-contrast';
        }
        return null;
    }

    function parseStrictSavedTheme(raw) {
        const parsed = JSON.parse(raw.replace(/^\uFEFF/, ''));
        if (!parsed || typeof parsed !== 'object') {
            return null;
        }
        if (typeof parsed.schema_version === 'string') {
            const major = parseInt(parsed.schema_version.split('.')[0], 10);
            if (
                !Number.isFinite(major) ||
                major > 1 ||
                typeof parsed.app_version !== 'string' ||
                typeof parsed.timestamp !== 'string' ||
                !parsed.app_state ||
                typeof parsed.app_state !== 'object'
            ) {
                return null;
            }
            return normalizeSavedTheme(parsed.app_state.theme);
        }
        if (
            typeof parsed.selected_tab !== 'number' ||
            !parsed.tab_states ||
            typeof parsed.tab_states !== 'object'
        ) {
            return null;
        }
        return normalizeSavedTheme(parsed.theme);
    }

    function readSavedThemeFromStorage() {
        try {
            if (!window.localStorage) {
                return null;
            }
            const raw = window.localStorage.getItem(APP_STORAGE_KEY);
            if (!raw) {
                return null;
            }
            return parseStrictSavedTheme(raw);
        } catch (_err) {
            return null;
        }
    }

    function extractThemeForQuarantine(raw) {
        if (typeof raw === 'string' && raw.length > 0) {
            try {
                const strictTheme = parseStrictSavedTheme(raw);
                if (strictTheme) {
                    return strictTheme;
                }
            } catch (_err) {
                // Fall through to best-effort extraction on poisoned JSON
            }
            const match = raw.match(/"theme"\s*:\s*"([^"]+)"/i);
            if (match && match[1]) {
                const regexTheme = normalizeSavedTheme(match[1]);
                if (regexTheme) {
                    return regexTheme;
                }
            }
        }
        const root = document.documentElement;
        return normalizeSavedTheme(
            (root && (root.getAttribute('data-preserved-theme') || root.dataset.theme)) || null,
        );
    }

    function matchesMediaQuery(query) {
        try {
            return Boolean(typeof window.matchMedia === 'function' && window.matchMedia(query).matches);
        } catch (_err) { return false; }
    }

    const prefersReducedMotion = () => matchesMediaQuery('(prefers-reduced-motion: reduce)');

    function syncShellThemeFromStorage() {
        const root = document.documentElement;
        const preserved = root ? normalizeSavedTheme(root.getAttribute('data-preserved-theme')) : null;
        const savedTheme = readSavedThemeFromStorage() || preserved;
        const forcedColors = matchesMediaQuery('(forced-colors: active)');
        const prefersLight = matchesMediaQuery('(prefers-color-scheme: light)');
        if (root && root.dataset) { root.dataset.reducedMotion = prefersReducedMotion() ? 'true' : 'false'; }
        const tokens = savedTheme && SHELL_THEME_TOKENS[savedTheme];
        if (!tokens && !forcedColors) {
            return null;
        }
        if (root) {
            if (tokens) {
                root.dataset.theme = savedTheme;
            }
            if (root.style) {
                if (forcedColors && typeof root.style.removeProperty === 'function') {
                    root.style.removeProperty('color-scheme');
                } else if (tokens && typeof root.style.setProperty === 'function') {
                    root.style.setProperty('color-scheme', tokens.colorScheme);
                }
            }
        }
        const schemeMeta = document.querySelector('meta[name="color-scheme"]');
        if (schemeMeta && (forcedColors || tokens)) {
            schemeMeta.setAttribute('content', forcedColors ? 'dark light' : tokens.colorScheme);
        }
        const resolvedThemeColor = forcedColors
            ? prefersLight
                ? SHELL_THEME_TOKENS['high-contrast-light'].themeColor
                : SHELL_THEME_TOKENS['high-contrast'].themeColor
            : tokens.themeColor;
        const themeMetas = document.querySelectorAll('meta[name="theme-color"]');
        for (let i = 0; i < themeMetas.length; i += 1) {
            themeMetas[i].setAttribute('content', resolvedThemeColor);
        }
        return savedTheme;
    }

    function armBootSentinel(stage) {
        sentinelArmed = true;
        try {
            if (window.localStorage) {
                window.localStorage.setItem(
                    BOOT_SENTINEL_KEY,
                    JSON.stringify({ armedAt: Date.now(), stage: stage || 'wasm_init' }),
                );
            }
        } catch (_err) {
            // Ignore private-browsing or quota restrictions
        }
    }

    function clearBootSentinel() {
        sentinelArmed = false;
        try {
            if (window.localStorage) {
                window.localStorage.removeItem(BOOT_SENTINEL_KEY);
            }
        } catch (_err) {
            // Ignore restricted storage access
        }
    }

    function hasPersistedBootSentinel() {
        try {
            if (!window.localStorage) {
                return false;
            }
            const raw = window.localStorage.getItem(BOOT_SENTINEL_KEY);
            return typeof raw === 'string' && raw.length > 0;
        } catch (_err) {
            return false;
        }
    }

    function applySafeModeDomAttributes(state) {
        activeSafeModeState = state;
        const root = document.documentElement;
        if (!root || !state) {
            return;
        }
        root.setAttribute('data-safe-mode', 'true');
        if (state.preservedTheme) {
            root.setAttribute('data-preserved-theme', state.preservedTheme);
            root.dataset.theme = state.preservedTheme;
        }
    }

    function quarantineWorkspace(reason, persistForReload) {
        let rawApp = '';
        let existingQuarantine = '';
        try {
            if (window.localStorage) {
                rawApp = window.localStorage.getItem(APP_STORAGE_KEY) || '';
                existingQuarantine = window.localStorage.getItem(QUARANTINE_APP_KEY) || '';
            }
        } catch (_err) {
            rawApp = '';
        }
        const preservedTheme = extractThemeForQuarantine(rawApp || existingQuarantine);
        const hasFreshApp = rawApp.trim().length > 0;
        const hadWorkspace = hasFreshApp || existingQuarantine.trim().length > 0;
        const state = {
            reason: reason || 'aborted_boot',
            timestamp: new Date().toISOString(),
            preservedTheme: preservedTheme || null,
            hadWorkspace: hadWorkspace,
        };
        try {
            if (window.localStorage) {
                if (hasFreshApp) {
                    window.localStorage.setItem(QUARANTINE_APP_KEY, rawApp);
                }
                window.localStorage.removeItem(APP_STORAGE_KEY);
                window.localStorage.removeItem(BOOT_SENTINEL_KEY);
                if (persistForReload) {
                    window.localStorage.setItem(SAFE_MODE_KEY, JSON.stringify(state));
                } else {
                    window.localStorage.removeItem(SAFE_MODE_KEY);
                }
            }
        } catch (_err) {
            // Proceed with in-memory Safe Mode state even when storage writes fail
        }
        sentinelArmed = false;
        applySafeModeDomAttributes(state);
        return state;
    }

    function checkAndQuarantineAbortedBoot() {
        if (hasPersistedBootSentinel()) {
            return quarantineWorkspace('aborted_boot', false);
        }
        try {
            if (!window.localStorage) {
                return null;
            }
            const rawSafe = window.localStorage.getItem(SAFE_MODE_KEY);
            if (!rawSafe) {
                return null;
            }
            window.localStorage.removeItem(SAFE_MODE_KEY);
            const parsed = JSON.parse(rawSafe);
            const state = {
                reason: (parsed && parsed.reason) || 'manual_reset',
                timestamp: (parsed && parsed.timestamp) || new Date().toISOString(),
                preservedTheme: normalizeSavedTheme(parsed && parsed.preservedTheme),
                hadWorkspace: Boolean(parsed && parsed.hadWorkspace),
            };
            applySafeModeDomAttributes(state);
            return state;
        } catch (_err) {
            return null;
        }
    }

    function sanitizeRecoveryFilename(rawName) {
        if (typeof rawName !== 'string') {
            return DEFAULT_RECOVERY_FILENAME;
        }
        const leaf = rawName.trim().split(/[\\/]/).pop() || '';
        if (!leaf || leaf === '.' || leaf === '..') {
            return DEFAULT_RECOVERY_FILENAME;
        }
        return /\.(mws|json)$/i.test(leaf) ? leaf : leaf + '.mws';
    }

    function readQuarantinedWorkspace() {
        try {
            const raw = window.localStorage && window.localStorage.getItem(QUARANTINE_APP_KEY);
            return typeof raw === 'string' && raw.trim().length > 0 ? raw : '';
        } catch (_err) {
            return '';
        }
    }

    function resolveStoredWorkspace(inMemoryEnvelope) {
        if (typeof inMemoryEnvelope === 'string' && inMemoryEnvelope.length > 0) {
            return { payload: inMemoryEnvelope, isQuarantined: false };
        }
        try {
            if (!window.localStorage) {
                return { payload: '', isQuarantined: false };
            }
            const activeRaw = window.localStorage.getItem(APP_STORAGE_KEY);
            if (typeof activeRaw === 'string' && activeRaw.trim().length > 0) {
                return { payload: activeRaw, isQuarantined: false };
            }
            const quarantinedRaw = window.localStorage.getItem(QUARANTINE_APP_KEY);
            if (typeof quarantinedRaw === 'string' && quarantinedRaw.trim().length > 0) {
                return { payload: quarantinedRaw, isQuarantined: true };
            }
        } catch (_err) {
            // Ignore restricted localStorage access
        }
        return { payload: '', isQuarantined: false };
    }

    function triggerBlobDownload(payload, filename, announceFn) {
        if (!payload || typeof Blob === 'undefined' || !window.URL || !URL.createObjectURL) {
            return false;
        }
        const blob = new Blob([payload], { type: 'application/json' });
        const objectUrl = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = objectUrl;
        link.download = sanitizeRecoveryFilename(filename || DEFAULT_RECOVERY_FILENAME);
        link.rel = 'noopener';
        link.style.display = 'none';
        if (document.body) {
            document.body.appendChild(link);
        }
        link.click();
        if (link.parentNode) {
            link.parentNode.removeChild(link);
        }
        window.setTimeout(function () {
            URL.revokeObjectURL(objectUrl);
        }, 0);
        if (typeof announceFn === 'function') {
            announceFn('Downloaded saved workspace envelope ' + link.download + '.', 'polite');
        }
        return true;
    }

    function resetWorkspaceAndReload(beforeReloadFn) {
        quarantineWorkspace('manual_reset', true);
        if (typeof beforeReloadFn === 'function') {
            beforeReloadFn();
        }
        window.location.reload();
    }

    function dismissSafeModeBanner(discardQuarantine, announceFn) {
        const banner = document.getElementById('safe_mode_banner');
        if (banner) {
            banner.hidden = true;
            banner.setAttribute('hidden', '');
        }
        activeSafeModeState = null;
        if (discardQuarantine) {
            try {
                if (window.localStorage) {
                    window.localStorage.removeItem(QUARANTINE_APP_KEY);
                    window.localStorage.removeItem(SAFE_MODE_KEY);
                }
            } catch (_err) {
                // Ignore storage cleanup errors
            }
            const root = document.documentElement;
            if (root) {
                root.removeAttribute('data-safe-mode');
            }
            if (typeof announceFn === 'function') {
                announceFn('Cleared quarantined workspace backup.', 'polite');
            }
        }
        const canvas = document.getElementById('the_canvas_id');
        if (canvas && !canvas.hidden && typeof canvas.focus === 'function') {
            canvas.focus();
        }
    }

    function bindSafeModeBannerControls(announceFn) {
        const dlBtn = document.getElementById('safe_mode_download_button');
        if (dlBtn && !dlBtn.dataset.safeBound) {
            dlBtn.dataset.safeBound = 'true';
            dlBtn.addEventListener('click', function () {
                triggerBlobDownload(
                    readQuarantinedWorkspace(),
                    DEFAULT_QUARANTINE_FILENAME,
                    announceFn,
                );
            });
        }
        const resetBtn = document.getElementById('safe_mode_reset_button');
        if (resetBtn && !resetBtn.dataset.safeBound) {
            resetBtn.dataset.safeBound = 'true';
            resetBtn.addEventListener('click', function () {
                dismissSafeModeBanner(true, announceFn);
            });
        }
        const dismissBtn = document.getElementById('safe_mode_dismiss_button');
        if (dismissBtn && !dismissBtn.dataset.safeBound) {
            dismissBtn.dataset.safeBound = 'true';
            dismissBtn.addEventListener('click', function () {
                dismissSafeModeBanner(false, announceFn);
            });
        }
    }

    function syncSafeModeBanner(announceFn, shouldAnnounce) {
        const banner = document.getElementById('safe_mode_banner');
        if (!banner) {
            return;
        }
        if (!activeSafeModeState) {
            banner.hidden = true;
            return;
        }
        bindSafeModeBannerControls(announceFn);
        const hasQuarantine = readQuarantinedWorkspace().length > 0;
        const dlBtn = document.getElementById('safe_mode_download_button');
        const resetBtn = document.getElementById('safe_mode_reset_button');
        if (dlBtn) {
            dlBtn.hidden = !hasQuarantine;
        }
        if (resetBtn) {
            resetBtn.hidden = !hasQuarantine;
        }
        const msgEl = document.getElementById('safe_mode_message');
        const copy =
            activeSafeModeState.reason === 'manual_reset'
                ? 'Workspace reset completed. Previous saved state was archived to quarantine so you can download it (.mws) or discard it.'
                : 'Safe Mode: Math Explorer quarantined saved workspace state after an interrupted startup so your session could open cleanly.';
        if (msgEl) {
            msgEl.textContent = copy;
        }
        banner.hidden = false;
        banner.removeAttribute('hidden');
        if (shouldAnnounce && !safeModeAnnounced && typeof announceFn === 'function') {
            safeModeAnnounced = true;
            announceFn(copy, 'polite');
        }
    }

    function registerAppShellServiceWorker() {
        if (swRegistered) {
            return;
        }
        swRegistered = true;
        try {
            if (
                !window.isSecureContext ||
                !navigator.serviceWorker ||
                typeof navigator.serviceWorker.register !== 'function'
            ) {
                return;
            }
            navigator.serviceWorker.register('./sw.js').catch(function () {
                // Ignore SecurityError or unavailable SW in Private Browsing modes
            });
        } catch (_err) {
            // Ignore restricted navigator.serviceWorker accessors
        }
    }

    window.__mathExplorerShell = {
        DEFAULT_RECOVERY_FILENAME,
        markBootManaged,
        normalizeSavedTheme,
        readSavedThemeFromStorage,
        syncShellThemeFromStorage,
        prefersReducedMotion,
        armBootSentinel,
        clearBootSentinel,
        isSentinelArmed: () => sentinelArmed,
        hasPersistedBootSentinel,
        quarantineWorkspace,
        checkAndQuarantineAbortedBoot,
        isSafeModeActive: () => Boolean(activeSafeModeState),
        sanitizeRecoveryFilename,
        readQuarantinedWorkspace,
        resolveStoredWorkspace,
        triggerBlobDownload,
        resetWorkspaceAndReload,
        syncSafeModeBanner,
        registerAppShellServiceWorker,
    };
}
