#!/usr/bin/env node
// Executable contract & parity test suite for Math Explorer web shell scripts.
// Verifies shell_contract_data.js, shell_storage.js, error_catalog.js, and
// bootstrap_fallback.js against web_shell_contract.json without brittle regexes.

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { runServiceWorkerAndBootstrapStreamTests } from './test_web_shell_sw_contract.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const guiDir = path.join(repoRoot, 'apps', 'math_explorer_gui');

const contractJsonPath = path.join(guiDir, 'web_shell_contract.json');
const contractJson = JSON.parse(fs.readFileSync(contractJsonPath, 'utf8'));

function resolveContractDataScript() {
  if (process.argv[2] && fs.existsSync(process.argv[2])) {
    return fs.readFileSync(process.argv[2], 'utf8');
  }
  const targetCandidate = path.join(repoRoot, 'target', 'shell_contract_data.js');
  if (fs.existsSync(targetCandidate)) {
    return fs.readFileSync(targetCandidate, 'utf8');
  }
  // Deterministic fallback when invoked directly before cargo build.
  return `(function () {\n  'use strict';\n  window.__mathExplorerContract = Object.freeze(${JSON.stringify(contractJson)});\n})();\n`;
}

const scripts = {
  contractData: resolveContractDataScript(),
  shellStorage: fs.readFileSync(path.join(guiDir, 'shell_storage.js'), 'utf8'),
  errorCatalog: fs.readFileSync(path.join(guiDir, 'error_catalog.js'), 'utf8'),
  bootstrapFallback: fs.readFileSync(path.join(guiDir, 'bootstrap_fallback.js'), 'utf8'),
  bootstrapStream: fs.readFileSync(path.join(guiDir, 'bootstrap_stream.js'), 'utf8'),
  webglRecoveryUi: fs.readFileSync(path.join(guiDir, 'webgl_recovery_ui.js'), 'utf8'),
  sw: fs.readFileSync(path.join(guiDir, 'sw.js'), 'utf8'),
};

function createFakeElement(id = '', tag = 'div') {
  const attrs = new Map();
  const children = [];
  const listeners = new Map();
  let text = '';
  const el = {
    id,
    tagName: tag.toUpperCase(),
    dataset: {},
    style: {},
    hidden: false,
    children,
    parentNode: null,
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.has(k) ? attrs.get(k) : null; },
    removeAttribute(k) { attrs.delete(k); },
    hasAttribute(k) { return attrs.has(k); },
    appendChild(child) { child.parentNode = el; children.push(child); return child; },
    removeChild(child) {
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
      child.parentNode = null;
      return child;
    },
    replaceChildren(...nodes) { children.length = 0; children.push(...nodes); },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    click() {
      for (const fn of listeners.get('click') || []) fn();
    },
    focus() {},
    get textContent() { return text; },
    set textContent(v) { text = String(v); },
  };
  return el;
}

function createBrowserSandbox(initialStorage = {}) {
  const storageMap = new Map(Object.entries(initialStorage));
  const localStorage = {
    getItem(k) { return storageMap.has(k) ? storageMap.get(k) : null; },
    setItem(k, v) { storageMap.set(k, String(v)); },
    removeItem(k) { storageMap.delete(k); },
  };

  const docElement = createFakeElement('', 'html');
  const metaTheme = createFakeElement('', 'meta');
  const metaColorScheme = createFakeElement('', 'meta');
  const elementsById = new Map();
  for (const id of Object.values(contractJson.dom_ids)) {
    elementsById.set(id, createFakeElement(id));
  }

  const document = {
    documentElement: docElement,
    head: createFakeElement('', 'head'),
    body: createFakeElement('', 'body'),
    getElementById(id) { return elementsById.get(id) || null; },
    createElement(tag) { return createFakeElement('', tag); },
    querySelector(sel) {
      if (sel === 'meta[name="color-scheme"]') return metaColorScheme;
      if (sel.startsWith('meta[name="theme-color"]')) return metaTheme;
      return null;
    },
    querySelectorAll(sel) {
      if (sel.startsWith('meta[name="theme-color"]')) return [metaTheme];
      return [];
    },
    addEventListener() {},
  };

  const downloadedBlobs = [];
  const sandbox = {
    window: null,
    document,
    localStorage,
    console,
    navigator: { userAgent: 'NodeContractTest' },
    location: { reload() {}, href: 'http://localhost/' },
    URL: {
      createObjectURL: (blob) => {
        downloadedBlobs.push(blob);
        return `blob:test-${downloadedBlobs.length}`;
      },
      revokeObjectURL() {},
    },
    Blob: class FakeBlob { constructor(parts, opts) { this.parts = parts; this.opts = opts; } },
    Event: class FakeEvent { constructor(type) { this.type = type; } },
    setTimeout: () => 1,
    clearTimeout() {},
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  const ctx = vm.createContext(sandbox);
  return { ctx, sandbox, storageMap, docElement, metaTheme, metaColorScheme, elementsById, downloadedBlobs };
}

function runScript(ctx, code, filename) {
  vm.runInContext(code, ctx, { filename });
}

// 1. Contract loading & full stack (error_catalog.js + bootstrap_fallback.js)
{
  const { ctx, sandbox } = createBrowserSandbox();
  runScript(ctx, scripts.contractData, 'shell_contract_data.js');
  runScript(ctx, scripts.errorCatalog, 'error_catalog.js');
  runScript(ctx, scripts.bootstrapFallback, 'bootstrap_fallback.js');

  const contract = sandbox.__mathExplorerContract;
  const catalog = sandbox.__mathExplorerErrors;
  const fallback = sandbox.__mathExplorerBootstrapFallback;

  assert.ok(contract, 'window.__mathExplorerContract must be defined');
  assert.ok(Object.isFrozen(contract), 'window.__mathExplorerContract must be frozen');
  assert.equal(contract.runtime_trap_tokens.length, 14, 'Contract must define exactly 14 runtime trap tokens');
  assert.equal(contract.default_category, 'network', 'Default category must be network');

  // Verify all 14 runtime trap tokens classify to 'runtime' in both error_catalog and bootstrap_fallback
  for (const token of contract.runtime_trap_tokens) {
    const err = new Error(`Simulated trap: ${token} in wasm`);
    assert.equal(
      catalog.classifyError(err),
      'runtime',
      `error_catalog.js must classify trap token "${token}" as runtime`,
    );
    assert.equal(
      fallback.classifyFallbackCategory(err, err.message),
      'runtime',
      `bootstrap_fallback.js (delegated) must classify trap token "${token}" as runtime`,
    );
  }

  // Verify WebAssembly.RuntimeError name check
  const wasmRuntimeErr = { name: 'RuntimeError', message: 'boom' };
  assert.equal(catalog.classifyError(wasmRuntimeErr), 'runtime');
  assert.equal(fallback.classifyFallbackCategory(wasmRuntimeErr, wasmRuntimeErr.message), 'runtime');

  // Verify 'network' default parity for unknown/generic/empty errors
  for (const unknown of [new Error('unexpected glitch'), '', null, undefined, {}]) {
    assert.equal(
      catalog.classifyError(unknown),
      'network',
      `error_catalog.js must default unknown error ${String(unknown)} to network`,
    );
    assert.equal(
      fallback.classifyFallbackCategory(unknown, ''),
      'network',
      `bootstrap_fallback.js must default unknown error ${String(unknown)} to network`,
    );
  }

  // Verify stream truncation and non-WASM MIME precede WebAssembly.CompileError
  const truncatedCompile = {
    name: 'CompileError',
    message: 'WebAssembly.CompileError: stream truncated after 1024 of 4096 bytes',
  };
  const htmlMimeCompile = {
    name: 'CompileError',
    message: 'WebAssembly.CompileError: non-WebAssembly response (lacks \\0asm binary header)',
  };
  assert.equal(catalog.classifyError(truncatedCompile), 'network');
  assert.equal(fallback.classifyFallbackCategory(truncatedCompile, truncatedCompile.message), 'network');
  assert.equal(catalog.classifyError(htmlMimeCompile), 'network');
  assert.equal(fallback.classifyFallbackCategory(htmlMimeCompile, htmlMimeCompile.message), 'network');

  // Verify Firefox InternalError routes to compile
  for (const token of ['out of memory', 'too much recursion', 'allocation size overflow']) {
    const internalErr = { name: 'InternalError', message: token };
    assert.equal(catalog.classifyError(internalErr), 'compile');
    assert.equal(fallback.classifyFallbackCategory(internalErr, internalErr.message), 'compile');
  }

  // Verify isolation, webgl, timeout, and post-boot runtime classification
  assert.equal(catalog.classifyError(new Error('SharedArrayBuffer is not defined')), 'isolation');
  assert.equal(catalog.classifyError(new Error('WebGL2 context unavailable')), 'webgl');
  assert.equal(catalog.classifyError({ name: 'AbortError', message: 'timed out' }), 'timeout');
  assert.equal(
    catalog.classifyError(new Error('opaque post-boot crash'), null, { bootCompleted: true }),
    'runtime',
  );

  // Verify copy lookup matches contract JSON for every category
  for (const [cat, expected] of Object.entries(contractJson.error_categories)) {
    const actual = fallback.selectFallbackCopy(cat);
    assert.equal(actual.title, expected.title, `Title mismatch for ${cat}`);
    assert.equal(actual.message, expected.message, `Message mismatch for ${cat}`);
    assert.equal(actual.heading, expected.heading, `Heading mismatch for ${cat}`);
    assert.deepEqual(Array.from(actual.steps), expected.steps, `Steps mismatch for ${cat}`);
    assert.equal(actual.alert, expected.alert, `Alert mismatch for ${cat}`);
  }
}

// 2. Standalone bootstrap_fallback.js (when error_catalog.js fails to load)
{
  const { ctx, sandbox } = createBrowserSandbox();
  runScript(ctx, scripts.contractData, 'shell_contract_data.js');
  runScript(ctx, scripts.bootstrapFallback, 'bootstrap_fallback.js');

  const fallback = sandbox.__mathExplorerBootstrapFallback;
  assert.equal(sandbox.__mathExplorerErrors, undefined, 'error_catalog.js must be absent in standalone test');

  for (const token of contractJson.runtime_trap_tokens) {
    const err = new Error(`Standalone: ${token}`);
    assert.equal(
      fallback.classifyFallbackCategory(err, err.message),
      'runtime',
      `Standalone bootstrap_fallback.js must classify "${token}" as runtime`,
    );
  }
  assert.equal(
    fallback.classifyFallbackCategory(new Error('unclassified startup error'), 'unclassified startup error'),
    'network',
    'Standalone bootstrap_fallback.js must default unknown errors to network',
  );
  assert.equal(
    fallback.classifyFallbackCategory(
      { name: 'CompileError', message: 'WebAssembly.CompileError: stream truncated early' },
      'WebAssembly.CompileError: stream truncated early',
    ),
    'network',
  );
  assert.equal(
    fallback.classifyFallbackCategory({ name: 'InternalError', message: 'out of memory' }, 'out of memory'),
    'compile',
  );
  assert.equal(
    fallback.selectFallbackCopy('runtime').title,
    contractJson.error_categories.runtime.title,
  );
}

// 3. Theme synchronization & Safe Mode boot-sentinel quarantine via shell_storage.js
{
  const savedApp = JSON.stringify({
    schema_version: '1.0.0',
    app_version: '0.1.0',
    timestamp: '2026-01-01T00:00:00Z',
    app_state: { theme: 'HighContrast' },
  });
  const { ctx, sandbox, storageMap, docElement, metaTheme } = createBrowserSandbox({
    [contractJson.storage_keys.app]: savedApp,
    [contractJson.storage_keys.boot_sentinel]: JSON.stringify({ stage: 'wasm_init', ts: 1 }),
  });

  runScript(ctx, scripts.contractData, 'shell_contract_data.js');
  runScript(ctx, scripts.shellStorage, 'shell_storage.js');

  const storage = sandbox.__mathExplorerShell;
  assert.ok(storage, 'window.__mathExplorerShell must be defined');
  assert.equal(storage.prefersReducedMotion(), false, 'Reduced motion defaults to false without matchMedia');
  sandbox.matchMedia = (q) => ({ matches: q === '(prefers-reduced-motion: reduce)' });
  assert.equal(storage.prefersReducedMotion(), true, 'prefersReducedMotion must reflect reduce media query');
  storage.syncShellThemeFromStorage();
  assert.equal(docElement.dataset.theme, 'high-contrast', 'Saved HighContrast theme must sync to data-theme');
  assert.equal(docElement.dataset.reducedMotion, 'true', 'Reduced motion media query must sync to data-reduced-motion');
  assert.equal(metaTheme.getAttribute('content'), '#000000', 'HighContrast theme-color meta must be #000000');

  // Aborted boot sentinel should quarantine saved app state and enter Safe Mode
  const quarantined = storage.checkAndQuarantineAbortedBoot();
  assert.equal(Boolean(quarantined), true, 'Stale boot sentinel must trigger Safe Mode quarantine');
  assert.equal(docElement.getAttribute('data-safe-mode'), 'true');
  assert.equal(docElement.getAttribute('data-preserved-theme'), 'high-contrast');
  assert.equal(storageMap.get(contractJson.storage_keys.quarantined_app), savedApp);
  assert.equal(storageMap.has(contractJson.storage_keys.app), false, 'Corrupt app key must be removed on quarantine');
  assert.equal(storageMap.has(contractJson.storage_keys.boot_sentinel), false, 'Boot sentinel must be cleared');
}

// 4. HighContrastLight theme sync and light forced-colors polarity
{
  const savedHclApp = JSON.stringify({
    schema_version: '1.0.0',
    app_version: '0.1.0',
    timestamp: '2026-01-01T00:00:00Z',
    app_state: { theme: 'HighContrastLight' },
  });
  const { ctx, sandbox, docElement, metaTheme } = createBrowserSandbox({
    [contractJson.storage_keys.app]: savedHclApp,
  });
  sandbox.matchMedia = (q) => ({
    matches: q === '(forced-colors: active)' || q === '(prefers-color-scheme: light)',
  });
  runScript(ctx, scripts.contractData, 'shell_contract_data.js');
  runScript(ctx, scripts.shellStorage, 'shell_storage.js');

  const storage = sandbox.__mathExplorerShell;
  storage.syncShellThemeFromStorage();
  assert.equal(docElement.dataset.theme, 'high-contrast-light');
  assert.equal(metaTheme.getAttribute('content'), '#ffffff');
}

// 5. Shadow DOM host & a11y_tree_root inertness during WebGL recovery / error overlays
{
  const { ctx, sandbox, elementsById } = createBrowserSandbox();
  const canvas = elementsById.get(contractJson.dom_ids.canvas);
  const host = createFakeElement('canvas_host', 'div');
  const treeRoot = createFakeElement('a11y_tree_root', 'div');
  let shadowActiveBlurred = false;
  let canvasBlurred = false;
  canvas.blur = () => { canvasBlurred = true; };
  const activeShadowControl = { blur() { shadowActiveBlurred = true; } };
  host.shadowRoot = {
    activeElement: activeShadowControl,
    getElementById(id) { return id === 'a11y_tree_root' ? treeRoot : null; },
  };
  canvas.parentElement = host;
  elementsById.set('canvas_host', host);
  sandbox.document.activeElement = canvas;

  runScript(ctx, scripts.webglRecoveryUi, 'webgl_recovery_ui.js');
  const recoveryUi = sandbox.__mathExplorerRecoveryUi;
  assert.ok(recoveryUi, 'window.__mathExplorerRecoveryUi must be defined');

  recoveryUi.setCanvasInertForRecovery(canvas, true);
  for (const el of [canvas, host, treeRoot]) {
    assert.equal(el.inert, true, `${el.id} must have inert=true`);
    assert.equal(el.getAttribute('inert'), '', `${el.id} must have inert attribute`);
    assert.equal(el.getAttribute('aria-hidden'), 'true', `${el.id} must have aria-hidden="true"`);
  }
  assert.equal(canvasBlurred, true, 'Focused canvas must be blurred when inert');
  assert.equal(shadowActiveBlurred, true, 'Focused shadow DOM control must be blurred when inert');

  recoveryUi.setCanvasInertForRecovery(canvas, false);
  for (const el of [canvas, host, treeRoot]) {
    assert.equal(el.inert, false, `${el.id} must clear inert=false`);
    assert.equal(el.hasAttribute('inert'), false, `${el.id} must remove inert attribute`);
    assert.equal(el.hasAttribute('aria-hidden'), false, `${el.id} must remove aria-hidden attribute`);
  }
}

// 6. Safe Mode banner reads QUARANTINE_APP_KEY exclusively while resolveStoredWorkspace preserves crash boundary order
{
  const quarantinedPayload = JSON.stringify({
    schema_version: '1.0.0',
    app_version: '0.4.0',
    timestamp: '2026-01-01T00:00:00Z',
    app_state: { theme: 'Dark', selected_tab: 3 },
  });
  const blankSafeModeAutosave = JSON.stringify({
    schema_version: '1.0.0',
    app_version: '0.4.0',
    timestamp: '2026-01-02T00:00:00Z',
    app_state: { theme: 'Dark', selected_tab: 0 },
  });
  const { ctx, sandbox, storageMap, elementsById, downloadedBlobs } = createBrowserSandbox({
    [contractJson.storage_keys.app]: quarantinedPayload,
    [contractJson.storage_keys.boot_sentinel]: JSON.stringify({ stage: 'wasm_init', ts: 1 }),
  });

  runScript(ctx, scripts.contractData, 'shell_contract_data.js');
  runScript(ctx, scripts.shellStorage, 'shell_storage.js');

  const storage = sandbox.__mathExplorerShell;
  assert.ok(storage.checkAndQuarantineAbortedBoot(), 'Aborted boot must enter Safe Mode');
  // Simulate Safe Mode autosave writing a blank workspace to APP_STORAGE_KEY
  storageMap.set(contractJson.storage_keys.app, blankSafeModeAutosave);

  assert.equal(storage.readQuarantinedWorkspace(), quarantinedPayload);
  storage.syncSafeModeBanner(null, false);
  const dlBtn = elementsById.get(contractJson.dom_ids.safe_mode_download_button);
  const resetBtn = elementsById.get(contractJson.dom_ids.safe_mode_reset_button);
  assert.equal(dlBtn.hidden, false, 'Download button must be visible when QUARANTINE_APP_KEY has data');
  assert.equal(resetBtn.hidden, false, 'Discard button must be visible when QUARANTINE_APP_KEY has data');

  dlBtn.click();
  assert.equal(downloadedBlobs.length, 1, 'Clicking Safe Mode download must trigger one blob download');
  assert.equal(
    downloadedBlobs[0].parts.join(''),
    quarantinedPayload,
    'Safe Mode download must export QUARANTINE_APP_KEY instead of APP_STORAGE_KEY autosave',
  );

  // Crash error boundary resolver still prefers in-memory > APP_STORAGE_KEY > QUARANTINE_APP_KEY
  assert.deepEqual({ ...storage.resolveStoredWorkspace('{"in_memory":true}') }, {
    payload: '{"in_memory":true}',
    isQuarantined: false,
  });
  assert.deepEqual({ ...storage.resolveStoredWorkspace('') }, {
    payload: blankSafeModeAutosave,
    isQuarantined: false,
  });
  storageMap.delete(contractJson.storage_keys.app);
  assert.deepEqual({ ...storage.resolveStoredWorkspace('') }, {
    payload: quarantinedPayload,
    isQuarantined: true,
  });

  // Manual reset on an empty workspace: QUARANTINE_APP_KEY empty, APP_STORAGE_KEY later populated by autosave
  storageMap.delete(contractJson.storage_keys.quarantined_app);
  storageMap.set(contractJson.storage_keys.app, blankSafeModeAutosave);
  assert.equal(storage.readQuarantinedWorkspace(), '');
  storage.syncSafeModeBanner(null, false);
  assert.equal(dlBtn.hidden, true, 'Download button must stay hidden when QUARANTINE_APP_KEY is empty');
  assert.equal(resetBtn.hidden, true, 'Discard button must stay hidden when QUARANTINE_APP_KEY is empty');
}

// 7. Service Worker (sw.js) immediate header streaming, async cache.put, and captive-portal defense
await runServiceWorkerAndBootstrapStreamTests({ scripts, createBrowserSandbox, runScript });

console.log('[PASS] test_web_shell_contract.mjs: all 14 traps, network default parity, standalone fallback, copy lookup, theme sync, Safe Mode quarantine, Shadow DOM inertness, and SW streaming/cache-guard contracts verified.');
