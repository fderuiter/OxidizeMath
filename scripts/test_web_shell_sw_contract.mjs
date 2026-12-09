// Service Worker (sw.js) and bootstrap_stream.js contract tests split from
// test_web_shell_contract.mjs to stay within the 500-line file length ceiling.

import assert from 'node:assert/strict';
import vm from 'node:vm';

// 7. Service Worker (sw.js) immediate header streaming, async cache.put, and captive-portal defense
export async function runServiceWorkerAndBootstrapStreamTests({
  scriptsByFile,
  contractJson,
  createBrowserSandbox,
  runScript,
}) {
  const swCode = scriptsByFile.get('sw.js');
  assert.ok(swCode, 'sw.js must be loaded from contractJson.shell_paths');
  assert.equal(
    /\.arrayBuffer\s*\(/.test(swCode),
    false,
    'sw.js must not call arrayBuffer() on streamed responses',
  );

  function createServiceWorkerSandbox(fetchImpl) {
    const listeners = new Map();
    const cacheEntries = new Map();
    const cachePutLog = [];

    const cache = {
      async put(key, response) {
        const normalizedKey = typeof key === 'string' ? key : key.url;
        const bodyBytes = new Uint8Array(await response.arrayBuffer());
        cachePutLog.push({ key: normalizedKey, byteLength: bodyBytes.byteLength });
        cacheEntries.set(normalizedKey, {
          status: response.status,
          contentType: response.headers.get('content-type') || '',
          bytes: bodyBytes,
        });
      },
      async match(key) {
        const rawKey = typeof key === 'string' ? key : key.url;
        const hit = cacheEntries.get(rawKey);
        if (!hit) return undefined;
        return new Response(hit.bytes, {
          status: hit.status,
          headers: { 'Content-Type': hit.contentType },
        });
      },
    };

    const caches = {
      async open() {
        return cache;
      },
      async keys() {
        return ['math-explorer-shell-v1'];
      },
      async delete() {
        return true;
      },
    };

    let ctx = null;
    const swGlobal = {
      location: new URL('http://localhost/sw.js'),
      registration: { scope: 'http://localhost/' },
      clients: { async claim() {} },
      skipWaiting: async () => {},
      addEventListener(type, fn) {
        listeners.set(type, fn);
      },
      importScripts(...urls) {
        for (const rawUrl of urls) {
          const filename = String(rawUrl).replace(/^\.\//, '');
          const code = scriptsByFile.get(filename);
          assert.ok(code, `importScripts: unknown shell script "${rawUrl}"`);
          runScript(ctx, code, filename);
        }
      },
      fetch: fetchImpl,
      caches,
      URL,
      Response,
      Headers,
      Request,
      ReadableStream,
      Uint8Array,
      console,
    };
    swGlobal.self = swGlobal;
    swGlobal.globalThis = swGlobal;

    ctx = vm.createContext(swGlobal);
    runScript(ctx, swCode, 'sw.js');
    assert.ok(
      swGlobal.__mathExplorerContract,
      'sw.js must load self.__mathExplorerContract via importScripts',
    );
    assert.equal(
      swGlobal.__mathExplorerContract.shell_paths.optional_sw_paths.length,
      contractJson.shell_paths.optional_sw_paths.length,
      'sw.js contract must include all optional_sw_paths entries',
    );

    function dispatchFetch(url, opts = {}) {
      const fetchListener = listeners.get('fetch');
      assert.ok(fetchListener, 'sw.js must register a fetch event listener');
      let responsePromise = null;
      const waitUntilPromises = [];
      const event = {
        request: {
          url,
          method: opts.method || 'GET',
          mode: opts.mode || 'cors',
          destination: opts.destination || '',
          cache: opts.cache || 'default',
        },
        respondWith(p) {
          responsePromise = Promise.resolve(p);
        },
        waitUntil(p) {
          waitUntilPromises.push(Promise.resolve(p));
        },
      };
      fetchListener(event);
      return { responsePromise, waitUntilPromises };
    }

    return { dispatchFetch, cacheEntries, cachePutLog };
  }

  // 7a. Immediate header resolution & async cache.put on streamed .wasm
  {
    let streamController = null;
    const chunk1 = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    const chunk2 = new Uint8Array([0x02, 0x03, 0x04, 0x05]);
    const chunk3 = new Uint8Array([0x06, 0x07, 0x08, 0x09]);
    const totalLength = chunk1.byteLength + chunk2.byteLength + chunk3.byteLength;

    const sw = createServiceWorkerSandbox(async () => {
      const body = new ReadableStream({
        start(controller) {
          streamController = controller;
        },
      });
      return new Response(body, {
        status: 200,
        headers: {
          'Content-Type': 'application/wasm',
          'Content-Length': String(totalLength),
        },
      });
    });

    const wasmUrl = 'http://localhost/math_explorer_gui_bg.wasm';
    const { responsePromise, waitUntilPromises } = sw.dispatchFetch(wasmUrl);
    assert.ok(responsePromise, 'sw.js must call event.respondWith for stamped .wasm');

    // Response headers must resolve BEFORE any body chunk is enqueued or cache.put runs
    const response = await responsePromise;
    assert.equal(response.status, 200);
    assert.equal(sw.cachePutLog.length, 0, 'cache.put must not block header resolution');
    assert.equal(waitUntilPromises.length, 1, 'sw.js must schedule background caching via event.waitUntil');

    const reader = response.body.getReader();
    streamController.enqueue(chunk1);
    const r1 = await reader.read();
    assert.equal(r1.done, false);
    assert.equal(r1.value.byteLength, chunk1.byteLength);

    streamController.enqueue(chunk2);
    const r2 = await reader.read();
    assert.equal(r2.done, false);
    assert.equal(r2.value.byteLength, chunk2.byteLength);

    streamController.enqueue(chunk3);
    streamController.close();
    const r3 = await reader.read();
    assert.equal(r3.done, false);
    assert.equal(r3.value.byteLength, chunk3.byteLength);
    const rDone = await reader.read();
    assert.equal(rDone.done, true);

    await Promise.all(waitUntilPromises);
    assert.equal(sw.cachePutLog.length, 1, 'cache.put must complete asynchronously after streaming');
    assert.equal(sw.cacheEntries.get(wasmUrl).bytes.byteLength, totalLength);
  }

  // 7b. Captive-portal HTML and corrupt .wasm magic-byte rejection without poisoning cache
  {
    const goodWasmBytes = new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    const goodJsBytes = new TextEncoder().encode('console.log("ok");');
    let nextResponseFactory = null;
    const sw = createServiceWorkerSandbox(async () => nextResponseFactory());

    const wasmUrl = 'http://localhost/math_explorer_gui_bg.wasm';
    const jsUrl = 'http://localhost/reload.js';
    sw.cacheEntries.set(wasmUrl, { status: 200, contentType: 'application/wasm', bytes: goodWasmBytes });
    sw.cacheEntries.set(jsUrl, { status: 200, contentType: 'text/javascript', bytes: goodJsBytes });

    // Captive portal HTML on reload.js must be rejected synchronously
    nextResponseFactory = () =>
      new Response('<!doctype html><html>Captive Portal</html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html; charset=utf-8' },
      });
    const jsFetch = sw.dispatchFetch(jsUrl);
    await jsFetch.responsePromise;
    await Promise.all(jsFetch.waitUntilPromises);
    assert.equal(sw.cachePutLog.length, 0, 'Captive-portal text/html must not call cache.put for .js');
    assert.equal(sw.cacheEntries.get(jsUrl).contentType, 'text/javascript');

    // Captive portal HTML on .wasm must be rejected synchronously
    nextResponseFactory = () =>
      new Response('<!doctype html><html>Captive Portal</html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html; charset=utf-8' },
      });
    const htmlWasmFetch = sw.dispatchFetch(wasmUrl);
    await htmlWasmFetch.responsePromise;
    await Promise.all(htmlWasmFetch.waitUntilPromises);
    assert.equal(sw.cachePutLog.length, 0, 'Captive-portal text/html must not call cache.put for .wasm');

    // Corrupt payload with application/wasm MIME must fail 4-byte \0asm prefix check in waitUntil
    nextResponseFactory = () =>
      new Response(new Uint8Array([0x3c, 0x68, 0x74, 0x6d, 0x6c, 0x3e]), {
        status: 200,
        headers: { 'Content-Type': 'application/wasm' },
      });
    const corruptWasmFetch = sw.dispatchFetch(wasmUrl);
    const corruptResp = await corruptWasmFetch.responsePromise;
    await corruptResp.arrayBuffer();
    await Promise.all(corruptWasmFetch.waitUntilPromises);
    assert.equal(sw.cachePutLog.length, 0, 'Corrupt .wasm lacking \\0asm magic bytes must not overwrite cache');
    assert.deepEqual(sw.cacheEntries.get(wasmUrl).bytes, goodWasmBytes);

    // Mid-stream abort after valid \0asm prefix must not reject waitUntil or overwrite cache
    nextResponseFactory = () => {
      let sentFirst = false;
      const failingBody = new ReadableStream({
        pull(controller) {
          if (!sentFirst) {
            sentFirst = true;
            controller.enqueue(new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]));
            return;
          }
          controller.error(new Error('Simulated mid-stream TCP reset'));
        },
      });
      return new Response(failingBody, {
        status: 200,
        headers: { 'Content-Type': 'application/wasm' },
      });
    };
    const abortFetch = sw.dispatchFetch(wasmUrl);
    const abortResp = await abortFetch.responsePromise;
    await assert.rejects(() => abortResp.arrayBuffer(), /Simulated mid-stream TCP reset/);
    await Promise.all(abortFetch.waitUntilPromises);
    assert.equal(sw.cachePutLog.length, 0, 'Mid-stream aborted .wasm must not commit to cache');
    assert.deepEqual(sw.cacheEntries.get(wasmUrl).bytes, goodWasmBytes);
  }

  // 7c. bootstrap_stream.js fetchWasmWithProgress receives incremental chunks through sw.js
  {
    const { ctx, sandbox } = createBrowserSandbox();
    sandbox.Response = Response;
    sandbox.Headers = Headers;
    sandbox.ReadableStream = ReadableStream;
    sandbox.Uint8Array = Uint8Array;
    sandbox.DOMException = DOMException;
    sandbox.AbortController = AbortController;
    runScript(ctx, scriptsByFile.get('shell_contract_data.js'), 'shell_contract_data.js');
    runScript(ctx, scriptsByFile.get('bootstrap_fallback.js'), 'bootstrap_fallback.js');
    runScript(ctx, scriptsByFile.get('bootstrap_stream.js'), 'bootstrap_stream.js');

    let streamController = null;
    const chunks = [
      new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]),
      new Uint8Array(8).fill(0x11),
      new Uint8Array(8).fill(0x22),
      new Uint8Array(8).fill(0x33),
    ];
    const totalBytes = chunks.reduce((sum, c) => sum + c.byteLength, 0);

    const sw = createServiceWorkerSandbox(async () => {
      const body = new ReadableStream({
        start(controller) {
          streamController = controller;
        },
      });
      return new Response(body, {
        status: 200,
        headers: {
          'Content-Type': 'application/wasm',
          'Content-Length': String(totalBytes),
        },
      });
    });

    const waitUntilAll = [];
    sandbox.fetch = async (url) => {
      const resolvedUrl = new URL(url, 'http://localhost/').href;
      const { responsePromise, waitUntilPromises } = sw.dispatchFetch(resolvedUrl);
      const resp = await responsePromise;
      waitUntilAll.push(...waitUntilPromises);
      return resp;
    };

    const progressEvents = [];
    const streamApi = sandbox.__mathExplorerBootstrapStream;
    streamApi.configureStampedSizes({ source: totalBytes, brotli: 0, gzip: 0 });
    const streamedResponse = await streamApi.fetchWasmWithProgress(
      './math_explorer_gui_bg.wasm',
      {
        onProgress(ev) {
          progressEvents.push({ current: ev.current, total: ev.total });
        },
        cancelPendingAnnouncements() {},
        isSettled: () => false,
      },
      undefined,
      () => {},
    );

    // Headers arrived before any chunk was pushed
    assert.equal(progressEvents.length, 0, 'No progress events before first chunk is pushed');
    assert.equal(sw.cachePutLog.length, 0, 'sw.js cache.put must still be pending before chunks arrive');

    const reader = streamedResponse.body.getReader();
    for (let i = 0; i < chunks.length; i += 1) {
      streamController.enqueue(chunks[i]);
      const step = await reader.read();
      assert.equal(step.done, false);
      assert.equal(progressEvents.length, i + 1, `Expected incremental progress after chunk ${i + 1}`);
      assert.equal(progressEvents[i].total, totalBytes);
    }
    streamController.close();
    const doneStep = await reader.read();
    assert.equal(doneStep.done, true);

    const lastProgress = progressEvents[progressEvents.length - 1];
    assert.equal(lastProgress.current, totalBytes);
    assert.equal(lastProgress.total, totalBytes);

    await Promise.all(waitUntilAll);
    assert.equal(sw.cachePutLog.length, 1, 'sw.js must populate SHELL_CACHE_NAME after streaming finishes');
    assert.equal(
      sw.cacheEntries.get('http://localhost/math_explorer_gui_bg.wasm').bytes.byteLength,
      totalBytes,
    );
  }
}
