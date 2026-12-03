// Streaming WebAssembly download validator, wire-byte progress scaler, and progress proxy
// for bootstrap.js under strict CSP ('self').
'use strict';
{
    const WASM_MAGIC_BYTES = [0x00, 0x61, 0x73, 0x6d];
    let stampedSizes = { source: 0, brotli: 0, gzip: 0 };

    function configureStampedSizes(sizes) {
        if (sizes && typeof sizes === 'object') {
            stampedSizes = {
                source: Number(sizes.source) || 0,
                brotli: Number(sizes.brotli) || 0,
                gzip: Number(sizes.gzip) || 0,
            };
        }
    }

    function isBootAborted(signal) {
        if (signal && signal.aborted) {
            return true;
        }
        const boot = window.__mathExplorerBoot;
        if (boot && typeof boot.isBootFailed === 'function' && boot.isBootFailed()) {
            return true;
        }
        const root = document.documentElement;
        if (root && root.getAttribute('data-boot-failed') === 'true') {
            return true;
        }
        const errorContainer = document.getElementById('error_container');
        return Boolean(
            errorContainer &&
                (errorContainer.getAttribute('data-error-active') === 'true' ||
                    (errorContainer.style && errorContainer.style.display === 'flex')),
        );
    }

    function normalizeContentEncoding(rawHeader) {
        return typeof rawHeader === 'string' ? rawHeader.trim().toLowerCase() : '';
    }

    function normalizeContentType(rawHeader) {
        return typeof rawHeader === 'string' ? rawHeader.split(';')[0].trim().toLowerCase() : '';
    }

    function isAllowedWasmContentType(contentType) {
        return (
            !contentType ||
            contentType === 'application/wasm' ||
            contentType === 'application/octet-stream' ||
            contentType === 'binary/octet-stream'
        );
    }

    function isCompressedContentEncoding(encoding) {
        return Boolean(encoding && encoding !== 'identity');
    }

    function resolveWireByteTotal(encoding, rawContentLength) {
        const hasContentLength = Number.isFinite(rawContentLength) && rawContentLength > 0;
        if (!isCompressedContentEncoding(encoding)) {
            return hasContentLength ? Math.floor(rawContentLength) : stampedSizes.source;
        }
        if (hasContentLength) {
            return Math.floor(rawContentLength);
        }
        if (/\bbr\b/.test(encoding)) {
            return stampedSizes.brotli;
        }
        if (/\b(?:x-)?gzip\b/.test(encoding)) {
            return stampedSizes.gzip;
        }
        return 0;
    }

    function lookupResourceEncodedBodySize(assetPath) {
        const fallback = window.__mathExplorerBootstrapFallback;
        if (typeof performance === 'undefined' || typeof performance.getEntriesByType !== 'function') {
            return 0;
        }
        const targetName = fallback ? fallback.assetBaseName(assetPath) : '';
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
                typeof entry.encodedBodySize === 'number' &&
                Number.isFinite(entry.encodedBodySize) &&
                entry.encodedBodySize > 0
            ) {
                return Math.floor(entry.encodedBodySize);
            }
        }
        return 0;
    }

    function appendHeaderBytes(headerBytes, chunk) {
        if (!chunk || headerBytes.length >= 4) {
            return;
        }
        const needed = 4 - headerBytes.length;
        const count = Math.min(needed, chunk.byteLength || chunk.length || 0);
        for (let i = 0; i < count; i += 1) {
            headerBytes.push(chunk[i]);
        }
    }

    function evaluateStreamCompletion(
        decodedBytes,
        headerBytes,
        expectedIdentityBytes,
        expectedWasmBytes,
        contentType,
    ) {
        if (decodedBytes <= 0) {
            return {
                status: 'truncated',
                error: new Error('WebAssembly download stream closed early: 0 bytes received (empty response).'),
            };
        }
        if (expectedIdentityBytes > 0 && decodedBytes < expectedIdentityBytes) {
            return {
                status: 'truncated',
                error: new Error(`WebAssembly download stream truncated: received ${decodedBytes} of ${expectedIdentityBytes} bytes.`),
            };
        }
        if (headerBytes.length < 4) {
            return {
                status: 'truncated',
                error: new Error(`WebAssembly download stream truncated before 4-byte \\0asm header completed (${decodedBytes} bytes received).`),
            };
        }
        let hasWasmMagic = true;
        for (let i = 0; i < 4; i += 1) {
            if (headerBytes[i] !== WASM_MAGIC_BYTES[i]) {
                hasWasmMagic = false;
                break;
            }
        }
        if (!hasWasmMagic) {
            if (contentType === 'application/wasm') {
                return { status: 'invalid_header', error: null };
            }
            const mimeLabel = contentType || 'missing Content-Type';
            return {
                status: 'invalid_header',
                error: new Error(`Non-WebAssembly response payload (${mimeLabel}) lacks \\0asm binary header.`),
            };
        }
        if (expectedWasmBytes > 0 && decodedBytes < expectedWasmBytes) {
            return {
                status: 'truncated',
                error: new Error(`WebAssembly download stream truncated: received ${decodedBytes} of ${expectedWasmBytes} decoded bytes.`),
            };
        }
        if (decodedBytes < 8) {
            return {
                status: 'truncated',
                error: new Error(`WebAssembly download stream truncated: received ${decodedBytes} bytes (incomplete module header).`),
            };
        }
        return { status: 'complete', error: null };
    }

    function scaleInFlightWireProgress(decodedBytes, wireTotal, expectedWasmBytes, isCompressed) {
        if (wireTotal <= 0) {
            return { current: isCompressed ? 0 : decodedBytes, total: 0 };
        }
        const ceiling = wireTotal > 1 ? wireTotal - 1 : 0;
        if (!isCompressed) {
            return { current: Math.min(ceiling, decodedBytes), total: wireTotal };
        }
        if (expectedWasmBytes <= 0) {
            return { current: 0, total: 0 };
        }
        const ratio = Math.min(1, decodedBytes / expectedWasmBytes);
        return { current: Math.min(ceiling, Math.floor(ratio * wireTotal)), total: wireTotal };
    }

    function reconcileCompletedWireTotal(source, wireTotal, decodedBytes, isCompressed) {
        const encodedBodySize = lookupResourceEncodedBodySize(source);
        if (isCompressed) {
            return encodedBodySize > 0
                ? { total: encodedBodySize, encodedBodySize }
                : { total: wireTotal > 0 ? wireTotal : decodedBytes, encodedBodySize: 0 };
        }
        if (wireTotal > 0) {
            return { total: wireTotal, encodedBodySize };
        }
        return encodedBodySize > 0
            ? { total: encodedBodySize, encodedBodySize }
            : { total: decodedBytes, encodedBodySize: 0 };
    }

    async function readBufferedWasmResponse(response, ctx) {
        const buffer = await response.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        const headerBytes = [];
        appendHeaderBytes(headerBytes, bytes);
        const verdict = evaluateStreamCompletion(
            bytes.byteLength,
            headerBytes,
            ctx.expectedIdentityBytes,
            ctx.expectedWasmBytes,
            ctx.contentType,
        );
        if (verdict.error) {
            ctx.hooks?.cancelPendingAnnouncements?.();
            ctx.recordStreamError?.(verdict.error);
            throw verdict.error;
        }
        if (verdict.status === 'complete') {
            const reconciled = reconcileCompletedWireTotal(
                ctx.source,
                ctx.wireTotal,
                bytes.byteLength,
                ctx.isCompressed,
            );
            ctx.hooks?.onProgress?.({ current: reconciled.total, total: reconciled.total });
            window.__mathExplorerBoot?.enterPhase?.('compile', 'Compiling WebAssembly module');
        } else {
            ctx.hooks?.cancelPendingAnnouncements?.();
        }
        return new Response(buffer, {
            status: response.status,
            statusText: response.statusText,
            headers: response.headers,
        });
    }

    function finalizeReadableStreamDone(controller, decodedBytes, headerBytes, ctx) {
        const verdict = evaluateStreamCompletion(
            decodedBytes,
            headerBytes,
            ctx.expectedIdentityBytes,
            ctx.expectedWasmBytes,
            ctx.contentType,
        );
        if (verdict.status === 'truncated' || (verdict.status === 'invalid_header' && verdict.error)) {
            ctx.hooks?.cancelPendingAnnouncements?.();
            ctx.recordStreamError?.(verdict.error);
            controller.error(verdict.error);
            return;
        }
        if (verdict.status === 'invalid_header') {
            ctx.hooks?.cancelPendingAnnouncements?.();
            controller.close();
            return;
        }
        const reconciled = reconcileCompletedWireTotal(
            ctx.source,
            ctx.wireTotal,
            decodedBytes,
            ctx.isCompressed,
        );
        ctx.hooks?.onProgress?.({ current: reconciled.total, total: reconciled.total });
        if (ctx.isCompressed && reconciled.encodedBodySize <= 0 && typeof window !== 'undefined') {
            window.setTimeout(() => {
                if (isBootAborted(ctx.signal) || ctx.hooks?.isSettled?.()) {
                    return;
                }
                const lateEncoded = lookupResourceEncodedBodySize(ctx.source);
                if (lateEncoded > 0 && lateEncoded !== reconciled.total) {
                    ctx.hooks?.onProgress?.({ current: lateEncoded, total: lateEncoded });
                }
            }, 0);
        }
        window.__mathExplorerBoot?.enterPhase?.('compile', 'Compiling WebAssembly module');
        controller.close();
    }

    function pumpWasmReaderChunks(reader, controller, streamState, ctx, onAbort, cleanupAbort) {
        const fallback = window.__mathExplorerBootstrapFallback;
        function push() {
            if (isBootAborted(ctx.signal)) {
                onAbort();
                return;
            }
            reader.read().then(({ done, value }) => {
                if (streamState.settled) {
                    return;
                }
                if (isBootAborted(ctx.signal)) {
                    onAbort();
                    return;
                }
                if (done) {
                    streamState.settled = true;
                    cleanupAbort();
                    finalizeReadableStreamDone(controller, streamState.decodedBytes, streamState.headerBytes, ctx);
                    return;
                }
                if (value && value.byteLength > 0) {
                    appendHeaderBytes(streamState.headerBytes, value);
                    streamState.decodedBytes += value.byteLength;
                    ctx.hooks?.onProgress?.(
                        scaleInFlightWireProgress(streamState.decodedBytes, ctx.wireTotal, ctx.expectedWasmBytes, ctx.isCompressed),
                    );
                }
                controller.enqueue(value);
                push();
            }).catch((err) => {
                if (streamState.settled) {
                    return;
                }
                streamState.settled = true;
                cleanupAbort();
                ctx.hooks?.cancelPendingAnnouncements?.();
                if (!isBootAborted(ctx.signal)) {
                    const msg = fallback ? fallback.formatError(err) : String(err);
                    const streamErr = new Error(`WebAssembly download stream interrupted after ${streamState.decodedBytes} bytes: ${msg}`);
                    ctx.recordStreamError?.(streamErr);
                    controller.error(streamErr);
                    return;
                }
                controller.error(err);
            });
        }
        push();
    }

    function createMonitoredWasmStream(reader, ctx) {
        const streamState = { headerBytes: [], decodedBytes: 0, settled: false };
        return new ReadableStream({
            start(controller) {
                const cleanupAbort = () => ctx.signal?.removeEventListener('abort', onAbort);
                function onAbort() {
                    if (streamState.settled) {
                        return;
                    }
                    streamState.settled = true;
                    cleanupAbort();
                    ctx.hooks?.cancelPendingAnnouncements?.();
                    const abortErr = new DOMException('WebAssembly stream aborted.', 'AbortError');
                    void reader.cancel(abortErr).catch(() => {});
                    try {
                        controller.error(abortErr);
                    } catch (_) {
                        // Stream already settled
                    }
                }
                if (ctx.signal) {
                    if (ctx.signal.aborted) {
                        onAbort();
                        return;
                    }
                    ctx.signal.addEventListener('abort', onAbort, { once: true });
                }
                pumpWasmReaderChunks(reader, controller, streamState, ctx, onAbort, cleanupAbort);
            },
            cancel(reason) {
                streamState.settled = true;
                ctx.hooks?.cancelPendingAnnouncements?.();
                void reader.cancel(reason).catch(() => {});
            },
        });
    }

    async function fetchWasmWithProgress(source, hooks, signal, recordStreamError) {
        if (isBootAborted(signal)) {
            throw new DOMException('Startup aborted before WebAssembly fetch.', 'AbortError');
        }
        const fetchInit = { mode: 'cors', credentials: 'same-origin' };
        if (signal) {
            fetchInit.signal = signal;
        }
        const response = await fetch(source, fetchInit);
        if (isBootAborted(signal)) {
            if (response.body && typeof response.body.cancel === 'function') {
                void response.body.cancel().catch(() => {});
            }
            throw new DOMException('Startup aborted after WebAssembly response headers.', 'AbortError');
        }
        if (!response.ok) {
            throw new Error(`HTTP ${response.status} (${response.statusText || 'Request Failed'}) while fetching ${source}`);
        }
        const contentType = normalizeContentType(response.headers.get('content-type'));
        if (!isAllowedWasmContentType(contentType)) {
            if (response.body && typeof response.body.cancel === 'function') {
                void response.body.cancel().catch(() => {});
            }
            hooks?.cancelPendingAnnouncements?.();
            const mimeErr = new Error(`Unexpected Content-Type "${contentType}" while fetching ${source} (expected application/wasm)`);
            recordStreamError?.(mimeErr);
            throw mimeErr;
        }
        const contentEncoding = normalizeContentEncoding(response.headers.get('content-encoding'));
        const isCompressed = isCompressedContentEncoding(contentEncoding);
        const rawContentLength = Number(response.headers.get('content-length') || 0);
        const expectedIdentityBytes =
            !isCompressed && Number.isFinite(rawContentLength) && rawContentLength > 0
                ? Math.floor(rawContentLength)
                : 0;
        const expectedWasmBytes = stampedSizes.source > 0 ? stampedSizes.source : expectedIdentityBytes;
        const ctx = {
            source,
            hooks,
            signal,
            recordStreamError,
            contentType,
            isCompressed,
            expectedIdentityBytes,
            expectedWasmBytes,
            wireTotal: resolveWireByteTotal(contentEncoding, rawContentLength),
        };
        if (!response.body || typeof response.body.getReader !== 'function') {
            return readBufferedWasmResponse(response, ctx);
        }
        const stream = createMonitoredWasmStream(response.body.getReader(), ctx);
        return new Response(stream, {
            status: response.status,
            statusText: response.statusText,
            headers: response.headers,
        });
    }

    function createStartupProgressProxy(boot, onTransferActivity) {
        let activeHooks = null;
        let cancelled = false;
        let transferComplete = false;
        let maxInFlightBytes = 0;
        let bufferedEvent = null;
        function normalizeProgressEvent(event) {
            const rawCurrent = event && Number.isFinite(event.current) && event.current > 0 ? Math.floor(event.current) : 0;
            const rawTotal = event && Number.isFinite(event.total) && event.total > 0 ? Math.floor(event.total) : 0;
            if (rawTotal > 0 && rawCurrent >= rawTotal) {
                transferComplete = true;
                maxInFlightBytes = Math.max(maxInFlightBytes, rawTotal);
                return { current: rawTotal, total: rawTotal };
            }
            maxInFlightBytes = Math.max(maxInFlightBytes, rawCurrent);
            return { current: maxInFlightBytes, total: rawTotal };
        }
        return {
            attach(hooksInstance) {
                if (cancelled) {
                    hooksInstance?.cancelPendingAnnouncements?.();
                    return;
                }
                activeHooks = hooksInstance || null;
                if (activeHooks && bufferedEvent !== null) {
                    const pending = bufferedEvent;
                    bufferedEvent = null;
                    activeHooks.onProgress?.(pending);
                }
            },
            isCancelled: () => cancelled,
            isTransferComplete: () => transferComplete,
            onProgress(event) {
                if (cancelled) {
                    return;
                }
                const normalized = normalizeProgressEvent(event);
                onTransferActivity?.(normalized);
                if (activeHooks) {
                    activeHooks.onProgress?.(normalized);
                    return;
                }
                bufferedEvent = normalized;
                if (transferComplete) {
                    boot?.enterPhase?.('compile', 'Compiling WebAssembly module');
                } else {
                    boot?.recordProgress?.(`Downloading WebAssembly (${normalized.current} bytes)`);
                }
            },
            cancelPendingAnnouncements() {
                cancelled = true;
                bufferedEvent = null;
                activeHooks?.cancelPendingAnnouncements?.();
            },
            isSettled: () => (activeHooks ? Boolean(activeHooks.isSettled?.()) : false),
        };
    }

    window.__mathExplorerBootstrapStream = {
        configureStampedSizes: configureStampedSizes,
        isBootAborted: isBootAborted,
        fetchWasmWithProgress: fetchWasmWithProgress,
        createStartupProgressProxy: createStartupProgressProxy,
    };
}
