//! External `paper-embed.js` controller and stylesheet for compiled interactive papers.
//!
//! Enforces at most one active WebGL `<iframe>` at once to prevent browser WebGL context loss,
//! and hydrates the main Math Explorer WASM application via URL hash fragments.

/// Shared accessible stylesheet embedded into compiled HTML5 + MathML manuscripts.
pub(super) const PAPER_CSS: &str = r##"
:root { --bg: #0d1117; --surface: #161b22; --surface-alt: #1c2128; --border: #30363d; --text: #e6edf3; --muted: #9198a1; --accent: #58a6ff; --accent-strong: #79c0ff; --ok: #3fb950; }
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; background: var(--bg); color: var(--text); line-height: 1.72; }
.skip-link { position: absolute; left: -9999px; top: 0; background: var(--accent); color: #0d1117; padding: 0.5rem 1rem; font-weight: 600; z-index: 100; }
.skip-link:focus { left: 1rem; top: 1rem; }
.sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
.page { max-width: 920px; margin: 0 auto; padding: 2rem 1.25rem 4rem; }
.top-nav { display: flex; flex-wrap: wrap; gap: 0.65rem; align-items: center; margin-bottom: 1.75rem; padding-bottom: 1rem; border-bottom: 1px solid var(--border); }
.nav-link { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.4rem 0.8rem; border: 1px solid var(--border); border-radius: 6px; background: var(--surface); color: var(--accent); text-decoration: none; font-size: 0.9rem; font-weight: 500; }
.nav-link:hover, .nav-link:focus-visible { border-color: var(--accent); color: var(--accent-strong); outline: 2px solid transparent; }
.paper-header { margin-bottom: 2rem; }
.paper-title { font-size: clamp(1.65rem, 3vw, 2.3rem); line-height: 1.25; margin: 0 0 0.75rem; color: #f0f6fc; }
.paper-meta { color: var(--muted); font-size: 0.95rem; margin-bottom: 1rem; }
.abstract-box { background: var(--surface); border-left: 4px solid var(--accent); border-radius: 0 8px 8px 0; padding: 1.1rem 1.25rem; margin: 1.5rem 0 2rem; }
.abstract-box h2 { margin: 0 0 0.5rem; font-size: 1rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent-strong); }
article h2 { margin-top: 2.25rem; padding-bottom: 0.35rem; border-bottom: 1px solid var(--border); font-size: 1.45rem; color: #f0f6fc; }
article h3 { margin-top: 1.5rem; font-size: 1.18rem; color: #f0f6fc; }
article h4 { margin-top: 1.2rem; font-size: 1.03rem; color: var(--accent-strong); }
p { margin: 0.85rem 0; }
a { color: var(--accent); }
code { background: var(--surface-alt); border: 1px solid var(--border); border-radius: 4px; padding: 0.1rem 0.35rem; font-size: 0.9em; }
pre { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1rem; overflow-x: auto; }
pre code { border: 0; padding: 0; background: transparent; }
.math-display { overflow-x: auto; padding: 0.85rem 1rem; margin: 1.1rem 0; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; text-align: center; }
math { font-family: "STIX Two Math", "Cambria Math", "Latin Modern Math", serif; font-size: 1.04em; }
.env-box { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--ok); border-radius: 6px; padding: 0.9rem 1.1rem; margin: 1.2rem 0; }
.env-label { font-weight: 700; color: var(--ok); margin-bottom: 0.35rem; display: block; }
.paper-table-wrap { overflow-x: auto; margin: 1.2rem 0; }
.paper-table { width: 100%; border-collapse: collapse; background: var(--surface); }
.paper-table th, .paper-table td { border: 1px solid var(--border); padding: 0.5rem 0.7rem; text-align: left; font-size: 0.92rem; }
.paper-table th { background: var(--surface-alt); color: #f0f6fc; }
.sim-sandbox { margin: 2rem 0; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1.15rem; }
.sim-header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: 0.85rem; }
.sim-badge { display: inline-block; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #0d1117; background: var(--ok); border-radius: 999px; padding: 0.18rem 0.6rem; margin-bottom: 0.4rem; }
.sim-title { margin: 0 0 0.25rem; font-size: 1.12rem; color: #f0f6fc; }
.sim-meta { color: var(--muted); font-size: 0.84rem; }
.sim-controls { display: flex; gap: 0.5rem; align-items: center; }
.sim-btn { padding: 0.5rem 0.95rem; border-radius: 6px; border: 1px solid var(--accent); background: #1f6feb; color: #ffffff; font-weight: 600; cursor: pointer; font-size: 0.9rem; }
.sim-btn:hover { background: #388bfd; }
.sim-btn:disabled { opacity: 0.65; cursor: default; }
.sim-close-btn { background: var(--surface-alt); border-color: var(--border); color: var(--text); }
.sim-viewport { min-height: 92px; border: 1px dashed var(--border); border-radius: 8px; background: var(--bg); display: flex; align-items: center; justify-content: center; overflow: hidden; }
.sim-placeholder { color: var(--muted); padding: 1.25rem; margin: 0; text-align: center; font-size: 0.92rem; }
.sim-iframe { width: 100%; height: 640px; border: 0; display: block; background: #0d1117; }
.sim-caption { color: var(--muted); font-size: 0.88rem; margin-top: 0.7rem; }
.cite-ref { text-decoration: none; font-weight: 600; }
.references-list { padding-left: 1.5rem; }
.references-list li { margin-bottom: 0.65rem; font-size: 0.93rem; }
footer { margin-top: 3rem; padding-top: 1.25rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.85rem; text-align: center; }
"##;

/// Deterministic external JavaScript staged at `papers/output/html/paper-embed.js` and `docs/papers/paper-embed.js`.
pub(super) const PAPER_EMBED_JS: &str = r#"'use strict';
// OxidizeMath Interactive Paper Sandbox Controller
// Enforces at most ONE active WebGL simulation iframe per document to prevent WebGL context loss.
(function initOxidizePaperSandboxes() {
  const HOSTED_MATH_EXPLORER_URL = 'https://fderuiter.github.io/OxidizeMath/index.html';
  let activeFigure = null;

  function announce(message) {
    const live = document.getElementById('paper-a11y-status');
    if (live) {
      live.textContent = message;
    }
  }

  function buildEmbedHash(figure) {
    const tab = (figure.getAttribute('data-tab') || '').trim();
    const tool = (figure.getAttribute('data-tool') || '').trim();
    const preset = (figure.getAttribute('data-preset') || '').trim();
    const state = (figure.getAttribute('data-state') || '').trim();

    const params = [];
    if (tab) params.push('tab=' + encodeURIComponent(tab));
    if (tool) params.push('tool=' + encodeURIComponent(tool));
    if (preset && preset !== 'default') params.push('preset=' + encodeURIComponent(preset));
    if (state) params.push('state=' + encodeURIComponent(state));
    return params.join('&');
  }

  function buildHostedExplorerUrl(figure) {
    const hash = buildEmbedHash(figure);
    return hash ? HOSTED_MATH_EXPLORER_URL + '#' + hash : HOSTED_MATH_EXPLORER_URL;
  }

  function buildSameOriginEmbedUrl(figure) {
    const rawBase = (figure.getAttribute('data-app-base') || '..').trim();
    if (
      !rawBase ||
      rawBase.startsWith('/') ||
      rawBase.includes('//') ||
      !/^[A-Za-z0-9._/-]+$/.test(rawBase)
    ) {
      throw new Error('Refusing non-relative simulation base URL');
    }

    const cleanBase = rawBase.replace(/\/+$/, '');
    const resolved = new URL(cleanBase + '/index.html', window.location.href);
    if (
      (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') ||
      resolved.origin !== window.location.origin
    ) {
      throw new Error('Refusing cross-origin or non-HTTP(S) simulation URL');
    }

    resolved.hash = buildEmbedHash(figure);
    return resolved.href;
  }

  function renderLaunchFallback(figure, viewport, launchBtn, closeBtn) {
    viewport.textContent = '';

    const container = document.createElement('p');
    container.className = 'sim-placeholder';

    const message = document.createElement('span');
    message.textContent =
      'Inline WebAssembly simulation is unavailable from this origin (for example, when opened via file://). ';
    container.appendChild(message);

    const link = document.createElement('a');
    link.className = 'sim-external-link';
    link.href = buildHostedExplorerUrl(figure);
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = 'Open in Hosted Math Explorer';
    container.appendChild(link);

    viewport.appendChild(container);

    if (launchBtn) {
      launchBtn.disabled = false;
      launchBtn.textContent = 'Launch Simulation';
      launchBtn.setAttribute('aria-expanded', 'false');
    }
    if (closeBtn) {
      closeBtn.hidden = true;
    }
    figure.removeAttribute('data-sim-active');
    if (activeFigure === figure) {
      activeFigure = null;
    }
    const title = figure.querySelector('.sim-title')?.textContent || 'OxidizeMath Simulation';
    announce(
      'Inline simulation unavailable for ' +
        title +
        '. Use Open in Hosted Math Explorer link instead.',
    );
  }

  function closeFigure(figure, options) {
    if (!figure) return;
    const wasActive = activeFigure === figure;
    const shouldRestoreFocus = !(options && options.restoreFocus === false);
    const viewport = figure.querySelector('[data-sim-viewport]');
    const launchBtn = figure.querySelector('.sim-launch-btn');
    const closeBtn = figure.querySelector('.sim-close-btn');
    if (viewport) {
      const iframe = viewport.querySelector('iframe');
      if (iframe) {
        iframe.src = 'about:blank';
        iframe.remove();
      }
      viewport.innerHTML =
        '<p class="sim-placeholder">Simulation closed to preserve WebGL contexts. Click Launch Simulation to re-open.</p>';
    }
    if (launchBtn) {
      launchBtn.disabled = false;
      launchBtn.textContent = 'Launch Simulation';
      launchBtn.setAttribute('aria-expanded', 'false');
    }
    if (closeBtn) {
      closeBtn.hidden = true;
    }
    figure.removeAttribute('data-sim-active');
    if (wasActive) {
      activeFigure = null;
      if (shouldRestoreFocus && launchBtn && typeof launchBtn.focus === 'function') {
        launchBtn.focus();
      }
    }
  }

  function launchFigure(figure) {
    if (activeFigure && activeFigure !== figure) {
      closeFigure(activeFigure, { restoreFocus: false });
    }
    const viewport = figure.querySelector('[data-sim-viewport]');
    const launchBtn = figure.querySelector('.sim-launch-btn');
    const closeBtn = figure.querySelector('.sim-close-btn');
    if (!viewport) return;

    let url;
    try {
      url = buildSameOriginEmbedUrl(figure);
    } catch {
      renderLaunchFallback(figure, viewport, launchBtn, closeBtn);
      return;
    }
    viewport.innerHTML = '';

    const iframe = document.createElement('iframe');
    iframe.className = 'sim-iframe';
    iframe.src = url;
    iframe.title = figure.querySelector('.sim-title')?.textContent || 'OxidizeMath Simulation';
    iframe.loading = 'lazy';
    iframe.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-downloads');
    iframe.setAttribute('referrerpolicy', 'no-referrer');
    viewport.appendChild(iframe);

    if (launchBtn) {
      launchBtn.disabled = true;
      launchBtn.textContent = 'Simulation Active';
      launchBtn.setAttribute('aria-expanded', 'true');
    }
    if (closeBtn) {
      closeBtn.hidden = false;
    }
    figure.setAttribute('data-sim-active', 'true');
    activeFigure = figure;
    announce('Launched interactive simulation: ' + iframe.title);
  }

  function wireFigures() {
    const figures = document.querySelectorAll('figure.sim-sandbox');
    figures.forEach((figure) => {
      const launchBtn = figure.querySelector('.sim-launch-btn');
      const closeBtn = figure.querySelector('.sim-close-btn');
      if (launchBtn) {
        launchBtn.addEventListener('click', () => launchFigure(figure));
      }
      if (closeBtn) {
        closeBtn.addEventListener('click', () => {
          closeFigure(figure);
          announce('Closed active simulation sandbox.');
        });
      }
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && activeFigure) {
        closeFigure(activeFigure);
        announce('Closed active simulation sandbox.');
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', wireFigures);
  } else {
    wireFigures();
  }
})();
"#;
