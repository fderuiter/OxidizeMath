'use strict';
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
