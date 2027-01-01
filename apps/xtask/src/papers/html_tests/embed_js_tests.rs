use super::PAPER_EMBED_JS;

const PAPER_EMBED_URL_HARNESS: &str = r#"
const assert = require('node:assert/strict');
const vm = require('node:vm');
const scriptCode = process.env.PAPER_EMBED_JS;

function makeNode(tag) {
  const attrs = {};
  return {
    tagName: tag.toUpperCase(),
    className: '',
    textContent: '',
    children: [],
    attrs,
    setAttribute(k, v) { attrs[k] = String(v); },
    appendChild(child) { this.children.push(child); return child; },
    remove() {},
  };
}

function runLaunch(
  attrs,
  pageHref = 'https://fderuiter.github.io/OxidizeMath/papers/quantum_mechanics.html',
  options = {},
) {
  const pageUrl = new URL(pageHref);
  let clickHandler = null;
  const createdElements = [];
  const viewportChildren = [];
  let innerHtmlAssignments = 0;
  let innerHtmlValue = '';
  const liveStatus = { textContent: '' };

  const viewport = {
    textContent: 'initial',
    get innerHTML() { return innerHtmlValue; },
    set innerHTML(v) { innerHtmlAssignments += 1; innerHtmlValue = v; viewportChildren.length = 0; },
    querySelector: () => viewportChildren.find((n) => n.tagName === 'IFRAME') || null,
    appendChild(node) { viewportChildren.push(node); return node; },
  };
  const launchBtnAttrs = {};
  const launchBtn = options.archiveCard ? null : {
    disabled: false,
    textContent: 'Launch Simulation',
    setAttribute(k, v) { launchBtnAttrs[k] = String(v); },
    addEventListener(ev, fn) { if (ev === 'click') clickHandler = fn; },
    focus() {},
  };
  const closeBtn = options.archiveCard ? null : { hidden: true, addEventListener() {} };
  const figureAttrs = { ...attrs };
  const figure = {
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(figureAttrs, k) ? figureAttrs[k] : null; },
    setAttribute(k, v) { figureAttrs[k] = String(v); },
    removeAttribute(k) { delete figureAttrs[k]; },
    querySelector(sel) {
      if (sel === '[data-sim-viewport]') return viewport;
      if (sel === '.sim-launch-btn') return launchBtn;
      if (sel === '.sim-close-btn') return closeBtn;
      if (sel === '.sim-title') return { textContent: 'Wave Simulator' };
      return null;
    },
  };
  const sandbox = {
    URL,
    Error,
    encodeURIComponent,
    window: { location: { href: pageUrl.href, origin: pageUrl.origin } },
    document: {
      readyState: 'complete',
      getElementById: (id) => (id === 'paper-a11y-status' ? liveStatus : null),
      querySelectorAll: () => [figure],
      addEventListener() {},
      createElement(tag) {
        const node = makeNode(tag);
        createdElements.push(node);
        return node;
      },
    },
  };
  vm.runInNewContext(scriptCode, sandbox);
  if (clickHandler) clickHandler();
  return {
    createdElements,
    viewportChildren,
    innerHtmlAssignments,
    liveStatus: liveStatus.textContent,
    launchBtn,
    launchBtnAttrs,
    closeBtn,
    figureAttrs,
  };
}

// 1. Valid same-origin HTTP(S) launches create an iframe with expected src.
const okDefault = runLaunch({
  'data-app-base': '..',
  'data-tab': 'quantum',
  'data-tool': 'WavePacketTool',
  'data-state': 'k0=5.0',
});
const okIframe = okDefault.viewportChildren.find((n) => n.tagName === 'IFRAME');
assert.ok(okIframe, 'expected iframe on valid same-origin launch');
assert.equal(
  okIframe.src,
  'https://fderuiter.github.io/OxidizeMath/index.html#tab=quantum&tool=WavePacketTool&state=k0%3D5.0',
);
assert.equal(okDefault.launchBtn.disabled, true);
assert.equal(okDefault.closeBtn.hidden, false);
assert.equal(okDefault.figureAttrs['data-sim-active'], 'true');
assert.match(okDefault.liveStatus, /Launched interactive simulation: Wave Simulator/);

const okTrailingSlash = runLaunch({
  'data-app-base': '../',
  'data-tab': 'chaos',
  'data-tool': 'AttractorPlotter',
});
assert.equal(
  okTrailingSlash.viewportChildren[0].src,
  'https://fderuiter.github.io/OxidizeMath/index.html#tab=chaos&tool=AttractorPlotter',
);

// 2. Malicious data-app-base values never create an iframe and render DOM-safe fallback without innerHTML.
for (const badBase of [
  'javascript:alert(1)',
  'data:text/html,<script>alert(1)</script>',
  'https://evil.example',
  '//evil.example',
  '/absolute/path',
  '..\\evil',
  '  ',
]) {
  const res = runLaunch({ 'data-app-base': badBase, 'data-tab': 'quantum' });
  assert.equal(
    res.createdElements.some((n) => n.tagName === 'IFRAME'),
    false,
    `must never create iframe for ${badBase}`,
  );
  assert.equal(res.innerHtmlAssignments, 0, `fallback must not use innerHTML for ${badBase}`);
  assert.equal(res.launchBtn.disabled, false);
  assert.equal(res.launchBtnAttrs['aria-expanded'], 'false');
  assert.equal(res.closeBtn.hidden, true);
  assert.equal(res.figureAttrs['data-sim-active'], undefined);
  const link = res.createdElements.find((n) => n.tagName === 'A');
  assert.ok(link, `expected hosted fallback link for ${badBase}`);
  assert.equal(link.href, 'https://fderuiter.github.io/OxidizeMath/index.html#tab=quantum');
  assert.equal(link.target, '_blank');
  assert.equal(link.rel, 'noopener noreferrer');
  assert.match(res.liveStatus, /Inline simulation unavailable/);
}

// 3. file:// launches do not throw uncaught exceptions and render hosted-explorer fallback link.
const fileRes = runLaunch(
  {
    'data-app-base': '..',
    'data-tab': 'quantum',
    'data-tool': 'WavePacketTool',
    'data-preset': 'tunneling',
    'data-state': 'k0=5.0',
  },
  'file:///tmp/papers/quantum.html',
);
assert.equal(fileRes.createdElements.some((n) => n.tagName === 'IFRAME'), false);
assert.equal(fileRes.innerHtmlAssignments, 0);
assert.equal(fileRes.launchBtn.disabled, false);
assert.equal(fileRes.closeBtn.hidden, true);
assert.equal(fileRes.figureAttrs['data-sim-active'], undefined);
const fileLink = fileRes.createdElements.find((n) => n.tagName === 'A');
assert.ok(fileLink, 'expected hosted fallback link on file://');
assert.equal(
  fileLink.href,
  'https://fderuiter.github.io/OxidizeMath/index.html#tab=quantum&tool=WavePacketTool&preset=tunneling&state=k0%3D5.0',
);
assert.equal(fileLink.target, '_blank');
assert.equal(fileLink.rel, 'noopener noreferrer');
assert.equal(fileLink.textContent, 'Open in Hosted Math Explorer');
assert.match(fileRes.liveStatus, /Inline simulation unavailable for Wave Simulator/);

// 4. Default preset is omitted on file:// fallback hash.
const fileDefaultPreset = runLaunch(
  {
    'data-app-base': '..',
    'data-tab': 'quantum',
    'data-tool': 'WaveSimulator',
    'data-preset': 'default',
  },
  'file:///tmp/papers/quantum.html',
);
const defaultPresetLink = fileDefaultPreset.createdElements.find((n) => n.tagName === 'A');
assert.equal(
  defaultPresetLink.href,
  'https://fderuiter.github.io/OxidizeMath/index.html#tab=quantum&tool=WaveSimulator',
);

// 5. Archive cards without .sim-launch-btn wire cleanly without errors.
const archiveRes = runLaunch(
  { 'data-tab': 'quantum', 'data-tool': 'WaveSimulator' },
  'file:///tmp/archive/html/quantum_mechanics.html',
  { archiveCard: true },
);
assert.equal(archiveRes.createdElements.length, 0);
"#;

#[test]
fn test_paper_embed_js_build_same_origin_embed_url_validation() {
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(PAPER_EMBED_URL_HARNESS)
        .env("PAPER_EMBED_JS", PAPER_EMBED_JS)
        .output()
        .expect("node must be available to verify PAPER_EMBED_JS");
    assert!(
        output.status.success(),
        "paper-embed.js URL validation harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
