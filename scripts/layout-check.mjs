import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

const VIEWPORTS = [
  { name: '1920x1080', width: 1920, height: 1080 },
  { name: '1440x900', width: 1440, height: 900 },
  { name: '1280x720', width: 1280, height: 720 },
  { name: '1024x768', width: 1024, height: 768 },
  { name: '768x1024', width: 768, height: 1024 },
  { name: '390x844', width: 390, height: 844 },
  { name: '844x390', width: 844, height: 390 },
];

/**
 * Intentional overlaps explicitly whitelisted per spec:
 * - #globe-container sits beneath all UI chrome
 * - #layout-scrim sits beneath active tablet/phone drawers and sheets
 * - #globe-tooltip floats intentionally above #globe-container (never above panels/bars)
 */
const WHITELISTED_BACKGROUND_IDS = new Set(['globe-container', 'layout-scrim']);

/**
 * Independent UI chrome & surface elements audited for unintentional pairwise overlaps
 * and viewport clipping. Ancestor/descendant pairs are handled cleanly via DOM contains().
 */
const AUDITED_SURFACE_SELECTORS = [
  '#nav-events-btn',
  '#nav-near-btn',
  '#nav-layers-btn',
  '#nav-lab-btn',
  '#nav-lang-btn',
  '#nav-credits-btn',
  '#perf-overlay',
  '#left-dock',
  '#right-dock',
  '#legend-strip',
  '#weather-timebar',
  '#credits-bar',
  '#credits-popover',
  '#near-toast-region',
  '#globe-tooltip',
];

const INTERNAL_CHROME_GROUPS = [
  ['#nav-events-btn', '#perf-overlay', '#nav-near-btn', '#nav-layers-btn', '#nav-lab-btn', '#nav-lang-btn', '#nav-credits-btn'],
  ['#tab-btn-layers', '#tab-btn-details', '#tab-btn-lab', '#tab-btn-near', '#right-dock-close'],
  ['#time-play', '#time-prev', '#time-range-slider', '#time-next', '#time-speed'],
];

const PHONE_TOUCH_TARGET_SELECTORS = [
  '#nav-events-btn',
  '#nav-near-btn',
  '#nav-layers-btn',
  '#nav-lab-btn',
  '#nav-lang-btn',
  '#nav-credits-btn',
  '#left-sheet-close',
  '#right-sheet-close',
  '#right-dock-close',
  '#left-dock-collapse',
  '.snap-btn',
  '.dock-tab',
  '#time-play',
  '#time-speed',
  '.near-action-btn',
  '.near-radius-btn',
  '.near-lang-btn',
  '.detail-back-btn',
  '.seg-mini-btn',
];

function parseArgs(argv) {
  const opts = {
    url: process.env.LAYOUT_CHECK_URL || 'http://localhost:5173/',
    screenshotsDir: null,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--url' && argv[i + 1]) {
      opts.url = argv[++i];
    } else if (argv[i] === '--screenshots' && argv[i + 1]) {
      opts.screenshotsDir = argv[++i];
    }
  }
  return opts;
}

function resolveBrowserExecutable() {
  const candidates = [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ].filter(Boolean);

  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

async function waitForTransitions(page, settleMs = 120) {
  await page.evaluate(async () => {
    const targets = document.querySelectorAll('.dock-panel, .layout-scrim, #bottom-dock, #top-bar');
    const anims = [];
    for (const el of targets) {
      if (typeof el.getAnimations === 'function') {
        anims.push(...el.getAnimations());
      }
    }
    if (anims.length > 0) {
      await Promise.race([
        Promise.allSettled(anims.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 1200)),
      ]);
    }
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  });
  if (settleMs > 0) {
    await page.waitForTimeout(settleMs);
  }
}

async function auditCurrentState(page, vp, stateKey) {
  return page.evaluate(
    ({
      vw,
      vh,
      surfaceSelectors,
      chromeGroups,
      touchSelectors,
      whitelistedIds,
      stateId,
    }) => {
      const violations = [];
      const TOLERANCE = 1.5;

      function isElementTrulyVisible(el) {
        if (!el || el.hidden || el.hasAttribute('inert')) return false;
        if (el.closest('[inert], [hidden]')) return false;
        const st = window.getComputedStyle(el);
        if (
          st.display === 'none' ||
          st.visibility === 'hidden' ||
          parseFloat(st.opacity || '1') < 0.05
        ) {
          return false;
        }
        const rect = el.getBoundingClientRect();
        return rect.width >= 1 && rect.height >= 1;
      }

      function rectOverlap(a, b) {
        const ix = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        const iy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        if (ix <= TOLERANCE || iy <= TOLERANCE) return null;
        return { w: Math.round(ix), h: Math.round(iy) };
      }

      const visibleSurfaces = [];
      for (const sel of surfaceSelectors) {
        const el = document.querySelector(sel);
        if (!el || !isElementTrulyVisible(el)) continue;
        if (whitelistedIds.includes(el.id)) continue;
        const r = el.getBoundingClientRect();
        visibleSurfaces.push({
          sel,
          id: el.id || sel,
          el,
          rect: {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
            width: r.width,
            height: r.height,
          },
        });
      }

      // 1. Viewport clipping check on every visible audited surface
      for (const item of visibleSurfaces) {
        const r = item.rect;
        if (
          r.left < -TOLERANCE ||
          r.top < -TOLERANCE ||
          r.right > vw + TOLERANCE ||
          r.bottom > vh + TOLERANCE
        ) {
          violations.push({
            kind: 'clip',
            target: item.sel,
            detail: `extends outside ${vw}x${vh}: [${Math.round(r.left)}, ${Math.round(r.top)}, ${Math.round(r.right)}, ${Math.round(r.bottom)}]`,
          });
        }
      }

      // 2. Pairwise overlap check between all visible independent surfaces
      for (let i = 0; i < visibleSurfaces.length; i++) {
        for (let j = i + 1; j < visibleSurfaces.length; j++) {
          const a = visibleSurfaces[i];
          const b = visibleSurfaces[j];
          if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
          const ov = rectOverlap(a.rect, b.rect);
          if (ov) {
            violations.push({
              kind: 'overlap',
              target: `${a.sel} <-> ${b.sel}`,
              detail: `overlap ${ov.w}x${ov.h}px`,
            });
          }
        }
      }

      // 3. Internal control-group overlap & clipping check
      for (const group of chromeGroups) {
        const items = [];
        for (const sel of group) {
          const el = document.querySelector(sel);
          if (!el || !isElementTrulyVisible(el)) continue;
          const r = el.getBoundingClientRect();
          items.push({ sel, el, rect: r });
          if (
            r.left < -TOLERANCE ||
            r.top < -TOLERANCE ||
            r.right > vw + TOLERANCE ||
            r.bottom > vh + TOLERANCE
          ) {
            violations.push({
              kind: 'control-clip',
              target: sel,
              detail: `control clipped outside ${vw}x${vh}: [${Math.round(r.left)}, ${Math.round(r.top)}, ${Math.round(r.right)}, ${Math.round(r.bottom)}]`,
            });
          }
        }
        for (let i = 0; i < items.length; i++) {
          for (let j = i + 1; j < items.length; j++) {
            const a = items[i];
            const b = items[j];
            if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
            const ov = rectOverlap(a.rect, b.rect);
            if (ov) {
              violations.push({
                kind: 'control-overlap',
                target: `${a.sel} <-> ${b.sel}`,
                detail: `overlap ${ov.w}x${ov.h}px`,
              });
            }
          }
        }
      }

      // 4. Verify external link prohibition
      const anchorCount = document.querySelectorAll('a[href]').length;
      if (anchorCount > 0) {
        violations.push({
          kind: 'external-link',
          target: 'a[href]',
          detail: `found ${anchorCount} anchor tags in DOM`,
        });
      }

      // 5. Verify phone touch target size >= 44px on phone-portrait and phone-landscape
      const layoutMode = document.documentElement.dataset.layoutMode || 'desktop';
      if (layoutMode === 'phone-portrait' || layoutMode === 'phone-landscape') {
        for (const sel of touchSelectors) {
          for (const el of document.querySelectorAll(sel)) {
            if (!isElementTrulyVisible(el)) continue;
            const r = el.getBoundingClientRect();
            if (r.width < 43.5 || r.height < 43.5) {
              violations.push({
                kind: 'touch-target',
                target: el.id ? `#${el.id}` : sel,
                detail: `size ${Math.round(r.width)}x${Math.round(r.height)}px < 44x44px`,
              });
            }
          }
        }
      }

      // 6. Verify single-surface mutual exclusion on tablet/phone
      if (layoutMode !== 'desktop') {
        const leftOpen = isElementTrulyVisible(document.getElementById('left-dock'));
        const rightOpen = isElementTrulyVisible(document.getElementById('right-dock'));
        if (leftOpen && rightOpen) {
          violations.push({
            kind: 'mutual-exclusion',
            target: '#left-dock <-> #right-dock',
            detail: `both docks visible simultaneously in ${layoutMode} mode`,
          });
        }
      }

      // 7. Verify default state keeps perf overlay hidden
      if (stateId === 'a') {
        const perfVis = isElementTrulyVisible(document.getElementById('perf-overlay'));
        if (perfVis) {
          violations.push({
            kind: 'perf-default-visible',
            target: '#perf-overlay',
            detail: 'dev perf overlay must be hidden by default on load',
          });
        }
      }

      return {
        layoutMode,
        visibleCount: visibleSurfaces.length,
        visibleIds: visibleSurfaces.map((v) => v.sel),
        violations,
      };
    },
    {
      vw: vp.width,
      vh: vp.height,
      surfaceSelectors: AUDITED_SURFACE_SELECTORS,
      chromeGroups: INTERNAL_CHROME_GROUPS,
      touchSelectors: PHONE_TOUCH_TARGET_SELECTORS,
      whitelistedIds: Array.from(WHITELISTED_BACKGROUND_IDS),
      stateId: stateKey,
    },
  );
}

async function runStateChecksForViewport(browser, vp, opts) {
  const context = await browser.newContext({
    viewport: { width: vp.width, height: vp.height },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await page.goto(opts.url, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__disasterGlobeBench), { timeout: 20000 });
  // Wait for weather manifest & events to hydrate
  await page.waitForFunction(
    () => {
      const tb = document.getElementById('weather-timebar');
      const list = document.getElementById('event-list');
      return tb && !tb.hidden && list && list.querySelectorAll('.event-row').length > 0;
    },
    { timeout: 20000 },
  );
  await waitForTransitions(page, 400);

  const results = [];

  async function record(stateKey, label) {
    await waitForTransitions(page, 260);
    const audit = await auditCurrentState(page, vp, stateKey);
    if (opts.screenshotsDir) {
      await page.screenshot({
        path: path.join(opts.screenshotsDir, `${vp.name}_${stateKey}.png`),
      });
    }
    results.push({ viewport: vp.name, state: stateKey, label, ...audit });
  }

  // (a) Default on load
  await record('a', 'default on load');

  // (b) Layers open with all 5 weather layers ON and legends visible
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setWeatherLayer('wind', true);
    b.setWeatherLayer('temp', true);
    b.setWeatherLayer('clouds', true);
    b.setWeatherLayer('precip', true);
    b.setWeatherLayer('pressure', true);
    b.setLayersPanelOpen(true);
    if (b.getLayoutState().mode === 'phone-portrait') {
      b.setPhoneSnap('half');
    }
  });
  await record('b', 'Layers open + all layers + legends');

  // (c) Event list open + cyclone selected with detail panel & model-track table
  // Switch time range to 30d to ensure active/recent cyclone (e.g., XAVIER-26) is loaded
  await page.evaluate(async () => {
    const b = window.__disasterGlobeBench;
    const mode = b.getLayoutState().mode;
    if (mode !== 'desktop') {
      b.setLeftDockOpen(true);
    }
  });
  await waitForTransitions(page, 340);
  const range30d = page.locator('#time-range-group button[data-range="30d"]');
  if (await range30d.isVisible()) {
    await range30d.click();
    await page.waitForTimeout(700);
  }
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setWeatherLayer('clouds', false);
    b.setWeatherLayer('precip', false);
    b.setWeatherLayer('pressure', false);
    const picked = b.selectEventByType('cyclone') || b.selectEventByType('earthquake');
    if (picked && b.getLayoutState().mode === 'desktop') {
      b.setLeftDockOpen(true);
    }
    if (b.getLayoutState().mode === 'phone-portrait') {
      b.setPhoneSnap('half');
    }
  });
  await page.waitForTimeout(500);
  await record('c', 'Event list + cyclone details + model-track table');

  // (d) Model Lab open (including SE Asia ML Training Report section)
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setModelLabOpen(true);
    if (b.getLayoutState().mode === 'phone-portrait') {
      b.setPhoneSnap('full');
    }
  });
  await page.waitForTimeout(700);
  await record('d', 'Model Lab + Training Report open');
  const trainingUiCheck = await page.evaluate(() => {
    const sec = document.getElementById('training-report-section');
    const driftSec = document.getElementById('drift-monitor-section');
    const stationSec = document.getElementById('station-check-section');
    const body = document.getElementById('model-lab-body');
    const dock = document.getElementById('right-dock');
    if (!sec || !driftSec || !stationSec || !body || !dock) {
      return {
        hasSection: Boolean(sec),
        hasDrift: Boolean(driftSec),
        hasStationCheck: Boolean(stationSec),
        overflowsRightDock: false,
      };
    }
    const dockRect = dock.getBoundingClientRect();
    stationSec.scrollIntoView({ block: 'start' });
    const stationRect = stationSec.getBoundingClientRect();
    driftSec.scrollIntoView({ block: 'start' });
    const driftRect = driftSec.getBoundingClientRect();
    sec.scrollIntoView({ block: 'start' });
    const secRect = sec.getBoundingClientRect();
    return {
      hasSection: true,
      hasDrift: true,
      hasStationCheck: true,
      overflowsRightDock:
        secRect.right > dockRect.right + 2 ||
        secRect.left < dockRect.left - 2 ||
        driftRect.right > dockRect.right + 2 ||
        driftRect.left < dockRect.left - 2 ||
        stationRect.right > dockRect.right + 2 ||
        stationRect.left < dockRect.left - 2,
    };
  });
  if (
    !trainingUiCheck.hasSection ||
    !trainingUiCheck.hasDrift ||
    !trainingUiCheck.hasStationCheck ||
    trainingUiCheck.overflowsRightDock
  ) {
    results[results.length - 1].violations.push({
      kind: 'training-report-layout',
      target: '#training-report-section',
      detail: `Training report, drift monitor, or station check missing or overflows #right-dock: ${JSON.stringify(trainingUiCheck)}`,
    });
  }

  // (e) Everything open at once (desktop: left + wide Lab + all 5 layers + legends + perf F;
  //     phone-portrait: also verify peek snap with timebar above sheet)
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setWeatherLayer('wind', true);
    b.setWeatherLayer('temp', true);
    b.setWeatherLayer('clouds', true);
    b.setWeatherLayer('precip', true);
    b.setWeatherLayer('pressure', true);
    b.setOverlayVisible(true);
    if (b.getLayoutState().mode === 'desktop') {
      b.setLeftDockOpen(true);
      b.setModelLabOpen(true);
    } else if (b.getLayoutState().mode === 'phone-portrait') {
      b.setLayersPanelOpen(true);
      b.setPhoneSnap('peek');
    } else {
      b.setModelLabOpen(true);
    }
  });
  await waitForTransitions(page, 300);
  await record('e', 'Everything open at once');

  // (f) FPS overlay toggled via real F key (close panels cleanly on mobile/tablet, test F key toggle)
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setOverlayVisible(false);
    b.setWeatherLayer('clouds', false);
    b.setWeatherLayer('precip', false);
    b.setWeatherLayer('pressure', false);
    b.closeRightDock();
    if (b.getLayoutState().mode !== 'desktop') {
      b.setLeftDockOpen(false);
    }
  });
  await waitForTransitions(page, 200);
  // Press Escape first to ensure focus is not trapped in an input, then press F
  await page.keyboard.press('f');
  await waitForTransitions(page, 250);
  const perfNowVisible = await page.evaluate(() => {
    const el = document.getElementById('perf-overlay');
    return Boolean(el && !el.hidden);
  });
  await record('f', 'FPS overlay on (F key)');
  if (!perfNowVisible) {
    results[results.length - 1].violations.push({
      kind: 'perf-toggle-failed',
      target: '#perf-overlay',
      detail: 'pressing F did not open #perf-overlay',
    });
  }

  // Turn off perf overlay via F key again
  await page.keyboard.press('f');
  await waitForTransitions(page, 180);

  // (g) Point-probe tooltip while hovering near panels + verify hiding when pointer moves over a panel
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.flyTo(15, -155, 1.9);
    if (b.getLayoutState().mode === 'desktop') {
      b.setLeftDockOpen(true);
      b.setLayersPanelOpen(true);
    } else {
      b.closeRightDock();
      b.setLeftDockOpen(false);
    }
  });
  await waitForTransitions(page, 300);

  // Sample near right edge of free space (close to Layers dock / right viewport edge)
  const probeOutcome = await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    const free = b.getLayoutState().freeRect;
    // Try near right edge, then near bottom edge, then center of free space
    const candidates = [
      [Math.round(free.right - 22), Math.round(free.top + free.height * 0.45)],
      [Math.round(free.left + free.width * 0.5), Math.round(free.bottom - 24)],
      [Math.round(free.left + free.width * 0.5), Math.round(free.top + free.height * 0.5)],
    ];
    for (const [cx, cy] of candidates) {
      if (b.probeAt(cx, cy)) {
        return { shown: true, cx, cy };
      }
    }
    return { shown: false };
  });
  await record('g', 'Point-probe tooltip near panels');
  if (!probeOutcome.shown) {
    results[results.length - 1].violations.push({
      kind: 'tooltip-missing',
      target: '#globe-tooltip',
      detail: 'could not trigger point-probe tooltip on globe surface in free space',
    });
  }

  // Verify moving pointer over a panel immediately dismisses the tooltip
  const tooltipHiddenOverPanel = await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    // Probe at top-bar (y = 14) which is inside UI
    b.probeAt(40, 14);
    const tip = document.getElementById('globe-tooltip');
    return Boolean(!tip || tip.hidden);
  });
  if (!tooltipHiddenOverPanel) {
    results[results.length - 1].violations.push({
      kind: 'tooltip-stuck-over-ui',
      target: '#globe-tooltip',
      detail: 'tooltip remained visible when pointer moved over UI surface',
    });
  }

  // (h) Near Me tab / phone sheet open with location set, radius ring, hazard cards & 5-day SVG chart
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setNearLocation({
      lat: 21.024,
      lon: 105.841,
      source: 'city',
      label: 'Hanoi (Hà Nội), VN',
      updatedAtMs: Date.now(),
    });
    b.setNearMeOpen(true);
    if (b.getLayoutState().mode === 'phone-portrait') {
      b.setPhoneSnap('half');
    }
  });
  await page.waitForTimeout(350);
  await record('h', 'Near me tab/sheet open with location + weather chart');

  // Clear Near Me location cleanly before Change Over Time + Auto Contrast check
  await page.evaluate(() => {
    window.__disasterGlobeBench.setNearLocation(null);
  });

  // (i) Layers open with Change Over Time (+24h vs +00h) + Auto (2–98%) Contrast + diverging legend
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setTimePosition(8); // +24h on 3h GFS
    b.setContrastMode('auto');
    b.setChangeOverTime(true, 'temp', 'start', 0.82);
    b.setLayersPanelOpen(true);
    if (b.getLayoutState().mode === 'phone-portrait') {
      b.setPhoneSnap('half');
    }
  });
  await page.waitForTimeout(450);
  await record('i', 'Change over time + Auto contrast + diverging legend');
  const changeUiCheck = await page.evaluate(() => {
    const refBtns = document.querySelectorAll('.change-ref-segmented button[data-change-ref]').length;
    const contrastActive = document.querySelector('button[data-contrast="auto"].is-active');
    const divTicks = document.querySelector('[data-ticks-for="diverging"]');
    return {
      refBtns,
      contrastAutoActive: Boolean(contrastActive),
      hasDivTicks: Boolean(divTicks && divTicks.children.length === 3),
    };
  });
  if (changeUiCheck.refBtns !== 3 || !changeUiCheck.contrastAutoActive || !changeUiCheck.hasDivTicks) {
    results[results.length - 1].violations.push({
      kind: 'change-contrast-ui',
      target: '#layers-body',
      detail: `expected 3 ref buttons, active auto contrast, and 3 diverging ticks; got ${JSON.stringify(changeUiCheck)}`,
    });
  }

  // Restore normal mode cleanly before credits Escape check
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setChangeOverTime(false);
    b.setContrastMode('fixed');
    b.setTimePosition(0);
  });

  // Verify Escape closes top-most panel/popover and restores focus cleanly
  await page.evaluate(() => {
    const b = window.__disasterGlobeBench;
    b.setCreditsOpen(true);
  });
  await waitForTransitions(page, 180);
  const creditsAudit = await auditCurrentState(page, vp, 'credits');
  const hasEra5Credit = await page.evaluate(() => {
    const pop = document.getElementById('credits-popover');
    return Boolean(
      pop &&
        !pop.hidden &&
        pop.textContent &&
        pop.textContent.includes('Contains modified Copernicus Climate Change Service information'),
    );
  });
  if (!hasEra5Credit) {
    creditsAudit.violations.push({
      kind: 'era5-attribution-missing',
      target: '#credits-popover',
      detail: 'Required Copernicus ERA5 attribution wording missing from #credits-popover',
    });
  }
  if (creditsAudit.violations.length > 0) {
    results.push({
      viewport: vp.name,
      state: 'credits',
      label: 'Credits popover open',
      ...creditsAudit,
    });
  }
  await page.keyboard.press('Escape');
  await waitForTransitions(page, 150);
  const creditsClosedAfterEsc = await page.evaluate(() => {
    const el = document.getElementById('credits-popover');
    return Boolean(el && el.hidden);
  });
  if (!creditsClosedAfterEsc) {
    results[results.length - 1].violations.push({
      kind: 'a11y-escape',
      target: '#credits-popover',
      detail: 'Escape did not close credits popover',
    });
  }

  if (pageErrors.length > 0) {
    results[results.length - 1].violations.push({
      kind: 'page-error',
      target: 'window',
      detail: pageErrors.join('; '),
    });
  }

  await context.close();
  return results;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.screenshotsDir) {
    fs.mkdirSync(opts.screenshotsDir, { recursive: true });
  }

  const executablePath = resolveBrowserExecutable();
  const browser = await chromium.launch({
    headless: true,
    executablePath,
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });

  const allResults = [];
  try {
    for (const vp of VIEWPORTS) {
      const vpResults = await runStateChecksForViewport(browser, vp, opts);
      allResults.push(...vpResults);
    }
  } finally {
    await browser.close();
  }

  let totalViolations = 0;
  for (const r of allResults) {
    const status = r.violations.length === 0 ? 'PASS' : 'FAIL';
    console.log(
      `[${status}] ${r.viewport.padEnd(9)} (${r.layoutMode.padEnd(15)}) state (${r.state}) ${r.label} — ${r.violations.length} violation(s)`,
    );
    for (const v of r.violations) {
      totalViolations++;
      console.log(`       - [${v.kind}] ${v.target}: ${v.detail}`);
    }
  }

  if (opts.screenshotsDir) {
    fs.writeFileSync(
      path.join(opts.screenshotsDir, 'layout-check-report.json'),
      JSON.stringify({ totalChecks: allResults.length, totalViolations, results: allResults }, null, 2),
    );
  }

  console.log(
    `\nSummary: ${allResults.length - allResults.filter((r) => r.violations.length > 0).length}/${allResults.length} viewport×state checks passed, ${totalViolations} total violation(s).`,
  );

  if (totalViolations > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('layout:check failed:', err);
  process.exitCode = 1;
});
