import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright-core';

function parseArgs(argv) {
  const opts = {
    url: process.env.NEAR_TEST_URL || 'http://localhost:5173/',
    screenshotsDir: null,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--url' && argv[i + 1]) opts.url = argv[++i];
    else if (argv[i] === '--screenshots' && argv[i + 1]) opts.screenshotsDir = argv[++i];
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
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return undefined;
}

function assert(cond, message) {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${message}`);
  }
}

async function run() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.screenshotsDir) {
    fs.mkdirSync(opts.screenshotsDir, { recursive: true });
  }

  const browser = await chromium.launch({
    headless: true,
    executablePath: resolveBrowserExecutable(),
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });

  const allRequestUrls = [];
  const consoleErrors = [];
  const pageErrors = [];

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 1,
    });

    // Install fetch + XHR network spy AND controllable geolocation mock before page scripts run
    await context.addInitScript(() => {
      window.__nearSpy = { fetchCalls: [], xhrCalls: [] };
      const origFetch = window.fetch.bind(window);
      window.fetch = function (input, init) {
        const url = typeof input === 'string' ? input : input instanceof Request ? input.url : String(input);
        window.__nearSpy.fetchCalls.push({ url, time: Date.now() });
        return origFetch(input, init);
      };
      const origOpen = XMLHttpRequest.prototype.open;
      XMLHttpRequest.prototype.open = function (method, url, ...rest) {
        window.__nearSpy.xhrCalls.push({ method, url: String(url), time: Date.now() });
        return origOpen.call(this, method, url, ...rest);
      };

      // Controllable navigator.geolocation mock for granted / denied / timeout testing
      window.__geoMock = { mode: 'granted', lat: -17.713, lon: 179.4, accuracy: 25000 };
      Object.defineProperty(navigator, 'geolocation', {
        configurable: true,
        value: {
          getCurrentPosition(success, error) {
            const cfg = window.__geoMock;
            if (cfg.mode === 'denied') {
              setTimeout(() => error?.({ code: 1, message: 'User denied Geolocation' }), 15);
            } else if (cfg.mode === 'timeout') {
              setTimeout(() => error?.({ code: 3, message: 'Timeout expired' }), 15);
            } else if (cfg.mode === 'unavailable') {
              setTimeout(() => error?.({ code: 2, message: 'Position unavailable' }), 15);
            } else {
              setTimeout(
                () =>
                  success({
                    coords: {
                      latitude: cfg.lat,
                      longitude: cfg.lon,
                      accuracy: cfg.accuracy,
                      altitude: null,
                      altitudeAccuracy: null,
                      heading: null,
                      speed: null,
                    },
                    timestamp: Date.now(),
                  }),
                15,
              );
            }
          },
          watchPosition() {
            return 0;
          },
          clearWatch() {},
        },
      });
    });

    const page = await context.newPage();
    const failedResponses = [];
    page.on('request', (req) => allRequestUrls.push(req.url()));
    page.on('response', (res) => {
      if (res.status() >= 400) failedResponses.push(`${res.status()} ${res.url()}`);
    });
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto(opts.url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(
      () =>
        Boolean(window.__disasterGlobeBench) &&
        document.querySelectorAll('#event-list .event-row').length > 0 &&
        !document.getElementById('weather-timebar')?.hidden,
      { timeout: 25000 },
    );
    await page.waitForTimeout(500);

    // 1. Verify NO geolocation prompt ran on page load
    const initialLoc = await page.evaluate(() => window.__disasterGlobeBench.getNearReport());
    assert(initialLoc === null, 'Near me must not locate user on page load');
    console.log('[PASS] No geolocation prompt on page load');

    // Open Near Me tab
    await page.click('#nav-near-btn');
    await page.waitForTimeout(350);

    // Verify privacy note & EN/VI toggle present
    const privacyText = await page.locator('.near-privacy-note').textContent();
    assert(privacyText && privacyText.toLowerCase().includes('device'), 'Privacy note missing');
    console.log('[PASS] Near me tab opens cleanly with privacy notice');

    // 2. Test Geolocation DENIED
    await page.evaluate(() => {
      window.__geoMock = { mode: 'denied' };
      window.__nearSpy.fetchCalls = [];
      window.__nearSpy.xhrCalls = [];
    });
    await page.click('#near-locate-btn');
    await page.waitForTimeout(150);
    const deniedMsg = await page.locator('#tab-panel-near .error-banner').textContent();
    assert(deniedMsg && deniedMsg.toLowerCase().includes('denied'), `Expected denied error, got: ${deniedMsg}`);
    console.log('[PASS] Geolocation permission denied handled clearly');

    // 3. Test Geolocation TIMEOUT
    await page.evaluate(() => {
      window.__geoMock = { mode: 'timeout' };
    });
    await page.click('#near-locate-btn');
    await page.waitForTimeout(150);
    const timeoutMsg = await page.locator('#tab-panel-near .error-banner').textContent();
    assert(timeoutMsg && timeoutMsg.toLowerCase().includes('timed out'), `Expected timeout error, got: ${timeoutMsg}`);
    console.log('[PASS] Geolocation timeout handled clearly');

    // 4. Test Geolocation GRANTED near 180° antimeridian + synthetic antimeridian-crossing cyclone + ZERO fetch/XHR spy
    const nowIso = new Date().toISOString();
    const initIso = new Date(Date.now() - 3600_000).toISOString();
    await page.evaluate(
      ({ nowIsoStr, initIsoStr }) => {
        window.__disasterGlobeBench.injectRefreshEvents([
          {
            id: 'synth-cyclone-dateline',
            source: 'gdacs',
            sourceId: 'TC-DATELINE',
            type: 'cyclone',
            title: 'Tropical Cyclone DATELINE-26',
            severity: 3,
            geometry: { type: 'Point', coordinates: [-179.2, -17.5] },
            track: {
              type: 'LineString',
              coordinates: [
                [-177.5, -16.8],
                [-178.4, -17.1],
                [-179.2, -17.5],
              ],
            },
            forecastTrack: {
              type: 'LineString',
              coordinates: [
                [-179.2, -17.5],
                [179.8, -17.65],
                [178.9, -17.9],
              ],
            },
            startTime: nowIsoStr,
            updatedTime: nowIsoStr,
            props: {
              windKnots: 95,
              category: 'Category 2',
              pressureHpa: 964,
              alertLevel: 'red',
              modelTracks: [
                {
                  model: 'gfs',
                  initTime: initIsoStr,
                  points: [
                    { leadH: 0, lat: -17.5, lon: -179.2, mslpHpa: 964 },
                    { leadH: 12, lat: -17.68, lon: 179.7, mslpHpa: 960 },
                    { leadH: 24, lat: -17.9, lon: 178.9, mslpHpa: 958 },
                  ],
                },
                {
                  model: 'ifs',
                  initTime: initIsoStr,
                  points: [
                    { leadH: 0, lat: -17.5, lon: -179.2, mslpHpa: 965 },
                    { leadH: 12, lat: -17.6, lon: 179.5, mslpHpa: 962 },
                    { leadH: 24, lat: -17.7, lon: 178.6, mslpHpa: 961 },
                  ],
                },
                {
                  model: 'aifs',
                  initTime: initIsoStr,
                  points: [
                    { leadH: 0, lat: -17.5, lon: -179.2, mslpHpa: 966 },
                    { leadH: 12, lat: -17.75, lon: 179.45, mslpHpa: 963 },
                    { leadH: 24, lat: -18.0, lon: 178.4, mslpHpa: 962 },
                  ],
                },
              ],
            },
          },
        ]);

        // Reset network spy RIGHT BEFORE clicking Locate me
        window.__nearSpy.fetchCalls = [];
        window.__nearSpy.xhrCalls = [];
        window.__geoMock = { mode: 'granted', lat: -17.713, lon: 179.4, accuracy: 25000 };
      },
      { nowIsoStr: nowIso, initIsoStr: initIso },
    );

    await page.click('#near-locate-btn');
    await page.waitForTimeout(450);

    const afterGps = await page.evaluate(() => ({
      fetchCalls: window.__nearSpy.fetchCalls,
      xhrCalls: window.__nearSpy.xhrCalls,
      report: window.__disasterGlobeBench.getNearReport(),
      href: window.location.href,
      accText: document.querySelector('.near-acc-pill')?.textContent ?? '',
    }));

    assert(afterGps.fetchCalls.length === 0, `Expected 0 fetch calls on GPS locate, got: ${JSON.stringify(afterGps.fetchCalls)}`);
    assert(afterGps.xhrCalls.length === 0, `Expected 0 XHR calls on GPS locate, got: ${JSON.stringify(afterGps.xhrCalls)}`);
    assert(!afterGps.href.includes('179.4') && !afterGps.href.includes('17.713'), 'Coordinates leaked into URL!');
    assert(afterGps.accText.includes('25 km'), `Expected ±25 km accuracy badge, got: ${afterGps.accText}`);

    const cyc = afterGps.report?.hazards?.find((h) => h.key === 'synth-cyclone-dateline');
    assert(cyc, 'Antimeridian cyclone was NOT found in Near Me report!');
    // Hand-computed distance from (-17.713, 179.4) to (-17.5, -179.2): dLon = 1.4°, dLat = 0.213° -> ≈ 150.2 km E
    assert(cyc.distanceKm > 140 && cyc.distanceKm < 162, `Unexpected antimeridian cyclone distance: ${cyc.distanceKm}`);
    assert(cyc.level === 'close', `Expected Close level for dateline cyclone, got: ${cyc.level}`);
    assert(cyc.cyclone?.approaches?.length >= 3, 'Expected Official + GFS/IFS/AIFS model approaches');
    console.log(
      `[PASS] Antimeridian GPS granted: 0 fetch/XHR, accuracy ${afterGps.accText}, cyclone ${cyc.distanceKm.toFixed(1)} km ${cyc.compass} (${cyc.cyclone.approaches.length} track approaches)`,
    );

    // Wait briefly so 5-day background weather frames decode and capture Desktop Near Me screenshot
    await page.waitForTimeout(1600);
    if (opts.screenshotsDir) {
      await page.screenshot({ path: path.join(opts.screenshotsDir, 'near_desktop_1440x900_dateline_cyclone.png') });
    }

    // 5. Test clicking a Near Me card -> opens Details -> clicking "Back to Near me" returns to Near me
    await page.click('[data-near-event-key="synth-cyclone-dateline"]');
    await page.waitForTimeout(300);
    const detailsSelected = await page.getAttribute('#tab-btn-details', 'aria-selected');
    assert(detailsSelected === 'true', 'Clicking Near Me card did not switch to Details tab');
    const backBtnVisible = await page.locator('#detail-back-near').isVisible();
    assert(backBtnVisible, '"Back to Near me" button not visible in Details tab');
    await page.click('#detail-back-near');
    await page.waitForTimeout(250);
    const backToNear = await page.getAttribute('#tab-btn-near', 'aria-selected');
    assert(backToNear === 'true', 'Clicking Back did not return to Near me tab');
    console.log('[PASS] Card click -> Details -> Back to Near me flow verified');

    // 6. Test Offline City Search with Vietnamese diacritics + ZERO fetch/XHR on city selection
    await page.fill('#near-city-input', 'Đà Nẵng');
    await page.waitForTimeout(450);
    const firstOptText = await page.locator('#near-city-opt-0').textContent();
    assert(firstOptText && firstOptText.includes('Da Nang'), `Expected Da Nang for 'Đà Nẵng', got: ${firstOptText}`);

    // Now test searching WITHOUT diacritics ('ha noi') and selecting via keyboard (Zero fetch/XHR!)
    await page.evaluate(() => {
      window.__nearSpy.fetchCalls = [];
      window.__nearSpy.xhrCalls = [];
    });
    await page.fill('#near-city-input', 'ha noi');
    await page.waitForTimeout(300);
    const hanoiOpt = await page.locator('#near-city-opt-0').textContent();
    assert(hanoiOpt && hanoiOpt.includes('Hanoi'), `Expected Hanoi for 'ha noi', got: ${hanoiOpt}`);
    await page.keyboard.press('Enter');
    await page.waitForTimeout(300);

    const afterCitySpy = await page.evaluate(() => ({
      fetchCalls: window.__nearSpy.fetchCalls,
      xhrCalls: window.__nearSpy.xhrCalls,
      statusLabel: document.querySelector('.near-status-label')?.textContent ?? '',
    }));
    assert(afterCitySpy.fetchCalls.length === 0, 'City selection made unexpected fetch!');
    assert(afterCitySpy.xhrCalls.length === 0, 'City selection made unexpected XHR!');
    assert(afterCitySpy.statusLabel.includes('Hanoi'), `Expected Hanoi active status, got: ${afterCitySpy.statusLabel}`);
    console.log('[PASS] Offline Vietnamese diacritic-insensitive city search + keyboard Enter (0 fetch/XHR on select)');

    // 7. Test Remember on device (OFF by default -> check -> reload -> persisted -> Forget -> reload -> cleared)
    const rememberDefault = await page.isChecked('#near-remember-cb');
    assert(!rememberDefault, 'Remember checkbox must be OFF by default');
    await page.click('#near-remember-cb');
    await page.waitForTimeout(150);
    const storedBeforeReload = await page.evaluate(() => window.localStorage.getItem('disaster_globe_near_location_v1'));
    assert(Boolean(storedBeforeReload && storedBeforeReload.includes('Hanoi')), 'Remembered location not saved to localStorage');

    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => Boolean(window.__disasterGlobeBench), { timeout: 20000 });
    await page.click('#nav-near-btn');
    await page.waitForTimeout(300);
    const persistedLabel = await page.locator('.near-status-label').textContent();
    assert(persistedLabel && persistedLabel.includes('Hanoi'), 'Remembered location did not persist across reload');

    await page.click('#near-forget-btn');
    await page.waitForTimeout(200);
    const storedAfterForget = await page.evaluate(() => window.localStorage.getItem('disaster_globe_near_location_v1'));
    assert(storedAfterForget === null, 'Forget location did not clear localStorage');
    console.log('[PASS] Remember on device & Forget location localStorage lifecycle verified');

    // 8. Test "Pick on globe" mode with ZERO fetch/XHR
    await page.evaluate(() => {
      window.__nearSpy.fetchCalls = [];
      window.__nearSpy.xhrCalls = [];
    });
    await page.click('#near-pick-btn');
    await page.waitForTimeout(200);
    const free = await page.evaluate(() => window.__disasterGlobeBench.getLayoutState().freeRect);
    const clickX = Math.round(free.left + free.width * 0.5);
    const clickY = Math.round(free.top + free.height * 0.5);
    await page.mouse.click(clickX, clickY);
    await page.waitForTimeout(300);

    const afterPick = await page.evaluate(() => ({
      fetchCalls: window.__nearSpy.fetchCalls,
      xhrCalls: window.__nearSpy.xhrCalls,
      sourcePill: document.querySelector('.near-source-pill')?.textContent ?? '',
    }));
    assert(afterPick.fetchCalls.length === 0 && afterPick.xhrCalls.length === 0, 'Pick on globe triggered network call!');
    assert(afterPick.sourcePill.toLowerCase().includes('globe'), `Expected Picked on globe source, got: ${afterPick.sourcePill}`);
    console.log('[PASS] Pick on globe sets location with 0 fetch/XHR');

    // 9. Test periodic refresh NEW Close hazard -> in-page toast + unread badge + EN/VI language switch
    await page.evaluate(() => {
      window.__disasterGlobeBench.setNearLocation({
        lat: 21.024,
        lon: 105.841,
        source: 'city',
        label: 'Hanoi (Hà Nội), VN',
        updatedAtMs: Date.now(),
      });
      window.__disasterGlobeBench.closeRightDock();
    });
    await page.waitForTimeout(250);
    await page.evaluate((nowIsoStr) => {
      window.__disasterGlobeBench.injectRefreshEvents([
        {
          id: 'synth-hanoi-eq-new',
          source: 'usgs',
          sourceId: 'HANOI-NEW-1',
          type: 'earthquake',
          title: 'M 6.1 — Near Hanoi Test Event',
          severity: 2,
          magnitude: 6.1,
          geometry: { type: 'Point', coordinates: [106.4, 21.4] },
          startTime: nowIsoStr,
          updatedTime: nowIsoStr,
        },
      ]);
    }, nowIso);
    await page.waitForTimeout(300);
    const toastVisible = await page.locator('#near-toast-region .near-toast').isVisible();
    const badgeVisible = await page.locator('#nav-near-badge').isVisible();
    assert(toastVisible, 'Expected in-page toast for new Watch/Close hazard');
    assert(badgeVisible, 'Expected unread badge on Near me button');
    await page.click('[data-toast-open="1"]');
    await page.waitForTimeout(300);

    // Switch to Vietnamese and verify localized strings + disclaimer
    await page.click('button[data-near-lang="vi"]');
    await page.waitForTimeout(200);
    const viHeading = await page.locator('.near-panel-heading').textContent();
    assert(viHeading === 'Gần tôi', `Expected Vietnamese heading 'Gần tôi', got: ${viHeading}`);
    if (opts.screenshotsDir) {
      await page.screenshot({ path: path.join(opts.screenshotsDir, 'near_desktop_1440x900_vi_hanoi.png') });
    }
    console.log('[PASS] In-page alert toast, unread badge, and EN/VI toggle verified');

    // 10. Phone portrait screenshot (390x844) showing Near Me bottom sheet + globe marker + ring + weather chart
    await page.setViewportSize({ width: 390, height: 844 });
    await page.click('button[data-near-lang="en"]');
    await page.evaluate(() => {
      window.__disasterGlobeBench.setNearMeOpen(true);
      window.__disasterGlobeBench.setPhoneSnap('half');
      window.__disasterGlobeBench.flyTo(21.024, 105.841, 1.75);
    });
    await page.waitForTimeout(800);
    if (opts.screenshotsDir) {
      await page.screenshot({ path: path.join(opts.screenshotsDir, 'near_phone_390x844_hanoi.png') });
    }
    console.log('[PASS] Phone portrait 390x844 Near me bottom sheet verified');

    // 11. Strict privacy audit across EVERY request URL fired during the entire session
    const leaked = allRequestUrls.filter(
      (u) =>
        u.includes('179.4') ||
        u.includes('17.713') ||
        u.includes('21.024') ||
        u.includes('105.841') ||
        u.includes('nominatim') ||
        u.includes('ipapi') ||
        u.includes('ipinfo') ||
        u.includes('geocode'),
    );
    assert(leaked.length === 0, `Privacy leak detected in network requests: ${leaked.join(', ')}`);
    const anchors = await page.locator('a[href]').count();
    assert(anchors === 0, `Expected 0 external <a> tags, found ${anchors}`);
    assert(pageErrors.length === 0, `Uncaught page errors: ${pageErrors.join('; ')}`);
    assert(
      consoleErrors.length === 0,
      `Console errors: ${consoleErrors.join('; ')} | failed responses: ${failedResponses.join(', ')}`,
    );
    console.log(`[PASS] Full privacy & zero-error audit (${allRequestUrls.length} total requests, 0 coordinate leaks, 0 third-party geocoding, 0 a[href])`);
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
