export interface PerfSnapshot {
  frames: number;
  instantFps: number;
  avgFps: number;
  onePercentLowFps: number;
  drawCalls: number;
  triangles: number;
  totalInstances: number;
  activeLayers: number;
  lodPercent: number;
  pixelRatio: number;
  textureMemoryMB: number;
  windParticles: number;
  mode: string;
  activeModel: string;
}

export interface PerfOverlayController {
  recordFrame(
    frameDeltaMs: number,
    drawCalls: number,
    triangles: number,
    totalInstances: number,
    activeLayers: number,
    lodPercent: number,
    pixelRatio: number,
    textureMemoryMB: number,
    windParticles: number,
  ): void;
  setModeLabel(label: string): void;
  setActiveModelLabel(label: string): void;
  setVisible(visible: boolean): void;
  isVisible(): boolean;
  reset(): void;
  getSnapshot(): PerfSnapshot;
  dispose(): void;
}

const MAX_SAMPLES = 600; // ~10s at 60fps

export function createPerfOverlay(
  enabled: boolean,
  onSelectSynthetic: (count: number | null) => void,
  onVisibilityChange?: (visible: boolean) => void,
): PerfOverlayController {
  const samples = new Float64Array(MAX_SAMPLES);
  const scratchSort = new Float64Array(MAX_SAMPLES);

  let writeIdx = 0;
  let sampleCount = 0;
  let lastDrawCalls = 0;
  let lastTriangles = 0;
  let lastInstances = 0;
  let lastLayers = 0;
  let lastLod = 100;
  let lastDpr = 1;
  let lastTexMemMB = 0;
  let lastWindParticles = 0;
  let modeLabel = 'Live';
  let activeModelLabel = 'GFS';
  let visible = false;
  let lastDomUpdateMs = 0;
  let rafScheduled = false;

  let overlayEl: HTMLElement | null = null;
  let bodyEl: HTMLDivElement | null = null;

  function computeMetrics(): PerfSnapshot {
    if (sampleCount === 0) {
      return {
        frames: 0,
        instantFps: 0,
        avgFps: 0,
        onePercentLowFps: 0,
        drawCalls: lastDrawCalls,
        triangles: lastTriangles,
        totalInstances: lastInstances,
        activeLayers: lastLayers,
        lodPercent: lastLod,
        pixelRatio: lastDpr,
        textureMemoryMB: Math.round(lastTexMemMB * 10) / 10,
        windParticles: lastWindParticles,
        mode: modeLabel,
        activeModel: activeModelLabel,
      };
    }

    let sumMs = 0;
    const recentWindow = Math.min(20, sampleCount);
    let recentSumMs = 0;

    for (let i = 0; i < sampleCount; i++) {
      const val = samples[i];
      sumMs += val;
      scratchSort[i] = val;
    }

    for (let i = 0; i < recentWindow; i++) {
      const idx = (writeIdx - 1 - i + MAX_SAMPLES) % MAX_SAMPLES;
      recentSumMs += samples[idx];
    }

    const activeSlice = scratchSort.subarray(0, sampleCount);
    activeSlice.sort();

    const slowCount = Math.max(1, Math.ceil(sampleCount * 0.01));
    let slowSumMs = 0;
    for (let i = sampleCount - slowCount; i < sampleCount; i++) {
      slowSumMs += activeSlice[i];
    }

    const avgMs = sumMs / sampleCount;
    const recentAvgMs = recentSumMs / recentWindow;
    const slowAvgMs = slowSumMs / slowCount;

    return {
      frames: sampleCount,
      instantFps: recentAvgMs > 0 ? Math.round((1000 / recentAvgMs) * 10) / 10 : 0,
      avgFps: avgMs > 0 ? Math.round((1000 / avgMs) * 10) / 10 : 0,
      onePercentLowFps: slowAvgMs > 0 ? Math.round((1000 / slowAvgMs) * 10) / 10 : 0,
      drawCalls: lastDrawCalls,
      triangles: lastTriangles,
      totalInstances: lastInstances,
      activeLayers: lastLayers,
      lodPercent: lastLod,
      pixelRatio: lastDpr,
      textureMemoryMB: Math.round(lastTexMemMB * 10) / 10,
      windParticles: lastWindParticles,
      mode: modeLabel,
      activeModel: activeModelLabel,
    };
  }

  function renderDom(): void {
    rafScheduled = false;
    if (!visible || !bodyEl) {
      return;
    }

    const m = computeMetrics();
    const fpsClass = m.avgFps >= 55 ? 'perf-ok' : m.avgFps >= 40 ? 'perf-warn' : 'perf-bad';
    const dcClass = m.drawCalls <= 30 ? 'perf-ok' : 'perf-bad';

    bodyEl.innerHTML = `
      <div class="perf-metrics-row">
        <span class="perf-pill"><span class="perf-k">FPS</span><span class="perf-v ${fpsClass}">${m.instantFps.toFixed(1)}</span></span>
        <span class="perf-pill"><span class="perf-k">AVG</span><span class="perf-v ${fpsClass}">${m.avgFps.toFixed(1)}</span></span>
        <span class="perf-pill"><span class="perf-k">1%</span><span class="perf-v">${m.onePercentLowFps.toFixed(1)}</span></span>
        <span class="perf-pill"><span class="perf-k">DC</span><span class="perf-v ${dcClass}">${m.drawCalls}</span></span>
        <span class="perf-pill perf-secondary"><span class="perf-k">MEM</span><span class="perf-v">${m.textureMemoryMB.toFixed(1)}M</span></span>
        <span class="perf-pill perf-secondary"><span class="perf-k">MDL</span><span class="perf-v">${m.activeModel}</span></span>
        <span class="perf-pill perf-secondary"><span class="perf-k">EV</span><span class="perf-v">${m.totalInstances.toLocaleString()}</span></span>
      </div>
    `;
  }

  function applyVisibility(nextVisible: boolean): void {
    if (!enabled || !overlayEl) return;
    visible = nextVisible;
    overlayEl.hidden = !visible;
    if (visible) {
      renderDom();
    }
    onVisibilityChange?.(visible);
  }

  if (enabled) {
    overlayEl = document.createElement('aside');
    overlayEl.id = 'perf-overlay';
    overlayEl.className = 'perf-overlay glass-panel';
    overlayEl.setAttribute('data-ui-surface', 'perf-overlay');
    overlayEl.setAttribute('aria-label', 'Developer Performance Overlay');
    overlayEl.hidden = true;
    overlayEl.innerHTML = `
      <div class="perf-body"></div>
      <div class="perf-actions">
        <button type="button" class="perf-mini-btn" data-bench="live">Live</button>
        <button type="button" class="perf-mini-btn" data-bench="1000">1k</button>
        <button type="button" class="perf-mini-btn" data-bench="2000">2k</button>
        <button type="button" class="perf-mini-btn" data-bench="reset">Rst</button>
      </div>
    `;
    bodyEl = overlayEl.querySelector('.perf-body');

    overlayEl.addEventListener('click', (ev) => {
      const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('button[data-bench]');
      if (!btn) return;
      const action = btn.dataset.bench;
      if (action === 'reset') {
        writeIdx = 0;
        sampleCount = 0;
        renderDom();
      } else if (action === 'live') {
        onSelectSynthetic(null);
      } else if (action === '1000') {
        onSelectSynthetic(1000);
      } else if (action === '2000') {
        onSelectSynthetic(2000);
      }
    });

    const mountTarget = document.getElementById('top-bar-center') ?? document.body;
    mountTarget.appendChild(overlayEl);
  }

  const handleKeyDown = (ev: KeyboardEvent): void => {
    if (!enabled || !overlayEl) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.key !== 'f' && ev.key !== 'F') return;

    const target = ev.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable)
    ) {
      return;
    }

    ev.preventDefault();
    applyVisibility(!visible);
  };

  if (enabled) {
    window.addEventListener('keydown', handleKeyDown);
  }

  return {
    recordFrame(
      frameDeltaMs,
      drawCalls,
      triangles,
      totalInstances,
      activeLayers,
      lodPercent,
      pixelRatio,
      textureMemoryMB,
      windParticles,
    ): void {
      if (frameDeltaMs > 0.5 && frameDeltaMs < 500) {
        samples[writeIdx] = frameDeltaMs;
        writeIdx = (writeIdx + 1) % MAX_SAMPLES;
        if (sampleCount < MAX_SAMPLES) {
          sampleCount++;
        }
      }

      lastDrawCalls = drawCalls;
      lastTriangles = triangles;
      lastInstances = totalInstances;
      lastLayers = activeLayers;
      lastLod = lodPercent;
      lastDpr = pixelRatio;
      lastTexMemMB = textureMemoryMB;
      lastWindParticles = windParticles;

      if (visible && !rafScheduled) {
        const now = performance.now();
        if (now - lastDomUpdateMs >= 250) {
          lastDomUpdateMs = now;
          rafScheduled = true;
          window.requestAnimationFrame(renderDom);
        }
      }
    },

    setModeLabel(label: string): void {
      modeLabel = label;
      if (visible) renderDom();
    },

    setActiveModelLabel(label: string): void {
      activeModelLabel = label;
      if (visible) renderDom();
    },

    setVisible(nextVisible: boolean): void {
      applyVisibility(nextVisible);
    },

    isVisible: () => visible,

    reset(): void {
      writeIdx = 0;
      sampleCount = 0;
      if (visible) renderDom();
    },

    getSnapshot: computeMetrics,

    dispose(): void {
      if (enabled) {
        window.removeEventListener('keydown', handleKeyDown);
      }
      overlayEl?.remove();
    },
  };
}
