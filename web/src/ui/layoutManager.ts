export type LayoutMode = 'desktop' | 'tablet' | 'phone-portrait' | 'phone-landscape';
export type RightTabId = 'layers' | 'details' | 'lab' | 'near';
export type SheetSnap = 'peek' | 'half' | 'full';
export type MobileSurfaceId = 'events' | 'layers' | 'details' | 'lab' | 'near' | null;

export interface FreeSpaceRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

export interface LayoutStateSnapshot {
  mode: LayoutMode;
  viewportWidth: number;
  viewportHeight: number;
  leftDockOpen: boolean;
  rightDockOpen: boolean;
  activeRightTab: RightTabId;
  mobileSurface: MobileSurfaceId;
  phoneSnap: SheetSnap;
  perfVisible: boolean;
  creditsOpen: boolean;
  timebarCompact: boolean;
  freeRect: FreeSpaceRect;
  /** Horizontal pixel shift for globe camera center relative to viewport center */
  globeOffsetX: number;
  /** Vertical pixel shift for globe camera center relative to viewport center */
  globeOffsetY: number;
}

export interface LayoutManagerCallbacks {
  onLayoutChange?: (snapshot: LayoutStateSnapshot) => void;
  onRightTabActivated?: (tab: RightTabId) => void;
  onDetailsClosed?: () => void;
  onEscapeIntercept?: () => boolean;
}

export interface LayoutManager {
  getState(): LayoutStateSnapshot;
  getFreeRect(): FreeSpaceRect;
  isPointInsideUi(clientX: number, clientY: number): boolean;

  setLeftDockOpen(open: boolean): void;
  toggleLeftDock(): void;

  openRightTab(tab: RightTabId, triggerEl?: HTMLElement | null): void;
  closeRightDock(): void;
  closeDetailsAndReturn(): void;

  setPhoneSnap(snap: SheetSnap): void;
  setPerfVisible(visible: boolean): void;
  setCreditsOpen(open: boolean): void;
  closeTopmost(): boolean;

  /** Re-measures top/bottom bars after content changes (e.g. legend strip toggles) */
  notifyBarsChanged(): void;
  dispose(): void;
}

const GAP = 8;
const DESKTOP_LEFT_WIDTH = 320;
const DESKTOP_RAIL_WIDTH = 52;
const DESKTOP_RIGHT_STANDARD = 360;
const DESKTOP_RIGHT_LAB = 520;
const MIN_CENTER_FREE_WIDTH = 280;

export function classifyLayoutMode(width: number, height: number): LayoutMode {
  if (width >= 1100 && height >= 500) {
    return 'desktop';
  }
  if (height < 500 && width < 1100) {
    return 'phone-landscape';
  }
  if (width >= 700) {
    return 'tablet';
  }
  return 'phone-portrait';
}

function setInertAndHidden(el: HTMLElement | null, hidden: boolean): void {
  if (!el) return;
  el.setAttribute('aria-hidden', String(hidden));
  if (hidden) {
    el.setAttribute('inert', '');
  } else {
    el.removeAttribute('inert');
  }
}

export function createLayoutManager(callbacks: LayoutManagerCallbacks = {}): LayoutManager {
  const root = document.documentElement;
  const appEl = document.getElementById('app-shell');
  const topBarEl = document.getElementById('top-bar');
  const leftDockEl = document.getElementById('left-dock');
  const rightDockEl = document.getElementById('right-dock');
  const bottomDockEl = document.getElementById('bottom-dock');
  const timebarEl = document.getElementById('weather-timebar');
  const legendStripEl = document.getElementById('legend-strip');
  const scrimEl = document.getElementById('layout-scrim');
  const creditsPopoverEl = document.getElementById('credits-popover');

  const navEventsBtn = document.getElementById('nav-events-btn') as HTMLButtonElement | null;
  const navNearBtn = document.getElementById('nav-near-btn') as HTMLButtonElement | null;
  const navLayersBtn = document.getElementById('nav-layers-btn') as HTMLButtonElement | null;
  const navLabBtn = document.getElementById('nav-lab-btn') as HTMLButtonElement | null;
  const railExpandBtn = document.getElementById('left-rail-expand') as HTMLButtonElement | null;
  const leftCollapseBtn = document.getElementById('left-dock-collapse') as HTMLButtonElement | null;
  const leftSheetCloseBtn = document.getElementById('left-sheet-close') as HTMLButtonElement | null;
  const rightCloseBtn = document.getElementById('right-dock-close') as HTMLButtonElement | null;
  const rightSheetCloseBtn = document.getElementById('right-sheet-close') as HTMLButtonElement | null;
  const detailBackBarEl = document.getElementById('detail-back-bar');
  const detailBackNearBtn = document.getElementById('detail-back-near') as HTMLButtonElement | null;
  const creditsToggleBtns = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-credits-toggle]'),
  );
  const creditsCloseBtn = document.getElementById('credits-close') as HTMLButtonElement | null;

  const rightTabButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#right-dock-tabs [role="tab"]'),
  );
  const rightTabPanels: Record<RightTabId, HTMLElement | null> = {
    layers: document.getElementById('tab-panel-layers'),
    details: document.getElementById('tab-panel-details'),
    lab: document.getElementById('tab-panel-lab'),
    near: document.getElementById('tab-panel-near'),
  };

  const snapHandles = Array.from(
    document.querySelectorAll<HTMLElement>('[data-sheet-handle]'),
  );
  const snapButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('[data-sheet-snap]'),
  );

  let vw = window.innerWidth;
  let vh = window.innerHeight;
  let mode: LayoutMode = classifyLayoutMode(vw, vh);

  // Desktop independent state (left collapsible to rail, right single tabbed dock)
  let desktopLeftOpen = true;
  let desktopRightOpen = false;
  let activeRightTab: RightTabId = 'layers';
  let previousRightTab: RightTabId | null = null;
  let rightDockWasOpenBeforeDetails = false;

  // Tablet & Phone single-surface state (strictly one overlay drawer or sheet at a time)
  let mobileSurface: MobileSurfaceId = null;
  let previousMobileSurfaceBeforeDetails: MobileSurfaceId = null;
  let phoneSnap: SheetSnap = 'half';

  let perfVisible = false;
  let creditsOpen = false;
  let lastTriggerEl: HTMLElement | null = null;
  let creditsTriggerEl: HTMLElement | null = null;

  // Measured via ResizeObserver (never read inside WebGL animation loop)
  let measuredTopBarH = 56;
  let measuredBottomDockH = 104;

  // Cached interactive surface rects for zero-DOM-read pointer-over-UI check
  let cachedFreeRect: FreeSpaceRect = {
    left: 0,
    top: 56,
    right: vw,
    bottom: vh - 104,
    width: vw,
    height: Math.max(0, vh - 160),
  };

  function getPhoneSheetHeightPx(snap: SheetSnap, topBarH: number): number {
    const avail = Math.max(220, vh - topBarH - GAP * 2);
    if (snap === 'peek') return Math.min(168, Math.round(avail * 0.24));
    if (snap === 'half') return Math.min(Math.round(vh * 0.45), Math.max(200, avail - 110));
    return avail;
  }

  function computeAndApplyLayout(): void {
    vw = window.innerWidth;
    vh = window.innerHeight;
    const prevMode = mode;
    mode = classifyLayoutMode(vw, vh);

    if (prevMode !== mode) {
      // Transition cleanly between desktop docks and tablet/phone single-surface mode
      if (mode === 'desktop') {
        if (mobileSurface === 'events') {
          desktopLeftOpen = true;
        } else if (
          mobileSurface === 'layers' ||
          mobileSurface === 'details' ||
          mobileSurface === 'lab' ||
          mobileSurface === 'near'
        ) {
          desktopRightOpen = true;
          activeRightTab = mobileSurface;
        }
        mobileSurface = null;
      } else {
        if (desktopRightOpen) {
          mobileSurface = activeRightTab;
        } else {
          mobileSurface = null;
        }
      }
    }

    root.dataset.layoutMode = mode;
    root.dataset.phoneSnap = phoneSnap;
    root.dataset.perfOpen = String(perfVisible);

    const minTopBarH = mode === 'desktop' ? 52 : 60;
    const topBarHeight = Math.max(minTopBarH, measuredTopBarH);
    const topOffset = topBarHeight + GAP;

    let dockLeftPx = 0;
    let dockRightPx = 0;
    let drawerLeftW = DESKTOP_LEFT_WIDTH;
    let drawerRightW = DESKTOP_RIGHT_STANDARD;
    let bottomStackOffsetPx = 0;
    let timebarCompact = false;
    let hideBottomDock = false;
    let hideLegendStrip = false;
    let showScrim = false;

    const leftVisible = mode === 'desktop' ? true : mobileSurface === 'events';
    const leftExpanded = mode === 'desktop' ? desktopLeftOpen : mobileSurface === 'events';
    const rightVisible =
      mode === 'desktop'
        ? desktopRightOpen
        : mobileSurface === 'layers' ||
          mobileSurface === 'details' ||
          mobileSurface === 'lab' ||
          mobileSurface === 'near';

    if (mode === 'desktop') {
      dockLeftPx = desktopLeftOpen ? DESKTOP_LEFT_WIDTH : DESKTOP_RAIL_WIDTH;
      drawerLeftW = dockLeftPx;
      const desiredRight =
        activeRightTab === 'lab' ? DESKTOP_RIGHT_LAB : DESKTOP_RIGHT_STANDARD;
      const maxRight = Math.max(
        300,
        vw - dockLeftPx - MIN_CENTER_FREE_WIDTH - GAP * 4,
      );
      drawerRightW = Math.min(desiredRight, maxRight);
      dockRightPx = desktopRightOpen ? drawerRightW : 0;

      const centerFreeW = Math.max(0, vw - dockLeftPx - dockRightPx - GAP * 4);
      timebarCompact = centerFreeW < 520;
      hideLegendStrip = vh < 560;
    } else if (mode === 'tablet') {
      // Tablet overlay drawers: only one open at a time, with scrim, bottom bar stays visible
      showScrim = mobileSurface !== null;
      drawerLeftW = Math.min(340, vw - GAP * 4);
      drawerRightW =
        activeRightTab === 'lab'
          ? Math.min(540, vw - GAP * 4)
          : Math.min(360, vw - GAP * 4);
      dockLeftPx = mobileSurface === 'events' ? drawerLeftW : 0;
      dockRightPx = rightVisible ? drawerRightW : 0;
      timebarCompact = vw < 820;
      hideLegendStrip = vh < 640;
    } else if (mode === 'phone-landscape') {
      // Landscape phone: narrower side sheets on left or right; compact timebar sits in free horizontal space
      showScrim = mobileSurface !== null;
      drawerLeftW = Math.min(320, Math.round(vw * 0.42));
      drawerRightW =
        activeRightTab === 'lab'
          ? Math.min(410, Math.round(vw * 0.5))
          : Math.min(320, Math.round(vw * 0.42));
      dockLeftPx = mobileSurface === 'events' ? drawerLeftW : 0;
      dockRightPx = rightVisible ? drawerRightW : 0;
      timebarCompact = true;
      hideLegendStrip = true;
    } else {
      // Phone portrait: bottom sheet with peek / half / full snap points
      const sheetOpen = mobileSurface !== null;
      showScrim = sheetOpen && phoneSnap !== 'peek';
      timebarCompact = true;
      hideLegendStrip = sheetOpen || vh < 680;
      if (sheetOpen) {
        const sheetH = getPhoneSheetHeightPx(phoneSnap, topBarHeight);
        root.style.setProperty('--phone-sheet-height', `${sheetH}px`);
        if (phoneSnap === 'full') {
          hideBottomDock = true;
          bottomStackOffsetPx = 0;
        } else {
          // Sit time slider cleanly ABOVE peek/half sheet (bottom CSS adds + var(--sp-1) = 8px gap)
          bottomStackOffsetPx = sheetH;
        }
      } else {
        root.style.setProperty('--phone-sheet-height', '0px');
      }
    }

    // Apply layout classes and ARIA/inert attributes strictly from one owner
    if (leftDockEl) {
      leftDockEl.classList.toggle('is-open', leftVisible && leftExpanded);
      leftDockEl.classList.toggle('is-rail', mode === 'desktop' && !desktopLeftOpen);
      leftDockEl.classList.toggle('is-sheet-active', mode === 'phone-portrait' && mobileSurface === 'events');
      const leftHidden = mode !== 'desktop' && mobileSurface !== 'events';
      setInertAndHidden(leftDockEl, leftHidden);

      const leftBodyWrap = document.getElementById('left-dock-content');
      setInertAndHidden(leftBodyWrap, mode === 'desktop' && !desktopLeftOpen);
    }

    if (rightDockEl) {
      rightDockEl.classList.toggle('is-open', rightVisible);
      rightDockEl.classList.toggle('is-wide', rightVisible && activeRightTab === 'lab');
      rightDockEl.classList.toggle('is-sheet-active', mode === 'phone-portrait' && rightVisible);
      setInertAndHidden(rightDockEl, !rightVisible);
    }

    // Sync ARIA tabs inside Right Dock
    for (const btn of rightTabButtons) {
      const tab = btn.dataset.rightTab as RightTabId | undefined;
      const isSelected = tab === activeRightTab;
      btn.setAttribute('aria-selected', String(isSelected));
      btn.tabIndex = isSelected ? 0 : -1;
      btn.classList.toggle('is-active', isSelected);
    }
    (['layers', 'details', 'lab', 'near'] as RightTabId[]).forEach((tab) => {
      const panel = rightTabPanels[tab];
      if (!panel) return;
      const active = rightVisible && activeRightTab === tab;
      panel.hidden = !active;
      setInertAndHidden(panel, !active);
    });

    if (detailBackBarEl) {
      const showBackToNear =
        rightVisible &&
        activeRightTab === 'details' &&
        (previousRightTab === 'near' || previousMobileSurfaceBeforeDetails === 'near');
      detailBackBarEl.hidden = !showBackToNear;
    }

    // Sync snap pill buttons on phone portrait
    for (const btn of snapButtons) {
      const snap = btn.dataset.sheetSnap as SheetSnap | undefined;
      const active = snap === phoneSnap;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    // Sync top bar buttons
    if (navEventsBtn) {
      const active = mode === 'desktop' ? desktopLeftOpen : mobileSurface === 'events';
      navEventsBtn.setAttribute('aria-expanded', String(active));
      navEventsBtn.classList.toggle('is-active', active);
    }
    if (navNearBtn) {
      const active = rightVisible && activeRightTab === 'near';
      navNearBtn.setAttribute('aria-expanded', String(active));
      navNearBtn.classList.toggle('is-active', active);
    }
    if (navLayersBtn) {
      const active = rightVisible && activeRightTab === 'layers';
      navLayersBtn.setAttribute('aria-expanded', String(active));
      navLayersBtn.classList.toggle('is-active', active);
    }
    if (navLabBtn) {
      const active = rightVisible && activeRightTab === 'lab';
      navLabBtn.setAttribute('aria-expanded', String(active));
      navLabBtn.classList.toggle('is-active', active);
    }

    if (scrimEl) {
      scrimEl.classList.toggle('is-visible', showScrim);
      setInertAndHidden(scrimEl, !showScrim);
    }

    if (bottomDockEl) {
      bottomDockEl.classList.toggle('is-hidden', hideBottomDock);
      bottomDockEl.dataset.compact = String(timebarCompact);
      setInertAndHidden(bottomDockEl, hideBottomDock);
    }

    if (timebarEl) {
      timebarEl.dataset.compact = String(timebarCompact);
    }

    if (legendStripEl) {
      legendStripEl.classList.toggle('is-layout-hidden', hideLegendStrip);
    }

    if (creditsPopoverEl) {
      creditsPopoverEl.hidden = !creditsOpen;
      setInertAndHidden(creditsPopoverEl, !creditsOpen);
    }
    for (const btn of creditsToggleBtns) {
      btn.setAttribute('aria-expanded', String(creditsOpen));
    }

    // Write CSS variables onto :root (single owner!)
    const reservedLeft = mode === 'desktop' || mode === 'phone-landscape' ? dockLeftPx : 0;
    const reservedRight = mode === 'desktop' || mode === 'phone-landscape' ? dockRightPx : 0;
    // Total bottom clearance from viewport edge to top of #bottom-dock (including its GAP bottom margin)
    const bottomReserved = hideBottomDock ? 0 : measuredBottomDockH + bottomStackOffsetPx + GAP;

    root.style.setProperty('--bar-top', `${topBarHeight}px`);
    root.style.setProperty('--dock-top', `${topOffset}px`);
    root.style.setProperty('--dock-left', `${reservedLeft}px`);
    root.style.setProperty('--dock-right', `${reservedRight}px`);
    root.style.setProperty('--drawer-width-left', `${drawerLeftW}px`);
    root.style.setProperty('--drawer-width-right', `${drawerRightW}px`);
    root.style.setProperty('--bar-bottom', `${bottomReserved}px`);
    root.style.setProperty('--bottom-dock-offset', `${bottomStackOffsetPx}px`);

    // Compute exact unobstructed center rectangle for tooltip clamping & globe camera centering
    // Include open tablet drawers so tooltips never overlap open drawers either
    const freeLeftEdge = dockLeftPx > 0 ? dockLeftPx + GAP * 2 : GAP;
    const freeRightEdge = dockRightPx > 0 ? vw - dockRightPx - GAP * 2 : vw - GAP;
    const freeTop = topOffset;
    const freeBottom = Math.max(freeTop + 40, vh - bottomReserved - GAP);

    cachedFreeRect = {
      left: freeLeftEdge,
      top: freeTop,
      right: Math.max(freeLeftEdge + 40, freeRightEdge),
      bottom: freeBottom,
      width: Math.max(40, freeRightEdge - freeLeftEdge),
      height: Math.max(40, freeBottom - freeTop),
    };

    // Visual center shift for the 3D globe (only when desktop docks are asymmetric)
    let globeOffsetX = 0;
    let globeOffsetY = 0;
    if (mode === 'desktop') {
      const freeCenterX = (cachedFreeRect.left + cachedFreeRect.right) * 0.5;
      globeOffsetX = Math.round(freeCenterX - vw * 0.5);
      const freeCenterY = (cachedFreeRect.top + cachedFreeRect.bottom) * 0.5;
      globeOffsetY = Math.round((freeCenterY - vh * 0.5) * 0.65);
    } else if (mode === 'phone-portrait' && mobileSurface !== null && phoneSnap !== 'full') {
      const freeCenterY = (cachedFreeRect.top + cachedFreeRect.bottom) * 0.5;
      globeOffsetY = Math.round((freeCenterY - vh * 0.5) * 0.6);
    }

    callbacks.onLayoutChange?.({
      mode,
      viewportWidth: vw,
      viewportHeight: vh,
      leftDockOpen: leftExpanded,
      rightDockOpen: rightVisible,
      activeRightTab,
      mobileSurface,
      phoneSnap,
      perfVisible,
      creditsOpen,
      timebarCompact,
      freeRect: cachedFreeRect,
      globeOffsetX,
      globeOffsetY,
    });
  }

  function focusFirstInside(container: HTMLElement | null): void {
    if (!container) return;
    const target = container.querySelector<HTMLElement>(
      'button:not([disabled]):not([tabindex="-1"]), input:not([disabled]), select:not([disabled]), [tabindex="0"]',
    );
    target?.focus({ preventScroll: true });
  }

  function restoreFocus(el: HTMLElement | null): void {
    if (el && document.contains(el) && !el.closest('[inert]')) {
      el.focus({ preventScroll: true });
    }
  }

  function setLeftDockOpen(open: boolean, moveFocus = false): void {
    if (mode === 'desktop') {
      desktopLeftOpen = open;
    } else {
      if (open) {
        if (document.activeElement instanceof HTMLElement) {
          lastTriggerEl = document.activeElement;
        }
        mobileSurface = 'events';
        if (mode === 'phone-portrait' && phoneSnap === 'full') {
          phoneSnap = 'half';
        }
      } else if (mobileSurface === 'events') {
        mobileSurface = null;
      }
    }
    computeAndApplyLayout();
    if (open && moveFocus) {
      focusFirstInside(leftDockEl);
    } else if (!open && moveFocus) {
      restoreFocus(mode === 'desktop' ? railExpandBtn ?? navEventsBtn : lastTriggerEl ?? navEventsBtn);
      lastTriggerEl = null;
    }
  }

  function openRightTab(tab: RightTabId, triggerEl?: HTMLElement | null): void {
    const prevTab = activeRightTab;
    const wasRightOpen =
      mode === 'desktop'
        ? desktopRightOpen
        : mobileSurface === 'layers' ||
          mobileSurface === 'details' ||
          mobileSurface === 'lab' ||
          mobileSurface === 'near';

    if (tab === 'details' && prevTab !== 'details') {
      previousRightTab = wasRightOpen ? prevTab : null;
      rightDockWasOpenBeforeDetails = wasRightOpen;
      previousMobileSurfaceBeforeDetails = mobileSurface;
    }

    if (!wasRightOpen) {
      lastTriggerEl =
        triggerEl ?? (document.activeElement instanceof HTMLElement ? document.activeElement : null);
    }

    activeRightTab = tab;
    if (mode === 'desktop') {
      desktopRightOpen = true;
    } else {
      mobileSurface = tab;
      if (mode === 'phone-portrait') {
        phoneSnap = tab === 'lab' ? 'full' : 'half';
      }
    }

    computeAndApplyLayout();
    callbacks.onRightTabActivated?.(tab);

    // Move focus into the newly opened tab panel or tab button
    const panel = rightTabPanels[tab];
    if (panel) {
      focusFirstInside(panel);
    } else {
      focusFirstInside(rightDockEl);
    }
  }

  function closeRightDock(): void {
    const wasDetails = activeRightTab === 'details';
    if (mode === 'desktop') {
      desktopRightOpen = false;
    } else if (
      mobileSurface === 'layers' ||
      mobileSurface === 'details' ||
      mobileSurface === 'lab' ||
      mobileSurface === 'near'
    ) {
      mobileSurface = null;
    }
    previousRightTab = null;
    rightDockWasOpenBeforeDetails = false;
    computeAndApplyLayout();
    if (wasDetails) {
      callbacks.onDetailsClosed?.();
    }
    restoreFocus(lastTriggerEl ?? navLayersBtn);
    lastTriggerEl = null;
  }

  function closeDetailsAndReturn(): void {
    if (activeRightTab !== 'details') {
      closeRightDock();
      return;
    }

    callbacks.onDetailsClosed?.();

    const returnTab = previousRightTab;
    const returnMobile = previousMobileSurfaceBeforeDetails;

    if (mode === 'desktop') {
      if (rightDockWasOpenBeforeDetails && returnTab) {
        activeRightTab = returnTab;
        desktopRightOpen = true;
      } else {
        desktopRightOpen = false;
      }
    } else {
      if (returnMobile && returnMobile !== 'details') {
        mobileSurface = returnMobile;
        if (returnMobile === 'layers' || returnMobile === 'lab' || returnMobile === 'near') {
          activeRightTab = returnMobile;
        }
      } else {
        mobileSurface = null;
      }
    }

    previousRightTab = null;
    rightDockWasOpenBeforeDetails = false;
    previousMobileSurfaceBeforeDetails = null;
    computeAndApplyLayout();
    if (
      (mode === 'desktop' && desktopRightOpen && activeRightTab === 'near') ||
      (mode !== 'desktop' && mobileSurface === 'near')
    ) {
      callbacks.onRightTabActivated?.('near');
    }
    restoreFocus(lastTriggerEl);
    lastTriggerEl = null;
  }

  function setPhoneSnap(snap: SheetSnap): void {
    phoneSnap = snap;
    computeAndApplyLayout();
  }

  function setCreditsOpen(open: boolean): void {
    if (open && !creditsOpen && document.activeElement instanceof HTMLElement) {
      creditsTriggerEl = document.activeElement;
    }
    creditsOpen = open;
    // On tablet & phone, enforce single-overlay mutual exclusion so credits never covers an open drawer/sheet
    if (open && mode !== 'desktop' && mobileSurface !== null) {
      mobileSurface = null;
    }
    computeAndApplyLayout();
    if (open) {
      creditsCloseBtn?.focus({ preventScroll: true });
    } else {
      restoreFocus(creditsTriggerEl);
      creditsTriggerEl = null;
    }
  }

  function closeTopmost(): boolean {
    if (callbacks.onEscapeIntercept?.()) {
      return true;
    }
    if (creditsOpen) {
      setCreditsOpen(false);
      return true;
    }
    if (mode === 'desktop') {
      if (desktopRightOpen) {
        if (activeRightTab === 'details') {
          closeDetailsAndReturn();
        } else {
          closeRightDock();
        }
        return true;
      }
      return false;
    }
    if (mobileSurface !== null) {
      if (mobileSurface === 'details') {
        closeDetailsAndReturn();
      } else if (mobileSurface === 'events') {
        setLeftDockOpen(false, true);
      } else {
        closeRightDock();
      }
      return true;
    }
    return false;
  }

  // --- Wire UI interactions cleanly ---

  navEventsBtn?.addEventListener('click', () => {
    const isCurrentlyOpen = mode === 'desktop' ? desktopLeftOpen : mobileSurface === 'events';
    setLeftDockOpen(!isCurrentlyOpen, true);
  });

  railExpandBtn?.addEventListener('click', () => {
    setLeftDockOpen(true, true);
  });

  leftCollapseBtn?.addEventListener('click', () => {
    setLeftDockOpen(false, true);
  });

  leftSheetCloseBtn?.addEventListener('click', () => {
    setLeftDockOpen(false, true);
  });

  navNearBtn?.addEventListener('click', () => {
    const rightOpen =
      mode === 'desktop' ? desktopRightOpen : mobileSurface === 'near';
    if (rightOpen && activeRightTab === 'near') {
      closeRightDock();
    } else {
      openRightTab('near', navNearBtn);
    }
  });

  navLayersBtn?.addEventListener('click', () => {
    const rightOpen =
      mode === 'desktop' ? desktopRightOpen : mobileSurface === 'layers';
    if (rightOpen && activeRightTab === 'layers') {
      closeRightDock();
    } else {
      openRightTab('layers', navLayersBtn);
    }
  });

  navLabBtn?.addEventListener('click', () => {
    const rightOpen =
      mode === 'desktop' ? desktopRightOpen : mobileSurface === 'lab';
    if (rightOpen && activeRightTab === 'lab') {
      closeRightDock();
    } else {
      openRightTab('lab', navLabBtn);
    }
  });

  const handleRightClose = (): void => {
    if (activeRightTab === 'details') {
      closeDetailsAndReturn();
    } else {
      closeRightDock();
    }
  };
  rightCloseBtn?.addEventListener('click', handleRightClose);
  rightSheetCloseBtn?.addEventListener('click', handleRightClose);
  detailBackNearBtn?.addEventListener('click', () => {
    closeDetailsAndReturn();
  });

  scrimEl?.addEventListener('click', () => {
    closeTopmost();
  });

  for (const btn of creditsToggleBtns) {
    btn.addEventListener('click', () => {
      setCreditsOpen(!creditsOpen);
    });
  }
  creditsCloseBtn?.addEventListener('click', () => setCreditsOpen(false));

  // ARIA Tabs click + ArrowLeft / ArrowRight / Home / End navigation
  const tabOrder: RightTabId[] = ['layers', 'details', 'lab', 'near'];
  for (const btn of rightTabButtons) {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.rightTab as RightTabId | undefined;
      if (!tab) return;
      openRightTab(tab, btn);
    });

    btn.addEventListener('keydown', (ev) => {
      const currentTab = btn.dataset.rightTab as RightTabId | undefined;
      if (!currentTab) return;
      const idx = tabOrder.indexOf(currentTab);
      let nextIdx = -1;
      if (ev.key === 'ArrowRight') nextIdx = (idx + 1) % tabOrder.length;
      else if (ev.key === 'ArrowLeft') nextIdx = (idx - 1 + tabOrder.length) % tabOrder.length;
      else if (ev.key === 'Home') nextIdx = 0;
      else if (ev.key === 'End') nextIdx = tabOrder.length - 1;
      if (nextIdx >= 0) {
        ev.preventDefault();
        const nextTab = tabOrder[nextIdx];
        const nextBtn = rightTabButtons.find((b) => b.dataset.rightTab === nextTab);
        openRightTab(nextTab, nextBtn);
        nextBtn?.focus({ preventScroll: true });
      }
    });
  }

  // Phone bottom-sheet snap buttons + touch/pointer swipe on sheet handles
  for (const btn of snapButtons) {
    btn.addEventListener('click', () => {
      const snap = btn.dataset.sheetSnap as SheetSnap | undefined;
      if (snap) setPhoneSnap(snap);
    });
  }

  for (const handle of snapHandles) {
    let dragStartY = 0;
    let dragging = false;

    handle.addEventListener('pointerdown', (ev) => {
      if (mode !== 'phone-portrait') return;
      dragging = true;
      dragStartY = ev.clientY;
      handle.setPointerCapture?.(ev.pointerId);
    });

    handle.addEventListener('pointerup', (ev) => {
      if (!dragging || mode !== 'phone-portrait') return;
      dragging = false;
      const dy = ev.clientY - dragStartY;
      if (dy < -36) {
        // Swiped up -> expand snap point
        setPhoneSnap(phoneSnap === 'peek' ? 'half' : 'full');
      } else if (dy > 36) {
        // Swiped down -> shrink or close
        if (phoneSnap === 'full') setPhoneSnap('half');
        else if (phoneSnap === 'half') setPhoneSnap('peek');
        else closeTopmost();
      }
    });

    handle.addEventListener('pointercancel', () => {
      dragging = false;
    });
  }

  // Global Escape handler closes the top-most surface cleanly
  const handleGlobalKeydown = (ev: KeyboardEvent): void => {
    if (ev.key === 'Escape') {
      if (closeTopmost()) {
        ev.preventDefault();
      }
    }
  };
  window.addEventListener('keydown', handleGlobalKeydown);

  // Click outside credits popover closes it cleanly
  const handleDocPointerDown = (ev: PointerEvent): void => {
    if (!creditsOpen || !creditsPopoverEl) return;
    const target = ev.target as HTMLElement | null;
    if (!target) return;
    if (creditsPopoverEl.contains(target) || target.closest('[data-credits-toggle]')) return;
    setCreditsOpen(false);
  };
  document.addEventListener('pointerdown', handleDocPointerDown);

  // ResizeObserver reacts to viewport & bar size changes with zero per-frame layout reads
  const resizeObserver = new ResizeObserver((entries) => {
    let changed = false;
    for (const entry of entries) {
      const el = entry.target as HTMLElement;
      const h = Math.ceil(entry.borderBoxSize?.[0]?.blockSize ?? entry.contentRect.height);
      if (el === topBarEl && h > 0 && h !== measuredTopBarH) {
        measuredTopBarH = h;
        changed = true;
      } else if (el === bottomDockEl && !bottomDockEl.classList.contains('is-hidden') && h !== measuredBottomDockH) {
        measuredBottomDockH = h;
        changed = true;
      } else if (el === appEl) {
        changed = true;
      }
    }
    if (changed) {
      computeAndApplyLayout();
    }
  });

  if (appEl) resizeObserver.observe(appEl);
  if (topBarEl) resizeObserver.observe(topBarEl);
  if (bottomDockEl) resizeObserver.observe(bottomDockEl);

  const handleWindowResize = (): void => {
    computeAndApplyLayout();
  };
  window.addEventListener('resize', handleWindowResize);

  // Initial synchronous layout pass
  computeAndApplyLayout();

  return {
    getState: () => ({
      mode,
      viewportWidth: vw,
      viewportHeight: vh,
      leftDockOpen: mode === 'desktop' ? desktopLeftOpen : mobileSurface === 'events',
      rightDockOpen:
        mode === 'desktop'
          ? desktopRightOpen
          : mobileSurface === 'layers' ||
            mobileSurface === 'details' ||
            mobileSurface === 'lab' ||
            mobileSurface === 'near',
      activeRightTab,
      mobileSurface,
      phoneSnap,
      perfVisible,
      creditsOpen,
      timebarCompact: bottomDockEl?.dataset.compact === 'true',
      freeRect: cachedFreeRect,
      globeOffsetX:
        mode === 'desktop'
          ? Math.round((cachedFreeRect.left + cachedFreeRect.right) * 0.5 - vw * 0.5)
          : 0,
      globeOffsetY:
        mode === 'desktop' || (mode === 'phone-portrait' && mobileSurface !== null && phoneSnap !== 'full')
          ? Math.round(((cachedFreeRect.top + cachedFreeRect.bottom) * 0.5 - vh * 0.5) * 0.65)
          : 0,
    }),

    getFreeRect: () => cachedFreeRect,

    isPointInsideUi(clientX: number, clientY: number): boolean {
      // Fast pure-math check against cached free space (zero DOM layout reads!)
      return (
        clientX < cachedFreeRect.left ||
        clientX > cachedFreeRect.right ||
        clientY < cachedFreeRect.top ||
        clientY > cachedFreeRect.bottom
      );
    },

    setLeftDockOpen(open: boolean): void {
      setLeftDockOpen(open, false);
    },

    toggleLeftDock(): void {
      const open = mode === 'desktop' ? desktopLeftOpen : mobileSurface === 'events';
      setLeftDockOpen(!open, true);
    },

    openRightTab,
    closeRightDock,
    closeDetailsAndReturn,
    setPhoneSnap,

    setPerfVisible(visible: boolean): void {
      perfVisible = visible;
      computeAndApplyLayout();
    },

    setCreditsOpen,
    closeTopmost,

    notifyBarsChanged(): void {
      if (topBarEl) {
        const h = Math.ceil(topBarEl.getBoundingClientRect().height);
        if (h > 0) measuredTopBarH = h;
      }
      if (bottomDockEl && !bottomDockEl.classList.contains('is-hidden')) {
        measuredBottomDockH = Math.ceil(bottomDockEl.getBoundingClientRect().height);
      }
      computeAndApplyLayout();
    },

    dispose(): void {
      resizeObserver.disconnect();
      window.removeEventListener('resize', handleWindowResize);
      window.removeEventListener('keydown', handleGlobalKeydown);
      document.removeEventListener('pointerdown', handleDocPointerDown);
    },
  };
}
