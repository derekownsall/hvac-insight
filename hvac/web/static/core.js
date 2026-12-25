/* Shared UI primitives for HVAC Insight: DOM builder, toast notifications, accessible confirm dialog,
   bounded timezone wall-clock converter, system picker helper, manual Auto/Light/Dark theme engine,
   and Wall / Kiosk mode controller (Screen Wake Lock, 1-second clock, guest lock, anti-burn-in). */
'use strict';
(function () {
  const THEME_KEY = 'hvac_theme';
  const WALL_LOCK_KEY = 'hvac_wall_locked';
  const OFFSET_CACHE_LIMIT = 512;

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === false || v == null) continue;
      if (k === 'class' || k === 'className') el.className = v;
      else if (k === 'textContent') el.textContent = String(v);
      else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
      else if (k === 'dataset' && typeof v === 'object') Object.assign(el.dataset, v);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? '' : String(v));
    }
    for (const kid of children.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid.nodeType ? kid : String(kid));
    }
    return el;
  }

  // ---- Toast notifications ------------------------------------------------------------------
  let toastTimer = null;
  function ensureToast() {
    let el = document.getElementById('hvac-toast');
    if (!el && document.body) {
      el = h('div', { id: 'hvac-toast', class: 'hvac-toast', role: 'status', 'aria-live': 'polite', hidden: true });
      document.body.append(el);
    }
    return el;
  }

  function toast(msg, kind = 'info', durationMs) {
    const el = ensureToast();
    if (!el) return;
    const text = String(msg || '').trim();
    if (!text) return;
    const k = kind || 'info';
    const ms = typeof durationMs === 'number' && durationMs > 0
      ? durationMs
      : (k === 'error' || k === 'problem' ? 5200 : 3400);
    clearTimeout(toastTimer);
    el.dataset.kind = k;
    el.className = 'toast hvac-toast is-' + k + ' is-visible';
    el.textContent = text;
    el.hidden = false;
    toastTimer = setTimeout(() => {
      el.classList.remove('is-visible');
      el.hidden = true;
    }, ms);
  }

  // ---- Accessible <dialog> confirmation (falls back to window.confirm if unsupported) -------
  let confirmChain = Promise.resolve();
  function confirmDialog(title, body, okLabel = 'Confirm', cancelLabel = 'Cancel') {
    const run = () => new Promise(resolve => {
      const dlg = document.getElementById('hvac-confirm');
      const titleEl = document.getElementById('hc-title');
      const bodyEl = document.getElementById('hc-body');
      const cancelBtn = document.getElementById('hc-cancel');
      const okBtn = document.getElementById('hc-ok');
      if (!dlg || typeof dlg.showModal !== 'function' || !titleEl || !bodyEl || !cancelBtn || !okBtn) {
        const plain = [title, body].filter(Boolean).join('\n\n');
        resolve(typeof window.confirm === 'function' ? window.confirm(plain) : false);
        return;
      }
      titleEl.textContent = String(title || 'Confirm');
      bodyEl.replaceChildren();
      const lines = String(body || '').split('\n');
      lines.forEach((line, idx) => {
        if (idx > 0) bodyEl.append(document.createElement('br'));
        bodyEl.append(document.createTextNode(line));
      });
      okBtn.textContent = String(okLabel || 'Confirm');
      cancelBtn.textContent = String(cancelLabel || 'Cancel');

      let done = false;
      const finish = answer => {
        if (done) return;
        done = true;
        okBtn.removeEventListener('click', onOk);
        cancelBtn.removeEventListener('click', onCancel);
        dlg.removeEventListener('cancel', onCancel);
        dlg.removeEventListener('close', onClose);
        if (dlg.open) {
          try { dlg.close(); } catch (e) { /* already closed */ }
        }
        resolve(answer);
      };
      const onOk = () => finish(true);
      const onCancel = ev => {
        if (ev && ev.type === 'cancel') ev.preventDefault();
        finish(false);
      };
      const onClose = () => finish(false);

      okBtn.addEventListener('click', onOk);
      cancelBtn.addEventListener('click', onCancel);
      dlg.addEventListener('cancel', onCancel);
      dlg.addEventListener('close', onClose);
      try {
        dlg.showModal();
        okBtn.focus();
      } catch (e) {
        finish(typeof window.confirm === 'function' ? window.confirm([title, body].filter(Boolean).join('\n\n')) : false);
      }
    });
    const next = confirmChain.then(run, run);
    confirmChain = next.then(() => {}, () => {});
    return next;
  }

  // ---- Bounded LRU timezone wall-clock converter --------------------------------------------
  const tzConverters = new Map();
  function getTz() {
    return (document.body && document.body.dataset && document.body.dataset.tz) || 'UTC';
  }

  function createWallConverter(tz) {
    const zone = tz || getTz();
    if (tzConverters.has(zone)) return tzConverters.get(zone);
    const offsetCache = new Map();
    const partsFmt = new Intl.DateTimeFormat('en-US', {
      timeZone: zone,
      hourCycle: 'h23',
      year: 'numeric',
      month: 'numeric',
      day: 'numeric',
      hour: 'numeric',
      minute: 'numeric',
      second: 'numeric',
    });
    function wall(ms) {
      if (ms == null || !isFinite(ms)) return ms;
      const key = Math.floor(ms / 3600000);
      let off = offsetCache.get(key);
      if (off !== undefined) {
        offsetCache.delete(key);
        offsetCache.set(key, off);
        return ms + off;
      }
      const p = {};
      for (const part of partsFmt.formatToParts(key * 3600000)) {
        if (part.type !== 'literal') p[part.type] = +part.value;
      }
      off = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second) - key * 3600000;
      if (offsetCache.size >= OFFSET_CACHE_LIMIT) {
        const oldest = offsetCache.keys().next().value;
        offsetCache.delete(oldest);
      }
      offsetCache.set(key, off);
      return ms + off;
    }
    wall._cache = offsetCache;
    tzConverters.set(zone, wall);
    return wall;
  }

  function wall(ms, tzOverride) {
    return createWallConverter(tzOverride || getTz())(ms);
  }

  function todayLocal(tzOverride) {
    return new Intl.DateTimeFormat('en-CA', { timeZone: tzOverride || getTz() }).format(new Date());
  }

  function pickedSystem() {
    const q = new URLSearchParams(location.search).get('system');
    if (q && /^\d+$/.test(q)) return q;
    const sel = document.getElementById('system-pick');
    if (sel && /^\d+$/.test(sel.value)) return sel.value;
    const m = /(?:^|;\s*)system=(\d+)/.exec(document.cookie || '');
    return m ? m[1] : '1';
  }

  // ---- Theme Engine (Auto / Dark / Light) ---------------------------------------------------
  const VALID_THEMES = ['auto', 'dark', 'light'];
  const THEME_LABELS = { auto: 'Auto', dark: 'Dark', light: 'Light' };

  function getTheme() {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (VALID_THEMES.includes(saved)) return saved;
    } catch (e) { /* storage disabled */ }
    return 'auto';
  }

  function effectiveTheme(pref) {
    const p = VALID_THEMES.includes(pref) ? pref : getTheme();
    if (p === 'dark' || p === 'light') return p;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  function syncThemeButton(pref) {
    const btn = document.getElementById('theme-btn');
    if (!btn) return;
    const next = VALID_THEMES[(VALID_THEMES.indexOf(pref) + 1) % VALID_THEMES.length];
    const eff = effectiveTheme(pref);
    btn.dataset.themeMode = pref;
    btn.dataset.themeEffective = eff;
    btn.setAttribute('aria-label', 'Theme: ' + THEME_LABELS[pref] + ' (switch to ' + THEME_LABELS[next] + ')');
    btn.setAttribute('title', 'Theme: ' + THEME_LABELS[pref] + ' — click for ' + THEME_LABELS[next]);
    const lbl = btn.querySelector('[data-theme-label], .theme-label');
    if (lbl) lbl.textContent = THEME_LABELS[pref];
    else if (btn.children.length === 0) btn.textContent = THEME_LABELS[pref];
  }

  function applyTheme(pref, silent) {
    const mode = VALID_THEMES.includes(pref) ? pref : getTheme();
    if (mode === 'dark' || mode === 'light') document.documentElement.dataset.theme = mode;
    else delete document.documentElement.dataset.theme;
    syncThemeButton(mode);
    if (!silent) {
      const eff = effectiveTheme(mode);
      window.dispatchEvent(new CustomEvent('hvac:themechange', { detail: { preference: mode, effective: eff } }));
      if (typeof window.refreshHvacTheme === 'function') window.refreshHvacTheme();
    }
    return mode;
  }

  function setTheme(pref) {
    const mode = VALID_THEMES.includes(pref) ? pref : 'auto';
    try { localStorage.setItem(THEME_KEY, mode); } catch (e) { /* storage disabled */ }
    return applyTheme(mode, false);
  }

  function cycleTheme() {
    const cur = getTheme();
    const next = VALID_THEMES[(VALID_THEMES.indexOf(cur) + 1) % VALID_THEMES.length];
    return setTheme(next);
  }

  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onOsChange = () => {
      if (getTheme() === 'auto') applyTheme('auto', false);
    };
    if (typeof mq.addEventListener === 'function') mq.addEventListener('change', onOsChange);
  }

  // Apply stored theme immediately to minimize flash
  applyTheme(getTheme(), true);

  // ---- Wall / Kiosk Mode Controller ---------------------------------------------------------
  const BURN_OFFSETS = [[0, 0], [2, 0], [2, 2], [0, 2], [-2, 2], [-2, 0], [-2, -2], [0, -2], [2, -2]];
  let wallActive = false;
  let wallLocked = false;
  let wakeLockSentinel = null;
  let clockTimer = null;
  let burnTimer = null;
  let burnIdx = 0;

  function isNowPage() {
    return (document.body && document.body.dataset.page === 'now') || location.pathname === '/';
  }

  function reducedMotion() {
    return !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  }

  async function requestWakeLock() {
    if (!wallActive || document.hidden) return;
    if (!(navigator.wakeLock && typeof navigator.wakeLock.request === 'function')) return;
    try {
      if (wakeLockSentinel && !wakeLockSentinel.released) return;
      wakeLockSentinel = await navigator.wakeLock.request('screen');
      wakeLockSentinel.addEventListener('release', () => { wakeLockSentinel = null; });
    } catch (e) { /* permission or battery saver declined wake lock */ }
  }

  function releaseWakeLock() {
    if (!wakeLockSentinel) return;
    const s = wakeLockSentinel;
    wakeLockSentinel = null;
    try { s.release().catch(() => {}); } catch (e) { /* ignore */ }
  }

  function tickWallClock() {
    const el = document.getElementById('wall-clock');
    if (!el) return;
    try {
      el.textContent = new Intl.DateTimeFormat('en-US', {
        timeZone: getTz(),
        weekday: 'short',
        hour: 'numeric',
        minute: '2-digit',
        second: '2-digit',
      }).format(new Date());
    } catch (e) {
      el.textContent = new Date().toLocaleTimeString('en-US');
    }
  }

  function applyBurnShift(dx, dy) {
    const target = document.getElementById('now-cards') || document.getElementById('main');
    if (!target) return;
    if (!dx && !dy) target.style.transform = '';
    else target.style.transform = 'translate3d(' + dx + 'px, ' + dy + 'px, 0)';
  }

  function updateWallUrl(on) {
    if (!(window.history && typeof history.replaceState === 'function')) return;
    try {
      const u = new URL(location.href);
      if (on) u.searchParams.set('wall', '1');
      else u.searchParams.delete('wall');
      history.replaceState(null, '', u.pathname + u.search + u.hash);
    } catch (e) { /* ignore */ }
  }

  function setWallLocked(locked, announce) {
    wallLocked = !!locked;
    if (document.body) document.body.classList.toggle('wall-locked', wallLocked);
    try {
      if (wallLocked) sessionStorage.setItem(WALL_LOCK_KEY, '1');
      else sessionStorage.removeItem(WALL_LOCK_KEY);
    } catch (e) { /* storage disabled */ }
    const btn = document.getElementById('wall-lock-btn');
    if (btn) {
      btn.setAttribute('aria-pressed', String(wallLocked));
      btn.setAttribute('title', wallLocked ? 'Guest lock active — hold 1.2 s or tap to unlock' : 'Lock thermostat controls');
      const lbl = btn.querySelector('span');
      if (lbl) lbl.textContent = wallLocked ? 'Locked (hold)' : 'Guest Lock';
      else if (btn.children.length === 0) btn.textContent = wallLocked ? 'Locked (hold)' : 'Guest Lock';
    }
    if (announce) {
      toast(wallLocked ? 'Guest lock on. Hold Lock for 1.2 s or tap to unlock.' : 'Guest lock off.', 'info');
    }
  }

  function enterWallMode(opts) {
    if (!document.body) return;
    if (!isNowPage()) {
      location.assign('/?wall=1');
      return;
    }
    wallActive = true;
    document.body.classList.add('wall-mode');
    const bar = document.getElementById('wall-bar');
    if (bar) bar.hidden = false;
    const btn = document.getElementById('wall-btn');
    if (btn) btn.setAttribute('aria-pressed', 'true');
    if (!(opts && opts.keepUrl)) updateWallUrl(true);

    tickWallClock();
    clearInterval(clockTimer);
    clockTimer = setInterval(tickWallClock, 1000);

    clearInterval(burnTimer);
    burnIdx = 0;
    if (!reducedMotion()) {
      burnTimer = setInterval(() => {
        if (!wallActive || document.hidden) return;
        burnIdx = (burnIdx + 1) % BURN_OFFSETS.length;
        const [dx, dy] = BURN_OFFSETS[burnIdx];
        applyBurnShift(dx, dy);
      }, 15 * 60 * 1000);
    }

    try {
      if (sessionStorage.getItem(WALL_LOCK_KEY) === '1') setWallLocked(true, false);
    } catch (e) { /* ignore */ }
    requestWakeLock();
    window.dispatchEvent(new CustomEvent('hvac:wallmode', { detail: { active: true } }));
    setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
  }

  function exitWallMode() {
    if (!document.body) return;
    wallActive = false;
    document.body.classList.remove('wall-mode');
    setWallLocked(false, false);
    const btn = document.getElementById('wall-btn');
    if (btn) btn.setAttribute('aria-pressed', 'false');
    clearInterval(clockTimer);
    clockTimer = null;
    clearInterval(burnTimer);
    burnTimer = null;
    applyBurnShift(0, 0);
    releaseWakeLock();
    updateWallUrl(false);
    window.dispatchEvent(new CustomEvent('hvac:wallmode', { detail: { active: false } }));
    setTimeout(() => window.dispatchEvent(new Event('resize')), 60);
  }

  function toggleWallMode() {
    if (!isNowPage()) {
      location.assign('/?wall=1');
      return;
    }
    if (wallActive) exitWallMode();
    else enterWallMode();
  }

  function wireWallControls() {
    const wallBtn = document.getElementById('wall-btn');
    if (wallBtn && !wallBtn.dataset.wallWired) {
      wallBtn.dataset.wallWired = '1';
      wallBtn.addEventListener('click', toggleWallMode);
    }
    const exitBtn = document.getElementById('wall-exit-btn');
    if (exitBtn && !exitBtn.dataset.wallWired) {
      exitBtn.dataset.wallWired = '1';
      exitBtn.addEventListener('click', exitWallMode);
    }
    const lockBtn = document.getElementById('wall-lock-btn');
    if (lockBtn && !lockBtn.dataset.wallWired) {
      lockBtn.dataset.wallWired = '1';
      let holdTimer = null;
      let heldUnlocked = false;
      const cancelHold = () => {
        if (holdTimer) {
          clearTimeout(holdTimer);
          holdTimer = null;
        }
        lockBtn.classList.remove('is-holding');
      };
      lockBtn.addEventListener('pointerdown', ev => {
        if (!wallLocked || ev.button > 0) return;
        heldUnlocked = false;
        lockBtn.classList.add('is-holding');
        holdTimer = setTimeout(() => {
          holdTimer = null;
          heldUnlocked = true;
          lockBtn.classList.remove('is-holding');
          setWallLocked(false, true);
        }, 1200);
      });
      lockBtn.addEventListener('pointerup', cancelHold);
      lockBtn.addEventListener('pointerleave', cancelHold);
      lockBtn.addEventListener('pointercancel', cancelHold);
      lockBtn.addEventListener('click', async ev => {
        if (heldUnlocked) {
          heldUnlocked = false;
          ev.preventDefault();
          return;
        }
        if (!wallLocked) {
          setWallLocked(true, true);
        } else {
          const ok = await confirmDialog(
            'Unlock thermostat controls?',
            'Guest lock is active on this display. Unlock setpoint and mode controls?',
            'Unlock',
          );
          if (ok) setWallLocked(false, true);
        }
      });
    }

    // Intercept clicks inside #now-control when guest lock is active
    const ctrlSec = document.getElementById('now-control');
    if (ctrlSec && !ctrlSec.dataset.lockGuardWired) {
      ctrlSec.dataset.lockGuardWired = '1';
      ctrlSec.addEventListener('click', ev => {
        if (!wallLocked) return;
        const interactive = ev.target && ev.target.closest('button, input, select, summary');
        if (!interactive) return;
        ev.preventDefault();
        ev.stopImmediatePropagation();
        toast('Controls are locked. Hold Lock for 1.2 s or tap Lock to unlock.', 'caution');
      }, true);
    }

    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && wallActive) {
        tickWallClock();
        requestWakeLock();
      }
    });
    window.addEventListener('pagehide', () => {
      clearInterval(clockTimer);
      clearInterval(burnTimer);
      releaseWakeLock();
    });

    if (isNowPage() && new URLSearchParams(location.search).get('wall') === '1') {
      enterWallMode({ keepUrl: true });
    }
  }

  function wireThemeButton() {
    const btn = document.getElementById('theme-btn');
    if (!btn) return;
    syncThemeButton(getTheme());
    if (!btn.dataset.themeWired) {
      btn.dataset.themeWired = '1';
      btn.addEventListener('click', () => {
        const next = cycleTheme();
        toast('Theme: ' + THEME_LABELS[next], 'info', 1800);
      });
    }
  }

  function initDom() {
    wireThemeButton();
    wireWallControls();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initDom);
  else initDom();

  window.HVACCore = {
    h,
    toast,
    confirmDialog,
    wall,
    createWallConverter,
    todayLocal,
    pickedSystem,
    getTheme,
    setTheme,
    applyTheme,
    effectiveTheme,
    cycleTheme,
    wallMode: {
      isActive: () => wallActive,
      isLocked: () => wallLocked,
      enter: enterWallMode,
      exit: exitWallMode,
      toggle: toggleWallMode,
      setLocked: setWallLocked,
    },
  };
})();
