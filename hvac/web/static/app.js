/* HVAC Insight dashboard. Every page draws from the JSON API; text always goes in with textContent
   (never as markup), so log notes and file names cannot inject markup.
   Each page answers questions: an .answer sentence built from the API's numbers (the key number in .num),
   a chart, then quieter details. Anything the API cannot answer yet is shown in a .waiting block that
   names what is missing (the API's own reason). The rail (rail.js) gets each page's temperatures. */
'use strict';
(function () {
  const Core = window.HVACCore || {};
  const TZ = document.body.dataset.tz || 'UTC';
  const PAGE = document.body.dataset.page;

  // ---- small helpers ------------------------------------------------------------------
  const h = Core.h || function (tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === false || v == null) continue;
      if (k === 'class') e.className = v;
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? '' : v);
    }
    for (const kid of kids.flat()) {
      if (kid == null || kid === false) continue;
      e.append(kid.nodeType ? kid : String(kid));
    }
    return e;
  };
  const toast = (msg, kind, ms) => { if (Core.toast) Core.toast(msg, kind, ms); };
  const confirmDialog = (title, body, okLabel) => Core.confirmDialog
    ? Core.confirmDialog(title, body, okLabel)
    : Promise.resolve(window.confirm([title, body].filter(Boolean).join('\n\n')));

  const $ = (sel, root) => (root || document).querySelector(sel);
  const fin = v => typeof v === 'number' && isFinite(v);
  const num = (v, d) => fin(v) ? Number(v).toLocaleString('en-US', { minimumFractionDigits: d == null ? 1 : d, maximumFractionDigits: d == null ? 1 : d }).replace(/^-/, '−') : '–';
  const text = (id, s) => { const e = document.getElementById(id); if (e) e.textContent = s; return e; };
  const clean = kids => kids.flat().filter(k => k != null && k !== false);
  const add = (el, ...kids) => { el.append(...clean(kids)); return el; };
  const fill = (el, ...kids) => { el.replaceChildren(...clean(kids)); return el; };
  const put = (id, ...kids) => { const e = document.getElementById(id); if (e) e.replaceChildren(...kids.flat().filter(k => k != null && k !== false)); return e; };
  const cssVar = (name, fb) => (getComputedStyle(document.documentElement).getPropertyValue(name) || '').trim() || fb;
  const C = { warm: '#D9412B', sun: '#F6A21E' };
  function refreshPalette() {
    C.ink = cssVar('--ink', '#1E2A36');
    C.ink2 = cssVar('--ink-2', '#5B6878');
    C.rule = cssVar('--rule', '#CBD3DC');
    C.action = cssVar('--action', '#2F6FA6');
    C.ok = cssVar('--ok', '#166534');
    C.caution = cssVar('--caution', '#92400E');
    C.problem = cssVar('--problem', '#B91C1C');
  }
  refreshPalette();

  const isCoarse = () => !!(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
  const isNarrow = () => window.innerWidth <= 760;
  const gridTop = (desktop, mobile) => isNarrow() ? mobile : desktop;
  const Thermal = window.Thermal || { stops: ['#1B1446', '#7A1F7E', '#D9412B', '#F6A21E', '#FDF1B0'], lo: -5, hi: 75, color: () => C.warm };
  const rgba = (hex, a) => {
    if (!hex || hex[0] !== '#') return 'rgba(128,128,128,' + a + ')';
    const n = hex.replace('#', '');
    const full = n.length === 3 ? n.split('').map(ch => ch + ch).join('') : n;
    return 'rgba(' + [0, 2, 4].map(i => parseInt(full.slice(i, i + 2), 16)).join(',') + ',' + a + ')';
  };
  const esc = s => String(s).replace(/[&<>"']/g, ch => '&#' + ch.charCodeAt(0) + ';');
  const rail = (markers, opts) => { if (window.Rail) window.Rail.set(markers, opts); };

  // the key number of a sentence, and its unit
  const N = (v, d, unit) => [h('span', { class: 'num' }, num(v, d)), ...(unit ? [h('span', { class: 'unit' }, unit)] : [])];
  const NT = (txt, unit) => [h('span', { class: 'num' }, txt), ...(unit ? [h('span', { class: 'unit' }, unit)] : [])];
  // a duration as numbers with h / min units
  function D(min) {
    if (!fin(min)) return NT('–');
    const m = Math.round(min);
    return m >= 60 ? [...NT(String(Math.floor(m / 60)), 'h'), ' ', ...NT(String(m % 60).padStart(2, '0'), 'min')] : NT(String(m), 'min');
  }
  const sentence = s => { s = String(s || '').trim(); if (!s) return s; s = s[0].toUpperCase() + s.slice(1); return /[.!?]$/.test(s) ? s : s + '.'; };
  const waiting = msg => h('p', { class: 'waiting' }, sentence(msg || 'not enough data yet'));
  const range = (iv, d, unit) => iv && fin(iv[0]) && fin(iv[1]) ? num(iv[0], d) + ' to ' + num(iv[1], d) + (unit ? '\u00A0' + unit : '') : null;
  const CONF_LABEL = { A: 'high confidence', B: 'good confidence', C: 'rough estimate', D: 'low confidence', insufficient: 'low confidence' };
  const gradeOf = r => {
    const plain = CONF_LABEL[r.grade] || 'rough estimate';
    const tech = r.grade === 'insufficient' ? 'fit: insufficient' : 'fit grade ' + r.grade;
    return h('span', {
      class: 'grade grade-' + r.grade,
      title: 'How reliable this estimate is — not a grade of your house or heat pump (n = ' + r.n + ').',
    }, h('span', { class: 'g-plain' }, plain), h('span', { class: 'g-tech' }, tech));
  };
  // The heating and cooling baselines (cp_heat, cp_cool and their night-only forms) give an early estimate from 5 usable days
  // (render_result's `early`: days_have of days_needed) and a full result from 21.
  const EARLY_KINDS = ['cp_heat', 'cp_cool', 'cp_heat_night', 'cp_cool_night'];
  const isEarly = r => !!(r && r.ok && r.early);
  function earlyNote(r, iv) {
    const e = r.early || {}, have = e.days_have, need = e.days_needed;
    const known = fin(have) && fin(need) && need > 0;
    return h('p', { class: 'more' }, (iv ? '90% range ' + iv + ', b' : 'B') + 'ased on ' + (known ? have + ' of ' + need : 'only a few') + ' days. The range narrows as days add up; ', gradeOf(r), '.',
      known ? h('span', { class: 'cue', role: 'img', 'aria-label': have + ' of ' + need + ' days' }, h('i', { style: 'width:' + Math.min(100, Math.round(100 * have / need)) + '%' })) : null);
  }
  const EARLY_WAIT = ' An early estimate appears at 5 usable days and a full result at 21.';
  const waitingFor = (r, early) => waiting(((r && r.message) || 'not enough data yet') + (early && !/early estimate/i.test((r && r.message) || '') ? (/[.!?]$/.test(((r && r.message) || '').trim()) ? '' : '.') + EARLY_WAIT : ''));

  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (r.status === 401) {
      location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
      return new Promise(() => {});
    }
    let body = null;
    try { body = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.detail) || ('the server answered ' + r.status));
    return body;
  }
  const sendJson = (method, path, data) =>
    api(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });

  const fmtClock = new Intl.DateTimeFormat('en-US', { timeZone: TZ, hour: 'numeric', minute: '2-digit' });
  const fmtStamp = new Intl.DateTimeFormat('en-US', { timeZone: TZ, month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const fmtDay = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' });
  const fmtWallAxis = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const clock = ms => ms == null ? '–' : fmtClock.format(ms);
  const stamp = ms => ms == null ? '–' : fmtStamp.format(ms);
  const day = iso => iso ? fmtDay.format(new Date(iso.slice(0, 10) + 'T12:00:00Z')) : '–';
  const todayLocal = () => Core.todayLocal ? Core.todayLocal(TZ) : new Intl.DateTimeFormat('en-CA', { timeZone: TZ }).format(new Date());
  function duration(min) {
    if (min == null || !isFinite(min)) return '–';
    const m = Math.round(min);
    return m >= 60 ? Math.floor(m / 60) + '\u00A0h ' + String(m % 60).padStart(2, '0') + '\u00A0min' : m + '\u00A0min';
  }
  const ago = s => s < 120 ? Math.round(s) + '\u00A0s' : s < 7200 ? Math.round(s / 60) + '\u00A0min' : Math.round(s / 3600) + '\u00A0h';

  // Bounded LRU offset cache for the display time zone so charts can show wall-clock time in `tz`.
  const OFFSET_CACHE_LIMIT = 512;
  const offsetCache = new Map();
  const partsFmt = new Intl.DateTimeFormat('en-US', {
    timeZone: TZ, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric',
  });
  function wall(ms) {
    if (Core.wall) return Core.wall(ms, TZ);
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
    if (offsetCache.size >= OFFSET_CACHE_LIMIT) offsetCache.delete(offsetCache.keys().next().value);
    offsetCache.set(key, off);
    return ms + off;
  }

  function showBanner(b) {
    const el = document.getElementById('banner');
    if (!el) return;
    if (!b) { el.hidden = true; el.textContent = ''; return; }
    el.hidden = false;
    el.className = 'banner ' + b.level;
    el.textContent = b.text;
  }

  // An analysis result from render_result() as part of an answer: the value (large), its unit, then
  // "90% range lo to hi, grade A, from n days" - or the reason it refused, in a .waiting block.
  function hvacResult(el, r, opts) {
    opts = opts || {};
    el.replaceChildren();
    if (!r || !r.ok) { el.append(waitingFor(r, opts.early)); return; }
    const keys = opts.keys || Object.keys(r.values);
    for (const k of keys) {
      const v = r.values[k];
      if (!fin(v)) continue;
      const iv = range(r.intervals[k], opts.digits);
      const early = isEarly(r);
      el.append(h('p', {}, early ? 'Early estimate: ' + (opts.before || '').toLowerCase() : opts.before || '', opts.labels && opts.labels[k] ? opts.labels[k] + ' ' : '', ...N(v, opts.digits, opts.unit), opts.after || ''),
        early ? earlyNote(r, iv) : h('p', { class: 'more' }, (iv ? '90% range ' + iv + ', ' : ''), gradeOf(r), ', from ' + r.n + ' ' + (opts.n || 'days') + '.'));
    }
  }

  // ---- charts: the theme comes from theme.js; these add the rail's thermal colors ----------
  let charts = [];
  const redrawCallbacks = new Set();
  function registerRedraw(fn) {
    if (typeof fn === 'function') redrawCallbacks.add(fn);
  }
  function runRedraws() {
    refreshPalette();
    for (const fn of Array.from(redrawCallbacks)) {
      try { fn(); } catch (e) { /* isolate redraw errors */ }
    }
  }
  function chartIn(id) {
    const el = document.getElementById(id);
    if (!el) return null;
    const existing = echarts.getInstanceByDom(el);
    if (existing) return existing;
    const c = echarts.init(el);
    charts.push(c);
    return c;
  }
  let resizeTimer = null;
  let lastNarrow = isNarrow();
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      charts = charts.filter(c => c && !(typeof c.isDisposed === 'function' && c.isDisposed()));
      const nowNarrow = isNarrow();
      if (nowNarrow !== lastNarrow) {
        lastNarrow = nowNarrow;
        runRedraws();
      }
      charts.forEach(c => { try { c.resize(); } catch (e) { /* ignore */ } });
    }, 120);
  });
  window.addEventListener('hvac:themechange', runRedraws);
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (typeof mq.addEventListener === 'function') {
      mq.addEventListener('change', () => {
        if (!document.documentElement.dataset.theme) runRedraws();
      });
    }
  }

  // color a series by its temperature (dimension `dim`) on the rail's scale
  const thermalMap = (seriesIndex, dim) => ({ type: 'continuous', show: false, seriesIndex, dimension: dim, min: Thermal.lo, max: Thermal.hi, inRange: { color: Thermal.stops } });
  const emptyChart = (id, msg) => { const e = document.getElementById(id); if (e) { e.hidden = true; } return msg; };

  // Clipped [0, 100]% regression line endpoints for scatter plots
  function clippedDutyLine(lo, hi, intercept, slope) {
    const a = intercept * 100, b = slope * 100;
    if (!fin(a) || !fin(b) || !fin(lo) || !fin(hi)) return [];
    if (Math.abs(b) < 1e-9) {
      return a >= 0 && a <= 100 ? [[lo, +a.toFixed(1)], [hi, +a.toFixed(1)]] : [];
    }
    const xAt0 = -a / b;
    const xAt100 = (100 - a) / b;
    const x0 = Math.max(lo, Math.min(xAt0, xAt100));
    const x1 = Math.min(hi, Math.max(xAt0, xAt100));
    if (x0 > x1) return [];
    const y0 = Math.max(0, Math.min(100, a + b * x0));
    const y1 = Math.max(0, Math.min(100, a + b * x1));
    return [[x0, +y0.toFixed(1)], [x1, +y1.toFixed(1)]];
  }

  // ---- Now page day chart (temperatures above, RUN strip below, unified tooltip) -------------
  let dayChartSeq = 0;
  let dayChartAbort = null;
  let lastDayChartPayload = null;

  function renderDayChart(payload) {
    if (!payload) return;
    const { d, begin, end } = payload;
    const box = document.getElementById('day');
    if (!box) return;
    const zip = (t, v) => t.map((x, i) => [wall(x), fin(v[i]) ? v[i] : null]);
    const inside = zip(d.series.ts, d.series.indoor), outside = zip(d.weather.ts, d.weather.temp);
    box.hidden = !inside.some(p => p[1] !== null) && !outside.some(p => p[1] !== null);
    if (box.hidden) return;
    const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
    const colorBand = b => css(b.mode === 'cool' ? '--action' : b.aux ? '--t1' : '--t2');
    const keyAux = document.getElementById('key-aux');
    const keyCool = document.getElementById('key-cool');
    if (keyAux) keyAux.hidden = !d.bands.running.some(b => b.aux);
    if (keyCool) keyCool.hidden = !d.bands.running.some(b => b.mode === 'cool');
    const chart = dayChart.chart || (dayChart.chart = chartIn('day-chart'));
    if (!chart) return;
    const extra = ['#2E9C8F', '#B36BD4', '#5C8F3A', '#C25A7A', '#8A7A2E', '#4C78C9'];
    const sensors = (d.rooms || []).filter(r => r.ts.length);
    const keyRooms = document.getElementById('key-rooms');
    if (keyRooms) {
      keyRooms.replaceChildren(...sensors.map((r, i) => {
        const swatch = h('i', {});
        swatch.style.background = extra[i % extra.length];
        return h('b', {}, swatch, r.name);
      }));
    }
    const wallBands = (d.bands.running || []).map(b => ({
      start: wall(b.start),
      end: wall(b.end),
      mode: b.mode,
      aux: !!b.aux,
      color: colorBand(b),
    }));
    const runStateAt = tWall => {
      for (const b of wallBands) {
        if (tWall >= b.start && tWall <= b.end) {
          if (b.mode === 'cool') return 'Cooling';
          return b.aux ? 'Heating + backup heat' : 'Heating';
        }
      }
      return 'Idle';
    };
    const line = (name, data, color, width, extraOpts) => Object.assign({ name, type: 'line', showSymbol: false, data, lineStyle: { width, color }, itemStyle: { color } }, extraOpts);
    chart.setOption({
      useUTC: true,
      animation: false,
      grid: [{ left: 48, right: 14, top: 16, bottom: 74 }, { left: 48, right: 14, height: 22, bottom: 30 }],
      tooltip: {
        trigger: 'axis',
        confine: true,
        formatter: params => {
          if (!Array.isArray(params) || !params.length) return '';
          const firstVal = params.find(p => Array.isArray(p.value) && fin(p.value[0]));
          const tWall = firstVal ? firstVal.value[0] : null;
          const lines = [];
          if (tWall != null) lines.push('<strong>' + esc(fmtWallAxis.format(tWall)) + '</strong>');
          const seen = new Set();
          for (const p of params) {
            if (!p.seriesName || seen.has(p.seriesName)) continue;
            seen.add(p.seriesName);
            const v = Array.isArray(p.value) ? p.value[1] : p.value;
            const shownVal = fin(v) ? v.toFixed(1) + '\u00A0°F' : 'no reading';
            lines.push((p.marker || '') + esc(p.seriesName) + ': <strong>' + esc(shownVal) + '</strong>');
          }
          if (tWall != null) lines.push('Run state: <strong>' + esc(runStateAt(tWall)) + '</strong>');
          return lines.join('<br>');
        },
      },
      axisPointer: { link: [{ xAxisIndex: 'all' }] },
      xAxis: [0, 1].map(i => ({ type: 'time', gridIndex: i, min: wall(begin), max: wall(end), axisLine: { show: i === 1 }, axisTick: { show: false }, axisLabel: { show: i === 1, hideOverlap: true }, splitLine: { show: false } })),
      yAxis: [
        { type: 'value', scale: true, axisLabel: { formatter: '{value}°' } },
        {
          type: 'value', gridIndex: 1, min: 0, max: 1,
          axisLine: { show: false }, axisTick: { show: false }, splitLine: { show: false }, axisLabel: { show: false },
          name: 'RUN', nameLocation: 'middle', nameRotate: 0, nameGap: 18,
          nameTextStyle: { color: C.ink2, fontSize: 10, fontWeight: 700, letterSpacing: 1 },
        },
      ],
      visualMap: [thermalMap(0, 1)],
      series: [
        { name: 'Outside', type: 'line', showSymbol: false, smooth: true, lineStyle: { width: 4 }, areaStyle: { opacity: 0.22 }, data: outside },
        line('Inside', inside, C.ink, 2.5),
        ...sensors.map((r, i) => line(r.name, zip(r.ts, r.temp), extra[i % extra.length], 1.8, r.place === 'outside' ? { lineStyle: { width: 1.8, type: 'dotted', color: extra[i % extra.length] } } : {})),
        line('Set to', zip(d.series.ts, d.series.setpoint), C.ink2, 1.5, { step: 'end', lineStyle: { width: 1.5, type: 'dashed', color: C.ink2 } }),
        {
          type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: [], silent: true, tooltip: { show: false },
          markArea: { silent: true, data: wallBands.map(b => [{ xAxis: b.start, itemStyle: { color: b.color } }, { xAxis: b.end }]) },
        },
      ],
    }, true);
  }

  async function dayChart(serverNow, hours = 24) {
    const seq = ++dayChartSeq;
    if (dayChartAbort) {
      try { dayChartAbort.abort(); } catch (e) { /* ignore */ }
    }
    const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
    dayChartAbort = ctrl;
    const end = serverNow || Date.now(), begin = end - hours * 3600000;   // the app's clock, not the browser's
    let d;
    try {
      d = await api(
        '/api/timeline?start=' + encodeURIComponent(new Date(begin).toISOString()) + '&end=' + encodeURIComponent(new Date(end).toISOString()),
        ctrl ? { signal: ctrl.signal } : undefined,
      );
    } catch (e) {
      if (e && e.name === 'AbortError') return;
      return;
    }
    if (seq !== dayChartSeq) return;
    lastDayChartPayload = { d, begin, end };
    renderDayChart(lastDayChartPayload);
  }

  // while the heating model waits for enough cold days, show how far along it is instead of the refusal
  // fills one progress meter (ids starting with prefix) and shows it instead of the answer it waits for
  function dayMeter(prefix, answerId, days, p) {
    const meter = document.getElementById(prefix), answer = document.getElementById(answerId);
    meter.hidden = !p;
    answer.hidden = !!p;
    if (!p) return false;
    const pct = v => Math.min(100, v / p.full * 100) + '%';
    const early = p.have < p.early;
    text(prefix + '-say', p.have + ' of ' + (early ? p.early + ' ' + days + ' until the first estimate' : p.full + ' ' + days + ' until the full picture'));
    const bar = document.getElementById(prefix + '-bar');
    bar.setAttribute('aria-valuemax', p.full);
    bar.setAttribute('aria-valuenow', p.have);
    document.getElementById(prefix + '-fill').style.width = pct(p.have);
    document.getElementById(prefix + '-mark').style.left = pct(p.early);
    document.getElementById(prefix + '-early').style.left = pct(p.early);
    text(prefix + '-early', p.early + ' days: first estimate');
    text(prefix + '-full', p.full + ': full picture');
    return true;
  }
  function heatProgress(p) {
    if (dayMeter('meter', 'now-heatloss', 'cold days', p)) text('now-normalyear', 'This appears once the estimate above does.');
  }

  // ---- hot weather, for the Now page and the weather page ------------------------------------------
  const hotVerdict = (high, limit) => limit == null ? null : high >= limit ? ['status-problem', 'Yes, it may be.'] : high >= limit - 5 ? ['status-caution', 'Possibly.'] : ['status-ok', 'No.'];
  const holdSentence = d => d.hold_h != null ? 'with the cooling off the house would take ' + num(d.hold_h, 1) + '\u00A0h to warm 10\u00A0°F' : null;

  function nowHot(hot, box) {
    const d = hot.day, lim = hot.limit;
    if (d.ok) {
      const verdict = hotVerdict(d.high_f, lim && lim.limit_f), hold = holdSentence(d);
      fill(box, verdict ? h('span', { class: verdict[0] }, verdict[1]) : null, verdict ? ' ' : null,
        d.day === 'today' ? 'The hottest still to come today is ' : 'Tomorrow\'s high is ', ...N(d.high_f, 0, '°F'), hold ? '; ' + hold + '.' : '.');
    } else box.replaceChildren(h('span', { class: 'waiting' }, sentence(d.message)));
    text('now-cold-sub', lim ? 'The heat pump keeps up until it is about ' + num(lim.limit_f, 0) + '\u00A0°F outside' + (lim.interval ? ' (' + range(lim.interval, 0) + ')' : '') + ', from the ' + (lim.kind === 'hot_limit_phys' ? 'thermal model' : 'measured hours') + '.' : 'The hot limit is not known yet: it needs hot days of cooling.');
  }

  /* What the Now page says about running and the setting. In auto the direction is what the equipment last did; until
     it has done something, mode_name is "auto" and both setpoints are shown. */
  function nowWords(s) {
    const word = s.mode_name === 'cool' ? 'cooling' : s.mode_name === 'auto' ? null : 'heating';
    const status = s.running ? word || 'running'
      : s.running == null ? 'Not known. The thermostat does not say whether it is running.'
        : s.mode_name === 'off' ? 'No, the system is switched off.' : 'No, it is idle.';
    const auto = s.auto ? ' (auto mode)' : '';
    const setting = s.mode_name === 'auto'
      ? 'Set to ' + num(s.heat_sp, 0) + ' °F for heating and ' + num(s.cool_sp, 0) + ' °F for cooling' + auto
      : 'Set to ' + num(s.setpoint, 0) + ' °F for ' + (s.mode_name === 'off' ? 'nothing (off)' : word) + auto;
    return { status, setting };
  }
  // end nowWords

  // Visual 24-hour day/sleep preview bar for the Autopilot schedule form
  function isSleepHour(hr, start, end) {
    if (start === end) return false;
    return start < end ? (hr >= start && hr < end) : (hr >= start || hr < end);
  }
  function fmtHour12(hr) {
    const h12 = hr % 12 === 0 ? 12 : hr % 12;
    return h12 + (hr < 12 ? '\u00A0AM' : '\u00A0PM');
  }
  function currentLocalHour() {
    try {
      const parts = new Intl.DateTimeFormat('en-US', { timeZone: TZ, hourCycle: 'h23', hour: 'numeric' }).formatToParts(new Date());
      const hr = parts.find(p => p.type === 'hour');
      return hr ? Number(hr.value) % 24 : -1;
    } catch (e) { return -1; }
  }
  function renderSchedBar(formEl) {
    const bar = document.getElementById('ctrl-sched-bar');
    if (!bar || !formEl) return;
    const f = formEl.elements;
    const sStart = Math.max(0, Math.min(23, Number(f.sleep_start && f.sleep_start.value) || 0));
    const sEnd = Math.max(0, Math.min(23, Number(f.sleep_end && f.sleep_end.value) || 0));
    const hHeat = f.home_heat ? f.home_heat.value : '68';
    const sHeat = f.sleep_heat ? f.sleep_heat.value : '66';
    const hCool = f.home_cool ? f.home_cool.value : '73';
    const sCool = f.sleep_cool ? f.sleep_cool.value : '72';
    const nowHr = currentLocalHour();
    const slots = [];
    for (let hr = 0; hr < 24; hr++) {
      const sleeping = isSleepHour(hr, sStart, sEnd);
      const cls = (sleeping ? 'is-sleep' : 'is-home') + (hr === nowHr ? ' is-now' : '');
      slots.push(h('span', {
        class: cls,
        'data-phase': sleeping ? 'sleep' : 'home',
        title: fmtHour12(hr) + ': ' + (sleeping ? 'Sleep (' + sHeat + '°/' + sCool + '°)' : 'Home (' + hHeat + '°/' + hCool + '°)') + (hr === nowHr ? ' · now' : ''),
      }));
    }
    bar.setAttribute('title', 'Sleep: ' + fmtHour12(sStart) + ' to ' + fmtHour12(sEnd) + ' (' + sHeat + '°/' + sCool + '°) · Home: ' + hHeat + '°/' + hCool + '°');
    bar.replaceChildren(...slots);
  }

  // ---- Now ------------------------------------------------------------------------------
  async function pageNow() {
    let first = true, serverNow = null, serverAt = 0, chartHours = 24, inFlight = false, loadTimer = null, chartTimer = null;
    let latestOutdoorF = null;
    const currentNow = () => serverNow == null ? Date.now() : serverNow + Math.max(0, Date.now() - serverAt);

    registerRedraw(() => {
      if (lastDayChartPayload) renderDayChart(lastDayChartPayload);
    });

    function updateWallOutdoor(j) {
      const outEl = document.getElementById('wall-out');
      if (!outEl) return;
      const parts = [];
      if (j.outdoor && fin(j.outdoor.temp)) parts.push('Out ' + num(j.outdoor.temp, 1) + '\u00A0°F');
      if (j.hot && j.hot.day && j.hot.day.ok && fin(j.hot.day.high_f)) {
        parts.push((j.hot.day.day === 'today' ? 'High ' : 'Tmrw ') + num(j.hot.day.high_f, 0) + '\u00A0°F');
      } else if (j.cold && j.cold.tonight && j.cold.tonight.ok && fin(j.cold.tonight.low_f)) {
        parts.push('Low ' + num(j.cold.tonight.low_f, 0) + '\u00A0°F');
      }
      outEl.textContent = parts.join(' · ');
    }

    async function load() {
      if (inFlight) return;
      inFlight = true;
      let j;
      try { j = await api('/api/now'); } catch (e) {
        setOfflinePill();
        showBanner({ level: 'error', text: 'Cannot reach the dashboard server (' + e.message + '). Check that HVAC Insight is running on this PC.' });
        inFlight = false;
        return;
      }
      serverNow = j.now;
      serverAt = Date.now();
      inFlight = false;
      applyStatusPill(j.collector);
      const s = j.state;
      showBanner(!s && j.banner && j.banner.level === 'info' ? null : j.banner);   // the first answer already says there is no data
      const status = document.getElementById('now-status');
      const hero = document.querySelector('.today');
      if (hero) {
        if (!s || !s.fresh) hero.removeAttribute('data-run-state');
        else if (s.running && s.mode_name === 'cool') hero.dataset.runState = 'cooling';
        else if (s.running) hero.dataset.runState = 'heating';
        else hero.dataset.runState = 'idle';
      }
      status.className = '';
      if (!s) {
        status.className = 'waiting';
        status.textContent = 'Nothing has been recorded from the thermostat yet. The first reading appears here within a minute of the collector connecting.';
        text('now-since', '');
      } else if (!s.fresh) {
        status.className = 'stale';
        status.replaceChildren(h('span', { class: 'status-caution' }, 'Not known right now.'), ' The thermostat has been silent since ' + stamp(s.ts) + '.');
        text('now-since', '');
      } else if (s.running) {
        const mins = j.running_since ? (j.now - j.running_since) / 60000 : null;
        const what = nowWords(s).status;
        status.replaceChildren('Yes, ' + (what === 'running' ? 'it is running' : what) + (s.aux_power ? ' with the backup heat on' : '') + (mins != null ? ' for ' : ''), ...(mins != null ? D(mins) : []), '.');
        text('now-since', j.running_since ? 'Since ' + clock(j.running_since) + '.' : '');
      } else {
        status.replaceChildren(nowWords(s).status);
        text('now-since', s.mode_name === 'off' ? '' : [s.idle_since ? 'Stopped at ' + clock(s.idle_since) + '.' : '', s.hold_active ? 'Holding the setting.' : ''].join(' ').trim());
      }
      put('now-indoor', ...(s && fin(s.indoor_temp) ? N(s.indoor_temp, 1, '°F') : [h('span', { class: 'waiting' }, 'No reading yet.')]));
      text('now-setpoint', s ? nowWords(s).setting + (fin(s.indoor_rh) ? ', ' + num(s.indoor_rh, 0) + '% humidity.' : '.') : '');
      const o = j.outdoor;
      latestOutdoorF = o && fin(o.temp) ? o.temp : null;
      put('now-outdoor', ...(o && fin(o.temp) ? N(o.temp, 1, '°F') : [h('span', { class: 'waiting' }, 'No recent weather.')]));
      text('now-outdoor-sub', o ? 'Wind ' + num(o.wind, 0) + '\u00A0mph' + (!fin(o.ghi) || !(o.sun_elevation > 0) ? '' : o.ghi > 450 ? ', bright sun' : o.ghi > 150 ? ', some sun' : ', little sun') + (o.station ? ' · ' + o.station + (fin(o.ts) && fin(j.now) && j.now - o.ts >= 60000 ? ' (' + ago((j.now - o.ts) / 1000) + ' ago)' : '') : '') + '.' : 'Weather is fetched every 15 minutes once the location is set in Settings.');
      updateWallOutdoor(j);
      rail(o && fin(o.temp) ? [{ temp: o.temp, label: 'now outside', kind: 'now' }] : [], { animate: first });
      first = false;

      if (!j.today.coverage_pct) {
        put('now-today', h('span', { class: 'waiting' }, 'No readings today yet, so no runtime to count.'));
        text('now-today-sub', '');
      } else {
        put('now-today', ...D(j.today.runtime_min));
        const y = j.today.yesterday;
        const gaps = j.today.coverage_pct < 95 ? 'Readings cover ' + num(j.today.coverage_pct, 0) + '% of today.' : '';
        const whole = min => { const sp = document.createElement('span'); sp.className = 'whole'; sp.append(...D(min), '.'); return sp; };   // never split "6 h 02 min"
        const extra = [];
        if (fin(j.today.duty_pct)) extra.push(num(j.today.duty_pct, 0) + '% duty');
        if (fin(j.today.cycles)) extra.push(j.today.cycles + (j.today.cycles === 1 ? ' cycle' : ' cycles'));
        put('now-today-sub', ...(y ? ['By this time yesterday: ', whole(y.by_now_min), ' All of yesterday: ', whole(y.runtime_min)] : ['So far today.']),
          extra.length ? ' · ' + extra.join(', ') + '.' : '', gaps ? ' ' + gaps : '');
      }
      const ye = j.yesterday_expected;
      const yeEl = document.getElementById('now-expected');
      if (yeEl) {
        yeEl.hidden = !ye;
        if (ye) {
          const sign = ye.diff_pct > 0 ? '+' : ye.diff_pct < 0 ? '−' : '';
          yeEl.textContent = 'Yesterday ran ' + num(ye.actual_min, 0) + '\u00A0min (' + sign + num(Math.abs(ye.diff_pct), 0) + '% vs. expected ' + num(ye.expected_min, 0) + '\u00A0min for that weather).';
        }
      }
      const rc = document.getElementById('now-ratings'), rg = document.getElementById('now-ratings-grid');
      if (rc && rg && j.ratings) {
        const items = [...(j.ratings.equipment || []), ...(j.ratings.house || [])];
        rg.replaceChildren(...items.map(it => {
          const pillCls = it.status === 'ok' ? 'grade-A' : it.status === 'caution' ? 'grade-C' : it.status === 'problem' ? 'grade-D' : '';
          return h('div', { class: 'score-tile' },
            h('span', { class: 'score-title' }, it.title),
            h('span', { class: 'grade ' + pillCls },
              h('span', { class: 'g-plain' }, it.label_plain),
              h('span', { class: 'g-tech' }, it.label_tech)),
            h('p', { class: 'score-detail g-plain' }, it.detail_plain),
            h('p', { class: 'score-detail g-tech' }, it.detail_tech));
        }));
        rc.hidden = items.length === 0;
      }

      const fcSec = document.getElementById('now-forecast'), fcStrip = document.getElementById('now-forecast-strip');
      if (fcSec && fcStrip) {
        const fc = j.forecast_7d;
        const okFc = fc && fc.ok && fc.days && fc.days.length;
        const fcChanged = fcSec.hidden !== !okFc;
        fcSec.hidden = !okFc;
        if (fcChanged && dayChart.chart && !(dayChart.chart.isDisposed && dayChart.chart.isDisposed())) {
          requestAnimationFrame(() => { try { dayChart.chart.resize(); } catch (e) {} });
        }
        if (okFc) {
          const totParts = [];
          if (fin(fc.total_heat_h)) totParts.push(num(fc.total_heat_h, 0) + '\u00A0h heating');
          if (fin(fc.total_cost)) totParts.push('~$' + num(fc.total_cost, 2) + ' est.');
          text('now-forecast-tot', totParts.join(' · '));
          fcStrip.replaceChildren(...fc.days.map(d => {
            const cls = 'fc-day' + (d.risk === 'problem' ? ' fc-problem' : d.risk === 'caution' ? ' fc-caution' : '');
            const riskBadge = d.risk === 'problem'
              ? h('span', { class: 'fc-risk fc-risk-problem' }, d.risk_label || 'Below limit')
              : d.risk === 'caution'
                ? h('span', { class: 'fc-risk fc-risk-caution' }, d.risk_label || 'Near limit')
                : null;
            return h('div', { class: cls },
              h('span', { class: 'fc-label' }, d.label),
              h('span', { class: 'fc-temps' }, num(d.high_f, 0) + '° / ' + num(d.low_f, 0) + '°'),
              riskBadge,
              h('span', { class: 'fc-run' }, fin(d.heat_h) ? num(d.heat_h, 1) + '\u00A0h' : '—'),
              h('span', { class: 'fc-cost' }, fin(d.est_cost) ? '$' + num(d.est_cost, 2) : ''));
          }));
        }
        const advEl = document.getElementById('now-advisor');
        if (advEl) {
          const adv = j.advisor;
          advEl.hidden = !adv;
          if (adv) {
            advEl.className = 'advisor advisor-' + (adv.status || 'ok');
            advEl.replaceChildren(
              h('p', { class: 'advisor-head' }, adv.headline),
              h('p', { class: 'explain-plain' }, adv.plain),
              h('p', { class: 'explain-tech' }, adv.tech));
          }
        }
      }

      const unlock = j.unlocking || [];
      const unlockSec = document.getElementById('now-unlocking');
      if (unlockSec) {
        unlockSec.hidden = !unlock.length;
        if (unlock.length) {
          put('now-unlock-list', ...unlock.map(u => h('div', { class: 'unlock-row' },
            h('div', { class: 'unlock-top' },
              h('span', { class: 'unlock-title' }, u.title),
              h('span', { class: 'unlock-count' }, u.have + ' / ' + u.need + ' ' + u.unit)),
            h('div', { class: 'unlock-bar', role: 'progressbar', 'aria-label': u.title, 'aria-valuemin': 0, 'aria-valuemax': u.need, 'aria-valuenow': u.have },
              h('i', { style: 'width:' + Math.min(100, u.pct) + '%' })))));
        }
      }
      const p = j.power;   // present only with a power monitor
      document.getElementById('now-power').hidden = !p;
      if (p) {
        if (p.today_kwh == null) put('now-power-today', h('span', { class: 'waiting' }, 'No power readings today.'));
        else put('now-power-today', ...N(p.today_kwh, 1, 'kWh'), p.today_cost == null ? '' : ', about $' + num(p.today_cost, 2), ' so far (' + p.label.toLowerCase() + ').');
        text('now-power-sub', p.watts != null ? 'Drawing ' + num(p.watts, 0) + '\u00A0W now.' : p.last_reading ? 'Last power reading ' + stamp(p.last_reading) + '.' : '');
      }
      const cooling = !!s && s.mode_name === 'cool';
      const effect = cooling ? j.sun.sun_added_min : j.sun.sun_saved_min;
      document.getElementById('now-sun-card').hidden = effect == null;   // kWh/m² alone tells nobody anything
      text('now-sun-ask', cooling ? 'How much did the sun cost today?' : 'How much did the sun help today?');
      text('now-sun', j.sun.sun_kwh == null ? 'No sun figure yet today.' : 'Sun so far today: ' + num(j.sun.sun_kwh, 2) + '\u00A0kWh/m².');
      text('now-sun-sub', effect == null ? '' : (cooling ? 'It added about ' + num(effect, 0) + '\u00A0min of cooling' : 'It saved about ' + num(effect, 0) + '\u00A0min of heating') + ' (same-day effect only).');
      const gain = j.heat_gain;
      const showCooling = !!(gain && (gain.ok || (j.cooling_weather && (!j.cool_progress || j.cool_progress.have > 0))));
      document.getElementById('now-cooling').hidden = !showCooling;
      if (showCooling) {
        dayMeter('cool-meter', 'now-heatgain', 'cooling days', j.cool_progress);
        hvacResult(document.getElementById('now-heatgain'), gain, { keys: ['heat_gain_index'], before: 'About ', unit: 'min', after: ' of cooling for each °F-day.', digits: 1, early: true });
        const year = j.normal_year && j.normal_year.ok ? j.normal_year.values.cooling_hours : null;
        text('now-coolyear', year == null ? '' : 'About ' + num(year, 0) + '\u00A0h of cooling in a typical weather year.');
      }

      hvacResult(document.getElementById('now-heatloss'), j.heat_loss, { keys: ['heat_loss_index'], before: 'About ', unit: 'min', after: ' of heating for each °F-day.', digits: 1, early: true });
      hvacResult(document.getElementById('now-normalyear'), j.normal_year, { keys: ['heating_hours'], before: 'About ', unit: 'h', after: ' of heating in a typical weather year.', digits: 0 });
      if (j.normal_year && j.normal_year.ok && !fin(j.normal_year.values.heating_hours))
        document.getElementById('now-normalyear').replaceChildren(h('p', { class: 'waiting' }, 'No heating figure. ' + sentence(j.normal_year.heating_note || 'none is available yet')));
      heatProgress(j.heat_progress);
      document.getElementById('now-year').hidden = !!j.heat_progress;

      const cd = j.cold, ct = cd && cd.tonight, lim = cd && cd.limit;
      const cold = document.getElementById('now-cold');
      text('now-cold-ask', j.hot ? 'Will ' + j.hot.day.day + ' be a problem?' : 'Will tonight be a problem?');
      const coldPlain = document.getElementById('now-cold-plain');
      if (coldPlain) {
        coldPlain.replaceChildren(
          j.hot
            ? 'Shows the hottest temperature your heat pump handles comfortably before running nonstop. Details on the '
            : 'Shows the coldest temperature your heat pump handles comfortably before running nonstop. Details on the ',
          h('a', { href: '/cold' }, 'Hot and cold weather'), ' page.',
        );
      }
      const coldTech = document.getElementById('now-cold-tech');
      if (coldTech) {
        if (j.hot) {
          coldTech.replaceChildren(
            'For variable-speed cooling, 100% duty indicates ',
            h('em', {}, 'continuous running'),
            ' on sunny, humid afternoons rather than immediate shortfall. The hot limit combines the 90th-percentile daytime duty regression and the 2R2C thermal-model afternoon limit. ',
            h('a', { href: '/cold' }, 'Cold/hot limit details'), '.',
          );
        } else {
          coldTech.replaceChildren(
            'For variable-speed inverter heat pumps, 100% duty indicates ',
            h('em', {}, 'continuous running'),
            ' rather than capacity exhaustion. When enough unrecovered hours exist, a logistic fit P(run ≥ 0.98 & T',
            h('sub', {}, 'in'), ' ≤ T', h('sub', {}, 'sp'), ' − 2\u00A0°F | T', h('sub', {}, 'out'),
            ') = 0.5 estimates the true cannot-hold limit. ',
            h('a', { href: '/cold' }, 'Cold/hot limit details'), '.',
          );
        }
      }
      if (j.hot) nowHot(j.hot, cold);
      else if (ct && ct.ok) {
        const verdict = !lim ? null : ct.low_f <= lim.limit_f ? ['status-problem', 'Yes, it may be.'] : ct.low_f <= lim.limit_f + 5 ? ['status-caution', 'Possibly.'] : ['status-ok', 'No.'];
        fill(cold, verdict ? h('span', { class: verdict[0] }, verdict[1]) : null, verdict ? ' ' : null, 'Tonight\'s low is ', ...N(ct.low_f, 0, '°F'),
          ct.hold_h != null ? '; with the heat off the house would take ' + num(ct.hold_h, 1) + '\u00A0h to fall 10\u00A0°F.' : '.');
      } else cold.replaceChildren(h('span', { class: 'waiting' }, sentence(ct ? ct.message : 'no forecast yet')));
      if (!j.hot) text('now-cold-sub', lim ? (lim.limit_kind === 'continuous_run' ? 'Runs continuously below about ' : 'The heat pump keeps up down to about ') + num(lim.limit_f, 0) + '\u00A0°F' + (lim.interval ? ' (' + range(lim.interval, 0) + ')' : '') + ', from the ' + (lim.kind === 'cold_limit_phys' ? 'thermal model' : 'measured hours') + '.' : 'The cold limit is not known yet: it needs cold heating hours.');

      const c = j.collector;
      const link = document.getElementById('now-link');
      if (c.live === false) { link.className = ''; link.textContent = 'No live connection: the readings come from imported files.'; }
      else if (c.silent_s == null) { link.className = 'waiting'; link.textContent = 'Nothing has been heard from the thermostat yet.'; }
      else {
        link.className = '';
        link.replaceChildren(c.ongoing_outage ? h('span', { class: 'status-problem' }, 'No, the connection is down.')
          : c.connected === false ? h('span', { class: 'status-caution' }, 'Partly: readings are polled while the live connection retries.')
          : h('span', { class: 'status-ok' }, 'Yes, live.'));
      }
      text('now-link-sub', c.silent_s == null ? '' : 'Last update ' + ago(c.silent_s) + ' ago.');
      text('now-updated', 'Updated ' + clock(j.now) + '.');
    }

    // ---- Thermostat Manual Control & Thermal Autopilot --------------------------------------
    let ctrlState = null;
    let pendingNudgeTimer = null, pendingHeat = null, pendingCool = null, pendingMode = null, inFlightCtrl = 0;
    let ctrlLoadSeq = 0, ctrlLoadInFlight = false;

    function setManualControlsDisabled(disabled) {
      const sec = document.getElementById('now-control');
      if (sec) sec.classList.toggle('is-disabled', disabled);
      const targets = [
        ...document.querySelectorAll('#ctrl-modes button'),
        ...document.querySelectorAll('#ctrl-presets button'),
        document.getElementById('ctrl-heat-dn'),
        document.getElementById('ctrl-heat-up'),
        document.getElementById('ctrl-cool-dn'),
        document.getElementById('ctrl-cool-up'),
        document.getElementById('ctrl-ap-apply'),
      ];
      for (const el of targets) {
        if (el) el.disabled = !!disabled;
      }
    }

    function clearPendingNudge() {
      clearTimeout(pendingNudgeTimer);
      pendingNudgeTimer = null;
      pendingHeat = null;
      pendingCool = null;
      pendingMode = null;
    }

    async function renderControl(st) {
      ctrlState = st;
      const sec = document.getElementById('now-control');
      if (!sec || !st || !st.device_ready) return;
      const wasHidden = sec.hidden;
      sec.hidden = false;
      if (wasHidden && dayChart.chart && !(dayChart.chart.isDisposed && dayChart.chart.isDisposed())) {
        requestAnimationFrame(() => { try { dayChart.chart.resize(); } catch (e) {} });
      }
      const disabled = st.enabled === false;
      const d = st.decision || {};
      const apMode = (st.autopilot && st.autopilot.mode) || 'dry_run';
      document.querySelectorAll('#ctrl-ap-seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.ap === apMode)));
      const badge = document.getElementById('ctrl-ap-badge');
      if (badge) {
        badge.textContent = apMode === 'live' ? 'Live' : apMode === 'dry_run' ? 'Dry-Run (Shadow)' : 'Off';
        badge.className = 'grade ' + (apMode === 'live' ? 'grade-A' : apMode === 'dry_run' ? 'grade-C' : '');
      }
      const curMode = d.current_mode || 'heat';
      document.querySelectorAll('#ctrl-modes button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === curMode)));
      const hVal = document.getElementById('ctrl-heat-val');
      const cVal = document.getElementById('ctrl-cool-val');
      if (!pendingNudgeTimer && inFlightCtrl === 0) {
        pendingHeat = null;
        pendingCool = null;
        pendingMode = null;
        if (hVal) hVal.textContent = Math.round(d.current_heat_sp != null ? d.current_heat_sp : 68) + '°';
        if (cVal) cVal.textContent = Math.round(d.current_cool_sp != null ? d.current_cool_sp : 73) + '°';
      }
      const hw = document.getElementById('ctrl-heat-wrap');
      const cw = document.getElementById('ctrl-cool-wrap');
      if (hw) hw.hidden = curMode === 'cool' || curMode === 'off';
      if (cw) cw.hidden = curMode === 'heat' || curMode === 'off';
      const pbox = document.getElementById('ctrl-presets');
      if (pbox) {
        pbox.replaceChildren(...(st.presets || []).map(p => h('button', {
          type: 'button',
          class: 'btn small',
          disabled,
          onclick: () => {
            clearPendingNudge();
            sendCtrl({ preset_id: p.id, reason: 'Preset: ' + p.title });
          },
        }, p.title + ' (' + Math.round(p.heat_sp) + '°/' + Math.round(p.cool_sp) + '°)')));
      }
      setManualControlsDisabled(disabled);
      if (disabled && inFlightCtrl === 0 && !pendingNudgeTimer) {
        text('ctrl-msg', 'Manual thermostat control is disabled in settings.');
      }
      text('ctrl-ap-headline', d.headline || '');
      text('ctrl-ap-plain', d.plain || '');
      text('ctrl-ap-tech', d.tech || '');
      const apForm = document.getElementById('ctrl-ap-form');
      if (apForm && st.autopilot && !apForm.contains(document.activeElement)) {
        for (const k of ['home_heat', 'sleep_heat', 'home_cool', 'sleep_cool', 'sleep_start', 'sleep_end', 'override_hours', 'max_boost_f']) {
          if (apForm.elements[k] && st.autopilot[k] != null) apForm.elements[k].value = String(st.autopilot[k]);
        }
        renderSchedBar(apForm);
      }
      const applyBtn = document.getElementById('ctrl-ap-apply');
      if (applyBtn) applyBtn.hidden = !(d.action === 'adjust' && apMode !== 'live');
      const resumeBtn = document.getElementById('ctrl-ap-resume');
      if (resumeBtn) resumeBtn.hidden = !d.override_until;
      const ul = document.getElementById('ctrl-log');
      if (ul) {
        const rows = st.log || [];
        ul.replaceChildren(...(rows.length
          ? rows.map(r => h('li', {}, stamp(r.ts) + ' · [' + r.source + (r.dry_run ? ' dry-run' : '') + '] ' + (r.mode || '') + ' ' + Math.round(r.heat_sp) + '°/' + Math.round(r.cool_sp) + '° — ' + (r.reason || r.status) + (r.error ? ' (' + r.error + ')' : '')))
          : [h('li', {}, 'No control actions logged yet.')]));
      }
    }

    async function loadControl() {
      if (ctrlLoadInFlight) return;
      ctrlLoadInFlight = true;
      const seq = ++ctrlLoadSeq;
      try {
        const st = await api('/api/control');
        if (seq === ctrlLoadSeq) await renderControl(st);
      } catch (_) { /* control unavailable */ }
      finally { ctrlLoadInFlight = false; }
    }

    async function sendCtrl(payload) {
      if (ctrlState && ctrlState.enabled === false) {
        toast('Thermostat control is disabled.', 'caution');
        return;
      }
      inFlightCtrl += 1;
      text('ctrl-msg', 'Sending command…');
      let rollbackNeeded = false;
      let resendForceOff = false;
      let errMsg = '';
      try {
        const r = await sendJson('POST', '/api/control/set', payload);
        if (!r.ok && !payload.force_off && /freeze.?guard/i.test(r.message || '')) {
          inFlightCtrl = Math.max(0, inFlightCtrl - 1);
          const ok = await confirmDialog(
            'Freeze guard active',
            (r.message || 'It is below 40\u00A0°F outside.') + ' Turn thermostat OFF anyway?',
            'Turn Off anyway',
          );
          if (ok) {
            resendForceOff = true;
            await sendCtrl(Object.assign({}, payload, { force_off: true }));
            return;
          }
          text('ctrl-msg', 'Cancelled — freeze guard kept heating on.');
          if (r.state) await renderControl(r.state);
          else if (ctrlState) await renderControl(ctrlState);
          return;
        }
        text('ctrl-msg', r.message || (r.ok ? 'Done.' : 'Failed.'));
        if (r.ok) {
          toast(r.message || 'Thermostat updated.', 'ok');
        } else {
          rollbackNeeded = true;
          errMsg = r.message || 'Thermostat command was rejected.';
        }
        if (r.state) ctrlState = r.state;
      } catch (err) {
        rollbackNeeded = true;
        errMsg = 'Could not send: ' + err.message;
        text('ctrl-msg', errMsg);
      } finally {
        if (!resendForceOff) {
          inFlightCtrl = Math.max(0, inFlightCtrl - 1);
          if (rollbackNeeded) {
            if (!pendingNudgeTimer) clearPendingNudge();
            if (ctrlState) await renderControl(ctrlState);
            if (errMsg) toast(errMsg, 'error');
          } else if (ctrlState && inFlightCtrl === 0 && !pendingNudgeTimer) {
            await renderControl(ctrlState);
            setTimeout(() => { load(); loadControl(); }, 1500);
          }
        }
      }
    }

    document.querySelectorAll('#ctrl-modes button').forEach(b => {
      b.addEventListener('click', async () => {
        if (ctrlState && ctrlState.enabled === false) return;
        const targetMode = b.dataset.mode;
        clearPendingNudge();
        if (targetMode === 'off' && fin(latestOutdoorF) && latestOutdoorF < 40) {
          const ok = await confirmDialog(
            'Freeze guard active',
            'It is below 40\u00A0°F outside (' + num(latestOutdoorF, 1) + '\u00A0°F). Turn thermostat OFF anyway?',
            'Turn Off anyway',
          );
          if (!ok) return;
          sendCtrl({ mode: 'off', force_off: true, reason: 'Manual mode: off (freeze guard override)' });
          return;
        }
        sendCtrl({ mode: targetMode, reason: 'Manual mode: ' + targetMode });
      });
    });

    const nudge = (which, delta) => {
      if (!ctrlState || !ctrlState.decision || ctrlState.enabled === false) return;
      const d = ctrlState.decision;
      const lim = ctrlState.limits || { heat_min: 55, heat_max: 80, cool_min: 62, cool_max: 88, min_auto_delta: 2 };
      if (pendingHeat == null || pendingCool == null) {
        pendingMode = d.current_mode || 'heat';
        pendingHeat = Math.round(d.current_heat_sp != null ? d.current_heat_sp : 68);
        pendingCool = Math.round(d.current_cool_sp != null ? d.current_cool_sp : 73);
      }
      if (which === 'heat') pendingHeat = Math.max(lim.heat_min, Math.min(lim.heat_max, pendingHeat + delta));
      if (which === 'cool') pendingCool = Math.max(lim.cool_min, Math.min(lim.cool_max, pendingCool + delta));
      if (pendingMode === 'auto' && pendingCool < pendingHeat + (lim.min_auto_delta || 2)) {
        if (which === 'heat') pendingCool = Math.min(lim.cool_max, pendingHeat + (lim.min_auto_delta || 2));
        else pendingHeat = Math.max(lim.heat_min, pendingCool - (lim.min_auto_delta || 2));
      }
      const hVal = document.getElementById('ctrl-heat-val');
      const cVal = document.getElementById('ctrl-cool-val');
      if (hVal) hVal.textContent = pendingHeat + '°';
      if (cVal) cVal.textContent = pendingCool + '°';
      text('ctrl-msg', 'Pending ' + pendingHeat + '° / ' + pendingCool + '°…');
      clearTimeout(pendingNudgeTimer);
      pendingNudgeTimer = setTimeout(() => {
        const payload = { mode: pendingMode, heat_sp: pendingHeat, cool_sp: pendingCool, reason: 'Manual ' + which + ' adjust' };
        pendingNudgeTimer = null;
        sendCtrl(payload);
      }, 700);
    };
    const bindClick = (id, fn) => { const el = document.getElementById(id); if (el) el.addEventListener('click', fn); };
    bindClick('ctrl-heat-dn', () => nudge('heat', -1));
    bindClick('ctrl-heat-up', () => nudge('heat', 1));
    bindClick('ctrl-cool-dn', () => nudge('cool', -1));
    bindClick('ctrl-cool-up', () => nudge('cool', 1));

    document.querySelectorAll('#ctrl-ap-seg button').forEach(b => {
      b.addEventListener('click', async () => {
        const nextMode = b.dataset.ap;
        const curAp = (ctrlState && ctrlState.autopilot && ctrlState.autopilot.mode) || 'dry_run';
        if (nextMode === 'live' && curAp !== 'live') {
          const ap = (ctrlState && ctrlState.autopilot) || {};
          const ok = await confirmDialog(
            'Enable LIVE Thermal Autopilot?',
            'Autopilot evaluates every minute and adjusts your thermostat (max ±1\u00A0°F per step, at least 45\u00A0min apart) using targets: '
            + 'Home ' + Math.round(ap.home_heat || 68) + '°/' + Math.round(ap.home_cool || 73) + '° · '
            + 'Sleep ' + Math.round(ap.sleep_heat || 66) + '°/' + Math.round(ap.sleep_cool || 72) + '°.\n\n'
            + 'Any change made on the wall or phone app automatically pauses Autopilot for ' + (ap.override_hours || 3) + ' hours.',
            'Enable Live Autopilot',
          );
          if (!ok) return;
        }
        try {
          const r = await sendJson('POST', '/api/control/autopilot', { mode: nextMode });
          if (r.state) await renderControl(r.state);
          const msg = 'Autopilot set to ' + nextMode.replace('_', '-') + '.';
          text('ctrl-msg', msg);
          toast(msg, 'ok');
        } catch (err) {
          text('ctrl-msg', 'Could not update autopilot: ' + err.message);
          toast('Could not update autopilot: ' + err.message, 'error');
        }
      });
    });

    const apFormEl = document.getElementById('ctrl-ap-form');
    if (apFormEl) {
      apFormEl.addEventListener('input', () => renderSchedBar(apFormEl));
      apFormEl.addEventListener('change', () => renderSchedBar(apFormEl));
      apFormEl.addEventListener('submit', async ev => {
        ev.preventDefault();
        const f = apFormEl.elements;
        const minDelta = (ctrlState && ctrlState.limits && ctrlState.limits.min_auto_delta) || 2;
        const homeHeat = Number(f.home_heat.value);
        const sleepHeat = Number(f.sleep_heat.value);
        const homeCool = Number(f.home_cool.value);
        const sleepCool = Number(f.sleep_cool.value);
        if (homeCool < homeHeat + minDelta) {
          const msg = 'Home cool must be at least ' + minDelta + '\u00A0°F above Home heat.';
          text('ctrl-ap-save-msg', msg);
          toast(msg, 'caution');
          return;
        }
        if (sleepCool < sleepHeat + minDelta) {
          const msg = 'Sleep cool must be at least ' + minDelta + '\u00A0°F above Sleep heat.';
          text('ctrl-ap-save-msg', msg);
          toast(msg, 'caution');
          return;
        }
        text('ctrl-ap-save-msg', 'Saving…');
        try {
          const r = await sendJson('POST', '/api/control/autopilot', {
            home_heat: homeHeat,
            sleep_heat: sleepHeat,
            home_cool: homeCool,
            sleep_cool: sleepCool,
            sleep_start: Number(f.sleep_start.value),
            sleep_end: Number(f.sleep_end.value),
            override_hours: Number(f.override_hours.value),
            max_boost_f: Number(f.max_boost_f.value),
          });
          if (r.state) await renderControl(r.state);
          text('ctrl-ap-save-msg', 'Saved.');
          toast('Autopilot targets saved.', 'ok');
        } catch (err) {
          text('ctrl-ap-save-msg', 'Error: ' + err.message);
          toast('Could not save targets: ' + err.message, 'error');
        }
      });
    }

    bindClick('ctrl-ap-apply', async () => {
      if (ctrlState && ctrlState.enabled === false) return;
      text('ctrl-msg', 'Applying autopilot recommendation…');
      try {
        const r = await sendJson('POST', '/api/control/apply', {});
        text('ctrl-msg', r.message || 'Done.');
        toast(r.message || 'Recommendation applied.', r.ok ? 'ok' : 'caution');
        if (r.state) await renderControl(r.state);
      } catch (err) {
        text('ctrl-msg', 'Could not apply: ' + err.message);
        toast('Could not apply: ' + err.message, 'error');
      }
    });
    bindClick('ctrl-ap-resume', async () => {
      try {
        const r = await sendJson('POST', '/api/control/autopilot', { clear_override: true });
        if (r.state) await renderControl(r.state);
        text('ctrl-msg', 'Manual override cleared — autopilot resumed.');
        toast('Autopilot resumed.', 'ok');
      } catch (err) {
        text('ctrl-msg', 'Could not resume: ' + err.message);
        toast('Could not resume autopilot: ' + err.message, 'error');
      }
    });

    // ---- SSE /api/events real-time stream with seamless 15s poll fallback -------------------
    let sse = null;
    let sseConnected = false;
    let sseFirstMsg = true;
    let lastSseCtrlLogId = null;
    let sseRetryTimer = null;
    const isDemoPage = !!document.querySelector('.demo-banner');

    function setLiveModeText(msg) {
      text('now-live-mode', msg);
    }

    function closeSse() {
      clearTimeout(sseRetryTimer);
      sseRetryTimer = null;
      sseConnected = false;
      if (sse) {
        try { sse.close(); } catch (e) { /* ignore */ }
        sse = null;
      }
      if (!isDemoPage) setLiveModeText('Refreshing every 15 seconds.');
    }

    function connectSse() {
      if (isDemoPage) { setLiveModeText('Example data.'); return; }
      if (document.hidden || typeof window.EventSource !== 'function' || sse) return;
      sseFirstMsg = true;
      try {
        const es = new EventSource('/api/events');
        sse = es;
        es.onopen = () => {
          sseConnected = true;
          setLiveModeText('Live updates active.');
          scheduleLoad();
        };
        es.onmessage = ev => {
          let data = null;
          try { data = JSON.parse(ev.data); } catch (e) { return; }
          if (!data) return;
          if (sseFirstMsg) {
            sseFirstMsg = false;
            lastSseCtrlLogId = data.control_log_id || null;
            return;
          }
          const newLogId = data.control_log_id || null;
          const ctrlConfirmed = !!(newLogId && lastSseCtrlLogId != null && newLogId !== lastSseCtrlLogId);
          lastSseCtrlLogId = newLogId;
          load();
          loadControl();
          if (ctrlConfirmed) toast('Thermostat change confirmed live.', 'ok');
        };
        es.onerror = () => {
          closeSse();
          scheduleLoad();
          if (!document.hidden) {
            sseRetryTimer = setTimeout(connectSse, 30000);
          }
        };
      } catch (e) {
        sseConnected = false;
      }
    }

    const scheduleLoad = () => {
      clearTimeout(loadTimer);
      if (document.hidden) return;
      const intervalMs = sseConnected ? 60000 : 15000;
      loadTimer = setTimeout(async () => { await load(); await loadControl(); scheduleLoad(); }, intervalMs);
    };
    const scheduleChart = () => {
      clearTimeout(chartTimer);
      if (document.hidden) return;
      chartTimer = setTimeout(async () => { await dayChart(currentNow(), chartHours); scheduleChart(); }, 60000);
    };
    const wake = () => {
      if (document.hidden) {
        clearTimeout(loadTimer);
        clearTimeout(chartTimer);
        closeSse();
        return;
      }
      connectSse();
      Promise.all([load(), loadControl()]).then(scheduleLoad);
      dayChart(currentNow(), chartHours).then(scheduleChart);
    };
    document.addEventListener('visibilitychange', wake);   // phone picked up again
    window.addEventListener('pageshow', ev => { if (ev.persisted) wake(); });
    window.addEventListener('pagehide', () => { clearTimeout(loadTimer); clearTimeout(chartTimer); closeSse(); });
    window.addEventListener('beforeunload', closeSse);

    document.querySelectorAll('.day-range').forEach(btn => {
      btn.addEventListener('click', () => {
        const hrs = Number(btn.dataset.hours) || 24;
        if (hrs === chartHours) return;
        chartHours = hrs;
        document.querySelectorAll('.day-range').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
        dayChart(currentNow(), chartHours);
      });
    });

    // Parallel initial load on Now
    await Promise.all([load(), loadControl(), dayChart(currentNow(), chartHours)]);
    connectSse();
    scheduleLoad();
    scheduleChart();
  }

  // ---- Timeline (2-panel synchronized grid + optional #tl-layers pills) -----------------------
  function timelineOption(d, layers) {
    const W = wall;
    const s = d.series;
    const showRuntime = layers.runtime;
    const showHumidity = layers.humidity;
    const showSun = layers.sun;
    const showModel = layers.model && !!s.model;
    const hasBottom = showRuntime || showHumidity || showSun;

    const line = (name, ts, vals, extra) => Object.assign({
      name, type: 'line', showSymbol: false, connectNulls: false, sampling: 'lttb',
      data: ts.map((t, i) => [W(t), vals[i]]),
    }, extra);
    const band = (b, color, label) => [{ xAxis: W(b.start), itemStyle: { color }, name: label }, { xAxis: W(b.end) }];

    const topAreas = [];
    for (const b of d.bands.night) topAreas.push(band(b, rgba(C.ink, 0.055)));
    for (const b of d.bands.gaps) topAreas.push(band(b, rgba(C.ink2, 0.28), 'no data: ' + b.cause));
    for (const t of d.tags) topAreas.push(band(t, t.state === 'suggested' ? rgba(C.ok, 0.07) : rgba(C.ok, 0.16), t.tag));

    const runAreas = [];
    if (showRuntime) {
      for (const b of d.bands.running) {
        runAreas.push(band(b, b.mode === 'cool' ? rgba(C.action, 0.28) : rgba(C.sun, 0.34), b.mode + (b.aux ? ' + backup heat' : '') + (b.complete ? '' : ' (incomplete)')));
      }
    }
    const marks = d.log.map(m => ({ xAxis: W(m.ts), name: m.title, label: { formatter: () => m.title, rotate: 90, position: 'insideEndTop', color: C.ink2 } }));
    const coarse = isCoarse();
    const topPad = gridTop(64, 86);
    const zoomSpace = coarse ? 66 : 58;

    const grids = hasBottom
      ? [
        { left: 50, right: 54, top: topPad, height: '54%' },
        { left: 50, right: 54, top: '72%', bottom: zoomSpace },
      ]
      : [{ left: 50, right: 24, top: topPad, bottom: zoomSpace }];

    const xAxes = hasBottom
      ? [
        { type: 'time', gridIndex: 0, axisLabel: { show: false }, axisTick: { show: false } },
        { type: 'time', gridIndex: 1 },
      ]
      : [{ type: 'time', gridIndex: 0 }];

    const yAxes = [
      { type: 'value', gridIndex: 0, name: '°F', scale: true },
    ];
    if (hasBottom) {
      yAxes.push({
        type: 'value', gridIndex: 1,
        name: showHumidity ? '% RH' : (showRuntime ? 'Run' : ''),
        min: 0, max: 100,
        axisLabel: { show: showHumidity },
        splitLine: { show: showHumidity },
      });
      yAxes.push({
        type: 'value', gridIndex: 1,
        name: showSun ? 'W/m²' : '',
        show: showSun,
        min: 0, max: v => Math.max(1000, v.max),
        splitLine: { show: false },
      });
    }

    const series = [
      line('Indoor', s.ts, s.indoor, {
        xAxisIndex: 0, yAxisIndex: 0, color: C.ink, lineStyle: { width: 2.2, color: C.ink }, itemStyle: { color: C.ink },
        markArea: { silent: false, label: { show: false }, emphasis: { label: { show: true } }, data: topAreas },
      }),
      line('Setpoint', s.ts, s.setpoint, {
        xAxisIndex: 0, yAxisIndex: 0, color: C.ink2, step: 'end', lineStyle: { type: 'dashed', width: 1.5, color: C.ink2 }, itemStyle: { color: C.ink2 },
        markLine: { symbol: 'none', silent: true, lineStyle: { type: 'dashed', color: C.ink2 }, data: marks },
      }),
      line('Outside', d.weather.ts, d.weather.temp, {
        xAxisIndex: 0, yAxisIndex: 0, color: C.warm, lineStyle: { width: 2 },
      }),
    ];
    if (showModel) {
      series.push(line('Model prediction', s.ts, s.model, {
        xAxisIndex: 0, yAxisIndex: 0, color: C.action, lineStyle: { width: 1.6, type: 'dotted', color: C.action }, itemStyle: { color: C.action },
      }));
    }
    if (hasBottom) {
      if (showRuntime) {
        series.push({
          name: 'Runtime', type: 'line', xAxisIndex: 1, yAxisIndex: 1, data: [], silent: true, tooltip: { show: false },
          color: C.sun,
          markArea: { silent: false, label: { show: false }, emphasis: { label: { show: true } }, data: runAreas },
        });
      }
      if (showHumidity) {
        series.push(line('Humidity', s.ts, s.humidity, {
          xAxisIndex: 1, yAxisIndex: 1, color: C.action, lineStyle: { width: 1.4, opacity: 0.85, color: C.action }, itemStyle: { color: C.action },
        }));
      }
      if (showSun) {
        series.push(line('Sun (W/m²)', d.weather.ts, d.weather.ghi, {
          xAxisIndex: 1, yAxisIndex: 2, color: C.sun, lineStyle: { width: 0 }, areaStyle: { color: rgba(C.sun, 0.24) },
        }));
      }
    }

    const zoomAxes = hasBottom ? [0, 1] : [0];
    return {
      useUTC: true,
      animation: false,
      tooltip: { trigger: 'axis', confine: true },
      axisPointer: { link: [{ xAxisIndex: 'all' }] },
      legend: { type: 'plain', top: 0, left: 0, right: 0, itemGap: 10 },
      grid: grids,
      dataZoom: coarse
        ? [{ type: 'slider', xAxisIndex: zoomAxes, height: 28, bottom: 10 }]
        : [{ type: 'inside', xAxisIndex: zoomAxes }, { type: 'slider', xAxisIndex: zoomAxes, height: 22, bottom: 10 }],
      visualMap: [thermalMap(2, 1)],
      xAxis: xAxes,
      yAxis: yAxes,
      series,
    };
  }

  function pageTimeline() {
    const chart = chartIn('tl-chart');
    const ranges = [['1 day', 1], ['3 days', 3], ['7 days', 7], ['30 days', 30], ['60 days', 60], ['1 year', 365]];
    const holder = document.getElementById('tl-ranges');
    const back = days => 'start=' + encodeURIComponent(new Date(Date.now() - days * 86400000).toISOString());
    const modelCheckbox = document.getElementById('tl-model');
    const layers = { runtime: true, humidity: true, sun: true, model: !!(modelCheckbox && modelCheckbox.checked) };
    let shown = null, lastData = null, reqSeq = 0, reqAbort = null;

    function renderCurrent() {
      if (lastData && chart) chart.setOption(timelineOption(lastData, layers), true);
    }
    registerRedraw(renderCurrent);

    // Optional #tl-layers toggle pills (guarded so timeline works with or without #tl-layers)
    const layersEl = document.getElementById('tl-layers');
    const layerBtns = {};
    if (layersEl) {
      const defs = [['runtime', 'Runtime'], ['humidity', 'Humidity'], ['sun', 'Sun'], ['model', 'Model']];
      layersEl.replaceChildren(...defs.map(([key, lbl]) => {
        const b = h('button', {
          type: 'button',
          class: 'btn small',
          'data-layer': key,
          'aria-pressed': String(!!layers[key]),
          onclick: () => {
            layers[key] = !layers[key];
            b.setAttribute('aria-pressed', String(layers[key]));
            if (key === 'model') {
              if (modelCheckbox) modelCheckbox.checked = layers.model;
              if (layers.model && (!lastData || !lastData.series || !lastData.series.model)) {
                if (shown) show(shown[0], shown[1], shown[2]);
                return;
              }
            }
            renderCurrent();
          },
        }, lbl);
        layerBtns[key] = b;
        return b;
      }));
    }

    async function show(query, which, label) {
      shown = [query, which, label];
      const seq = ++reqSeq;
      if (reqAbort) {
        try { reqAbort.abort(); } catch (e) { /* ignore */ }
      }
      const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
      reqAbort = ctrl;
      holder.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.days === which)));
      text('tl-note', 'Loading…');
      let d;
      try {
        d = await api('/api/timeline?' + query + (layers.model ? '&model=1' : ''), ctrl ? { signal: ctrl.signal } : undefined);
      } catch (e) {
        if (e && e.name === 'AbortError') return;
        if (seq === reqSeq) text('tl-note', 'Could not load the readings: ' + e.message + '.');
        return;
      }
      if (seq !== reqSeq) return;
      lastData = d;
      const ins = d.series.indoor.filter(fin), outs = d.weather.temp.filter(fin);
      const answer = document.getElementById('tl-answer');
      if (!ins.length) {
        answer.replaceChildren(waiting('No thermostat readings in this period yet. Readings appear here as soon as the collector records them; try a longer period.'));
        rail([]);
      } else {
        let heatMin = 0, coolMin = 0;
        for (const b of d.bands.running) if (b.mode !== 'cool') heatMin += (b.end - b.start) / 60000; else coolMin += (b.end - b.start) / 60000;
        const ran = !coolMin ? ['the heat ran ', ...D(heatMin)] : !heatMin ? ['cooling ran ', ...D(coolMin)] : ['the heat ran ', ...D(heatMin), ' and cooling ', ...D(coolMin)];
        // name the period from the readings themselves, so the sentence stays true whatever the server returned
        const ts = d.series.ts, t0 = ts[0], t1 = ts[ts.length - 1], days = Number(which);
        const localDay = new Intl.DateTimeFormat('en-US', { timeZone: TZ, month: 'short', day: 'numeric' });
        const period = label && fin(days) && t1 - t0 <= (days + 1) * 86400000 ? label
          : fin(t0) && fin(t1) ? 'the readings from ' + localDay.format(t0) + ' to ' + localDay.format(t1) : (label || 'this period');
        answer.replaceChildren(h('p', {}, 'Over ' + period + ' ', ...ran, '. ',
          'Indoors stayed between ' + num(Math.min(...ins), 1) + ' and ' + num(Math.max(...ins), 1) + '\u00A0°F'
          + (outs.length ? ' while outside went from ' + num(Math.min(...outs), 0) + ' to ' + num(Math.max(...outs), 0) + '\u00A0°F.' : '.')));
        rail(outs.length ? [{ temp: Math.min(...outs), label: 'coldest shown', kind: 'custom' }] : []);
      }
      text('tl-note', (ins.length ? 'One point per ' + (d.step_s >= 120 ? Math.round(d.step_s / 60) + '\u00A0min' : 'minute') + '; times in ' + TZ + '.' : '')
        + (d.model && !d.model.ok ? ' Model prediction: ' + sentence(d.model.message) : ''));
      renderCurrent();
    }

    for (const [label, days] of ranges) {
      holder.append(h('button', { type: 'button', class: 'btn', 'data-days': String(days), 'aria-pressed': 'false', onclick: () => show(back(days), String(days), 'the last ' + label) }, label));
    }
    if (modelCheckbox) {
      modelCheckbox.addEventListener('change', () => {
        layers.model = modelCheckbox.checked;
        if (layerBtns.model) layerBtns.model.setAttribute('aria-pressed', String(layers.model));
        if (shown) show(shown[0], shown[1], shown[2]);
      });
    }
    $('#tl-apply').addEventListener('click', () => {
      const a = $('#tl-start').value, b = $('#tl-end').value;
      const q = [];
      if (a) q.push('start=' + encodeURIComponent(a));
      if (b) q.push('end=' + encodeURIComponent(b));
      show(q.join('&') || back(3), '', a || b ? 'these dates' : 'the last 3 days');
    });
    const params = new URLSearchParams(location.search);
    const pickDate = params.get('date');
    if (pickDate && /^\d{4}-\d{2}-\d{2}$/.test(pickDate)) {
      const a = pickDate + 'T00:00:00', b = pickDate + 'T23:59:59';
      if ($('#tl-start')) $('#tl-start').value = pickDate;
      if ($('#tl-end')) $('#tl-end').value = pickDate;
      return show('start=' + encodeURIComponent(a) + '&end=' + encodeURIComponent(b), '', pickDate);
    }
    return show(back(3), '3', 'the last 3 days');
  }

  // ---- Days -----------------------------------------------------------------------------------
  const TAGS = ['guests', 'away', 'windows_open', 'fireplace_or_heater', 'power_outage', 'cooking', 'illness', 'other'];
  const tagLabel = t => t.replace(/_/g, ' ');

  function tagChips(d, reload) {
    const cell = h('td', { class: 'l' });
    for (const t of d.tags) {
      if (t.state === 'dismissed') continue;
      const chip = h('span', { class: 'chip ' + t.state, title: t.note || '' }, tagLabel(t.tag) + (t.state === 'suggested' ? '?' : ''));
      const act = (label, symbol, method, suffix) => chip.append(' ', h('button', {
        class: 'small', type: 'button', title: label + ' "' + tagLabel(t.tag) + '"', 'aria-label': label + ' tag ' + tagLabel(t.tag) + ' on ' + d.date,
        onclick: async () => {
          try { await api('/api/tags/' + d.date + '/' + t.tag + suffix, { method }); reload(); }
          catch (e) { toast('Could not change the tag: ' + e.message, 'error'); }
        },
      }, symbol));
      if (t.state === 'suggested') { act('Accept', '✓', 'POST', '/accept'); act('Dismiss', '✗', 'POST', '/dismiss'); } else act('Remove', '×', 'DELETE', '');
      cell.append(chip);
    }
    const sel = h('select', { 'aria-label': 'Add a tag to ' + d.date }, h('option', { value: '' }, 'Add a tag'), TAGS.map(t => h('option', { value: t }, tagLabel(t))));
    sel.addEventListener('change', async () => {
      if (!sel.value) return;
      try { await sendJson('POST', '/api/tags', { date: d.date, tag: sel.value, note: '' }); reload(); }
      catch (e) { toast('Could not add the tag: ' + e.message, 'error'); sel.value = ''; }
    });
    cell.append(sel);
    return cell;
  }

  function pageDays() {
    const chart = chartIn('days-chart');
    const ranges = [['30 days', 30], ['90 days', 90], ['1 year', 365], ['All', 36500]];
    const holder = document.getElementById('days-ranges');
    let current = 90, reqSeq = 0, reqAbort = null, lastDaysData = null;

    function renderDaysChart(j) {
      if (!j || !chart) return;
      const days = j.days || [];
      const ex = j.expected || { ok: false };
      const coarseDays = isCoarse();
      const series = [
        {
          name: 'Heat runtime', type: 'bar', stack: 'run', color: C.warm,
          data: days.map(d => ({
            value: d.runtime_heat_min == null ? null : +(d.runtime_heat_min / 60).toFixed(2),
            itemStyle: { color: fin(d.out_mean) ? Thermal.color(d.out_mean) : C.ink2, opacity: d.excluded_reason ? 0.35 : 1 },
          })),
        },
        { name: 'Cool runtime', type: 'bar', stack: 'run', color: C.action, data: days.map(d => d.runtime_cool_min == null ? null : +(d.runtime_cool_min / 60).toFixed(2)) },
        { name: 'Outside mean', type: 'line', yAxisIndex: 1, showSymbol: false, color: C.ink2, lineStyle: { width: 1.2, color: C.ink2 }, itemStyle: { color: C.ink2 }, data: days.map(d => d.out_mean) },
      ];
      if (ex.ok) {
        for (const [name, key, style] of [
          ['Expected', 'expected', { color: C.ink, width: 1.6 }],
          ['Usual low', 'lo', { color: C.ink2, width: 1, type: 'dashed' }],
          ['Usual high', 'hi', { color: C.ink2, width: 1, type: 'dashed' }],
        ]) {
          series.push({ name, type: 'line', showSymbol: false, color: style.color, lineStyle: style, itemStyle: { color: style.color }, data: days.map(d => d.expected ? +(d.expected[key] / 60).toFixed(2) : null) });
        }
      }
      chart.setOption({
        animation: false,
        tooltip: {
          trigger: 'axis',
          confine: true,
          formatter: params => {
            if (!Array.isArray(params) || !params.length) return '';
            const lines = ['<strong>' + esc(params[0].axisValueLabel || params[0].name || '') + '</strong>'];
            for (const p of params) {
              const v = p.value;
              if (!fin(v)) continue;
              const isTemp = p.seriesName === 'Outside mean';
              const formatted = isTemp ? v.toFixed(1) + '\u00A0°F' : v.toFixed(2) + '\u00A0h';
              lines.push((p.marker || '') + esc(p.seriesName) + ': <strong>' + esc(formatted) + '</strong>');
            }
            return lines.join('<br>');
          },
        },
        legend: { type: 'plain', top: 0, left: 0, right: 0, itemGap: 10 },
        grid: { left: 48, right: 48, top: gridTop(68, 90), bottom: coarseDays ? 68 : 60 },
        dataZoom: coarseDays ? [{ type: 'slider', height: 28, bottom: 8 }] : [{ type: 'inside' }, { type: 'slider', height: 20, bottom: 8 }],
        xAxis: { type: 'category', data: days.map(d => d.date) },
        yAxis: [{ type: 'value', name: 'hours run' }, { type: 'value', name: '°F outside', scale: true, splitLine: { show: false } }],
        series,
      }, true);
    }

    registerRedraw(() => { if (lastDaysData) renderDaysChart(lastDaysData); });

    async function load() {
      const seq = ++reqSeq;
      if (reqAbort) {
        try { reqAbort.abort(); } catch (e) { /* ignore */ }
      }
      const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
      reqAbort = ctrl;
      holder.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.days === current)));
      let j;
      try {
        j = await api('/api/days?start=' + encodeURIComponent(new Date(Date.now() - current * 86400000).toISOString()), ctrl ? { signal: ctrl.signal } : undefined);
      } catch (e) {
        if (e && e.name === 'AbortError') return;
        if (seq === reqSeq) text('days-note', 'Could not load the days: ' + e.message + '.');
        return;
      }
      if (seq !== reqSeq) return;
      lastDaysData = j;
      const days = j.days;
      const used = days.filter(d => !d.excluded_reason && fin(d.runtime_heat_min));
      const answer = document.getElementById('days-answer');
      if (!days.length) {
        answer.replaceChildren(waiting('No daily summaries yet. They are built every night from the readings, so the first one appears the morning after the first full day of data (or run `python -m hvac analyze`).'));
      } else if (!used.length) {
        answer.replaceChildren(waiting(days.length + ' days recorded, but none is complete enough to count yet (each needs 95% of its readings and no tag).'));
      } else {
        const total = key => used.reduce((a, d) => a + (d[key] || 0), 0);
        const heated = total('runtime_heat_min') / used.length, cooled = total('runtime_cool_min') / used.length;
        const key = cooled > heated ? 'runtime_cool_min' : 'runtime_heat_min';   // the longest day of whichever ran more
        const top = used.reduce((a, d) => (d[key] || 0) > (a[key] || 0) ? d : a);
        const ran = !cooled ? ['the heat ran ', ...D(heated)] : !heated ? ['cooling ran ', ...D(cooled)] : ['the heat ran ', ...D(heated), ' and cooling ', ...D(cooled)];
        answer.replaceChildren(h('p', {}, 'On an average day ', ...ran, '.'),
          h('p', { class: 'more' }, 'The longest' + (cooled ? (key === 'runtime_cool_min' ? ' for cooling' : ' for heating') : '') + ' was ' + day(top.date) + ': ' + duration(top[key]) + (fin(top.out_mean) ? ' at ' + num(top.out_mean, 0) + '\u00A0°F outside' : '') + '. Counted over ' + used.length + ' complete days of ' + days.length + '.'));
        const outs = used.map(d => d.out_mean).filter(fin);
        rail(outs.length ? [{ temp: Math.min(...outs), label: 'coldest day', kind: 'custom' }] : []);
      }
      text('days-note', days.length ? 'Dates in ' + j.tz + '. Each bar is colored by that day\'s mean outdoor temperature, on the rail\'s scale.' : '');
      const ex = j.expected || { ok: false, message: 'not enough data yet: the expected-runtime model has not run yet' };
      const fits = Object.entries(ex.modes || {}).filter(([, m]) => m.ok);
      const both = fits.length > 1;   // each day is then judged by the model of the mode it ran in
      if (!ex.ok) {
        text('days-expected', sentence(ex.message));
      } else {
        const fitParts = both
          ? fits.flatMap(([k, m], idx) => [...(idx ? [' and '] : []), m.n + (k === 'cool' ? ' cooling' : ' heating') + ' days (', gradeOf(m), ')'])
          : [ex.n + ' days, ', gradeOf(ex)];
        put('days-expected', 'Solid line: the ' + (both ? 'heating or cooling' : ex.mode === 'cool' ? 'cooling' : 'heating') + ' runtime expected for the weather; dashed lines: its usual range (95%), fitted on ', ...fitParts, '. A day outside the range is flagged in the table.');
      }
      renderDaysChart(j);
      const cols = [
        ['Date', d => h('a', { href: '/timeline?date=' + encodeURIComponent(d.date) }, d.date + ' ' + new Date(d.date + 'T12:00:00Z').toLocaleDateString('en-US', { weekday: 'short', timeZone: 'UTC' }))],
        ['Heat run', d => duration(d.runtime_heat_min)], ['Cool run', d => duration(d.runtime_cool_min)],
        ['Est. cost', d => d.est_cost == null ? '–' : '$' + d.est_cost.toFixed(2)],
        ['vs Expected', d => {
          if (!d.expected || d.expected.expected == null) return '–';
          const act = d.expected.mode === 'cool' ? d.runtime_cool_min : d.runtime_heat_min;
          if (act == null) return '–';
          const diff = Math.round(act - d.expected.expected);
          return (diff >= 0 ? '+' : '') + diff + '\u00A0min';
        }],
        ['Duty', d => d.duty_heat == null ? '–' : num(d.duty_heat * 100, 0) + '%'],
        ['Cycles', d => d.cycles == null ? '–' : d.cycles], ['Indoor °F', d => num(d.indoor_mean)], ['Outside °F', d => num(d.out_mean)],
        ['ΔT °F', d => num(d.dT)], ['Sun kWh/m²', d => num(d.sun_kwh, 2)], ['Coverage', d => d.coverage_pct == null ? '–' : num(d.coverage_pct, 0) + '%'],
        ['Left out because', d => d.excluded_reason || ''],
      ];
      const table = document.getElementById('days-table');
      table.replaceChildren(h('thead', {}, h('tr', {}, cols.map((c, i) => h('th', { scope: 'col', class: i === cols.length - 1 ? 'l' : null }, c[0])), h('th', { scope: 'col', class: 'l' }, 'Tags'), h('th', { scope: 'col', class: 'l' }, 'Flags'))));
      const body = h('tbody');
      for (const d of days.slice().reverse()) {
        const tr = h('tr', { class: d.excluded_reason ? 'excluded' : '' }, cols.map((c, i) => h('td', { class: i === cols.length - 1 ? 'l' : '' }, c[1](d))));
        tr.append(tagChips(d, load), h('td', { class: 'l' }, (d.flags || []).flatMap(f => [h('span', { class: 'chip' }, f), ' '])));
        body.append(tr);
      }
      if (!days.length) body.append(h('tr', {}, h('td', { class: 'l', colspan: cols.length + 2 }, 'No days yet.')));
      table.append(body);
    }
    for (const [label, days] of ranges) holder.append(h('button', { type: 'button', class: 'btn', 'data-days': String(days), 'aria-pressed': 'false', onclick: () => { current = days; load(); } }, label));
    return load();
  }

  // ---- Log ------------------------------------------------------------------------------------------
  function bytes(n) { return n > 1048576 ? (n / 1048576).toFixed(1) + '\u00A0MB' : Math.max(1, Math.round(n / 1024)) + '\u00A0KB'; }
  const catLabel = c => c.replace(/_/g, ' ');

  async function pageLog() {
    const form = document.getElementById('log-form');
    const filter = document.getElementById('log-filter');
    let categories = [];
    form.elements.date.value = todayLocal();
    async function load() {
      const q = filter.value ? '?category=' + encodeURIComponent(filter.value) : '';
      const j = await api('/api/log' + q);
      if (!categories.length) {
        categories = j.categories;
        const fillSel = (sel, first) => { sel.replaceChildren(...(first ? [h('option', { value: '' }, first)] : []), ...categories.map(c => h('option', { value: c }, catLabel(c)))); };
        fillSel(form.elements.category);
        fillSel(filter, 'every kind of change');
      }
      const list = document.getElementById('log-list');
      list.replaceChildren();
      const answer = document.getElementById('log-answer');
      if (!j.entries.length) {
        answer.replaceChildren(waiting(filter.value ? 'Nothing of this kind is logged yet.' : 'Nothing is logged yet. Add insulation, air sealing, filter changes and other work below, so the analyses can compare before and after.'));
      } else {
        const latest = j.entries.reduce((a, e) => e.date > a.date ? e : a);
        answer.replaceChildren(h('p', {}, ...NT(String(j.entries.length)), j.entries.length === 1 ? ' entry' : ' entries', filter.value ? ' of this kind' : '', '. The latest is "' + latest.title + '", on ' + day(latest.date) + ' ' + latest.date.slice(0, 4) + '.'));
      }
      for (const e of j.entries) list.append(entryCard(e));
    }
    function entryCard(e) {
      const files = h('div', { class: 'files' });
      for (const a of e.attachments) {
        const isImage = /^image\/(jpeg|png|gif|webp)$/.test(a.content_type || '');
        files.append(h('span', {},
          isImage ? h('a', { href: a.url, target: '_blank', rel: 'noopener' }, h('img', { class: 'thumb', src: a.url, alt: a.filename })) : null,
          h('a', { href: a.url }, a.filename), ' (' + bytes(a.size || 0) + ') ',
          h('button', {
            class: 'small', type: 'button', 'aria-label': 'Remove the file ' + a.filename, title: 'Remove this file',
            onclick: async () => {
              const ok = await confirmDialog('Remove attachment?', 'Remove "' + a.filename + '" from this log entry?', 'Remove');
              if (!ok) return;
              try {
                await api('/api/attachments/' + a.id, { method: 'DELETE' });
                toast('Removed "' + a.filename + '".', 'ok');
                load();
              } catch (err) { toast('Could not remove the file: ' + err.message, 'error'); }
            },
          }, '×')));
      }
      const picker = h('input', { type: 'file' });
      picker.addEventListener('change', async () => {
        if (!picker.files.length) return;
        const fd = new FormData();
        fd.append('file', picker.files[0]);
        try {
          await api('/api/log/' + e.id + '/attachments', { method: 'POST', body: fd });
          toast('Attached file.', 'ok');
          load();
        } catch (err) { toast('Could not attach the file: ' + err.message, 'error'); picker.value = ''; }
      });
      const card = h('article', { class: 'entry' },
        h('h3', {}, e.title),
        h('div', { class: 'when' }, day(e.date) + ' ' + e.date.slice(0, 4) + ', ', h('span', { class: 'chip' }, catLabel(e.category)), e.auto ? ' recorded automatically' : null),
        e.details ? h('div', { class: 'notes' }, e.details) : null, e.attachments.length ? files : null,
        h('div', { class: 'controls' }, h('label', {}, 'Attach a file (up to 25 MB) ', picker),
          h('button', { type: 'button', class: 'small', onclick: () => editCard(card, e) }, 'Edit'),
          h('button', {
            type: 'button', class: 'small',
            onclick: async () => {
              const ok = await confirmDialog('Delete log entry?', 'Delete "' + e.title + '" and all attached files?', 'Delete');
              if (!ok) return;
              try {
                await api('/api/log/' + e.id, { method: 'DELETE' });
                toast('Deleted log entry.', 'ok');
                load();
              } catch (err) { toast('Could not delete the entry: ' + err.message, 'error'); }
            },
          }, 'Delete')));
      return card;
    }
    function editCard(card, e) {
      const f = h('form', { class: 'form entry' },
        h('label', {}, 'Date', h('input', { type: 'date', name: 'date', value: e.date, required: true })),
        h('label', {}, 'Kind of change', h('select', { name: 'category' }, categories.map(c => h('option', { value: c, selected: c === e.category }, catLabel(c))))),
        h('label', { class: 'grow' }, 'What you did', h('input', { type: 'text', name: 'title', value: e.title, maxlength: 200, required: true })),
        h('label', { class: 'full' }, 'Details', h('textarea', { name: 'details', rows: 3 }, e.details)),
        h('div', { class: 'form-actions' }, h('button', { type: 'submit', class: 'btn-primary' }, 'Save changes'), h('button', { type: 'button', onclick: load }, 'Cancel')));
      f.addEventListener('submit', async ev => {
        ev.preventDefault();
        try {
          await sendJson('PUT', '/api/log/' + e.id, { date: f.elements.date.value, category: f.elements.category.value, title: f.elements.title.value, details: f.elements.details.value });
          toast('Saved changes.', 'ok');
          load();
        } catch (err) { toast('Not saved: ' + err.message, 'error'); }
      });
      card.replaceWith(f);
      f.elements.title.focus();
    }
    form.addEventListener('submit', async ev => {
      ev.preventDefault();
      const f = form.elements;
      try {
        await sendJson('POST', '/api/log', { date: f.date.value, category: f.category.value, title: f.title.value, details: f.details.value });
        f.title.value = ''; f.details.value = '';
        text('log-msg', 'Added to the log.');
        toast('Added to the house log.', 'ok');
        load();
      } catch (err) { text('log-msg', 'Not added: ' + err.message); toast('Not added: ' + err.message, 'error'); }
    });
    filter.addEventListener('change', load);
    await load();
  }

  // ---- Data health -------------------------------------------------------------------------------
  let lastHealthCov = null;
  function renderHealthCoverage(cov) {
    const el = document.getElementById('h-coverage');
    if (!el) return;
    if (cov && cov.length) {
      el.hidden = false;
      chartIn('h-coverage').setOption({
        animation: false, tooltip: { trigger: 'axis', confine: true }, grid: { left: 40, right: 10, top: 30, bottom: 36 },
        xAxis: { type: 'category', data: cov.map(d => d.date) }, yAxis: { type: 'value', min: 0, max: 100, name: '%' },
        series: [{ type: 'bar', name: 'Coverage', data: cov.map(d => ({ value: d.coverage_pct == null ? null : +d.coverage_pct.toFixed(1), itemStyle: { color: d.coverage_pct != null && d.coverage_pct >= 95 ? C.action : C.caution } })) }],
      }, true);
    } else {
      emptyChart('h-coverage');
    }
  }

  async function pageHealth() {
    if (!pageHealth._redrawHooked) {
      pageHealth._redrawHooked = true;
      registerRedraw(() => { if (lastHealthCov) renderHealthCoverage(lastHealthCov); });
    }
    const j = await api('/api/health');
    showBanner(j.banner);
    const c = j.connection;
    const link = document.getElementById('h-link');
    if (c.live === false) { link.className = ''; link.textContent = 'No live connection: the readings come from imported files.'; }
    else if (c.last_event == null) { link.className = 'waiting'; link.textContent = 'Nothing has been heard from the thermostat yet.'; }
    else link.replaceChildren(c.ongoing_outage ? h('span', { class: 'status-problem' }, 'No, the connection is down.')
      : c.connected === false ? h('span', { class: 'status-caution' }, 'Partly: readings are polled while the live connection retries.')
      : h('span', { class: 'status-ok' }, c.known ? 'Yes, live.' : 'Yes, readings are being recorded.'));
    text('h-link-sub', (c.last_event != null ? 'Last heard ' + stamp(c.last_event) + '.' : '') + (c.last_error ? ' Last error: ' + c.last_error + '.' : ''));
    text('h-samples', j.samples.count ? j.samples.count.toLocaleString('en-US') + ' readings stored.' : 'No readings stored yet.');
    text('h-samples-sub', j.samples.count ? 'From ' + stamp(j.samples.first) + ' to ' + stamp(j.samples.last) + '.' : '');

    const sensors = j.power_status || [];   // an app not restarted since an update sends none
    document.getElementById('h-power').hidden = !sensors.length;
    put('h-power-list', ...sensors.map(p => h('li', { class: p.ok ? null : 'status-problem' }, p.label + ' (' + p.entity + '): ' + p.message + '.')));

    const cov = j.coverage;
    lastHealthCov = cov;
    const good = cov.filter(d => fin(d.coverage_pct) && d.coverage_pct >= 95).length;
    put('h-coverage-answer', cov.length ? h('p', {}, ...NT(String(good)), ' of the last ' + cov.length + ' days ' + (good === 1 ? 'is' : 'are') + ' complete enough to analyze.')
      : waiting('No daily coverage yet. It is worked out every night, so it appears after the first full day of readings.'));
    renderHealthCoverage(cov);

    const gaps = document.getElementById('h-gaps');
    gaps.replaceChildren(h('thead', {}, h('tr', {}, ['From', 'To', 'Minutes', 'Cause'].map((t, i) => h('th', { scope: 'col', class: i === 3 ? 'l' : null }, t)))));
    const gb = h('tbody');
    for (const g of j.gaps.slice().reverse()) gb.append(h('tr', {}, h('td', {}, stamp(g.start)), h('td', {}, g.end == null ? 'ongoing' : stamp(g.end)), h('td', {}, num(g.minutes, 0)), h('td', { class: 'l' }, g.cause || '')));
    if (c.ongoing_outage) gb.prepend(h('tr', {}, h('td', {}, stamp(c.last_event)), h('td', {}, 'ongoing'), h('td', {}, num(c.silent_s / 60, 0)), h('td', { class: 'l' }, 'no messages (not yet in the gap table)')));
    if (!gb.children.length) gb.append(h('tr', {}, h('td', { class: 'l', colspan: 4 }, 'No gaps in the last 90 days.')));
    gaps.append(gb);

    const models = document.getElementById('h-models');
    const fitted = j.models.filter(m => m.ok).length;
    put('h-models-answer', j.models.length ? h('p', {}, ...NT(String(fitted)), ' of ' + j.models.length + ' analyses have enough data.') : waiting('No analyses have run yet. They run every night.'));
    models.replaceChildren(h('thead', {}, h('tr', {}, ['Analysis', 'Grade', 'Days', 'Window ends', 'Status'].map((t, i) => h('th', { scope: 'col', class: i === 4 ? 'l' : null }, t)))));
    const mb = h('tbody');
    for (const m of j.models) {
      mb.append(h('tr', {}, h('td', { class: 'l' }, m.title || m.kind.replace(/_/g, ' ')), h('td', {}, m.ok ? gradeOf(m) : h('span', { class: 'grade grade-' + m.grade }, '–')), h('td', {}, String(m.n)),
        h('td', {}, m.window_end == null ? '–' : stamp(m.window_end)), h('td', { class: 'l wrap' }, m.ok ? 'fitted' : sentence(m.message))));
    }
    if (!j.models.length) mb.append(h('tr', {}, h('td', { class: 'l', colspan: 5 }, 'No analyses registered.')));
    models.append(mb);
    const an = j.analysis || {};
    const notes = [];
    if (an.last_run) notes.push('The analyses last ran ' + stamp(an.last_run) + '.');
    for (const p of an.problems || []) notes.push('Problem: ' + p + '.');
    if (an.pending_recompute_from) notes.push('A tag changed on ' + an.pending_recompute_from + ': the longer fits that include that day are recomputed at the next nightly run.');
    text('h-analysis', notes.join(' '));

    const r = j.last_raw_event;
    text('h-raw-sub', r ? 'A ' + r.source + ' message received ' + stamp(r.received_at) + (r.truncated ? ' (cut to 2 KB).' : '.') : 'No message has been received yet.');
    const raw = text('h-raw', r ? r.text : '');
    raw.hidden = !r;

    const w = j.weather;
    if (w) {
      const wn = [w.last_success == null ? 'No weather has been fetched yet.' : 'Last fetched ' + stamp(w.last_success) + '.'];
      if (w.problem) wn.push('Problem: ' + w.problem + '.');
      if (w.last_error) wn.push('Last error: ' + w.last_error + '.');
      if (w.station) {
        wn.push('Airport station ' + w.station.id + (w.station.name && w.station.name !== w.station.id ? ' (' + w.station.name + ')' : '')
          + (w.station.last_success ? ': last fetched ' + stamp(w.station.last_success) + '.' : ': not fetched yet.')
          + (w.station.last_error ? ' Last station error: ' + w.station.last_error + '.' : ''));
      }
      text('h-weather', wn.join(' '));
    }

    const wxBtn = document.getElementById('h-refresh-weather');
    const wxStatus = document.getElementById('h-weather-status');
    if (wxBtn && !wxBtn.dataset.wired) {
      wxBtn.dataset.wired = '1';
      wxBtn.addEventListener('click', async () => {
        wxBtn.disabled = true;
        if (wxStatus) wxStatus.textContent = 'Refreshing weather…';
        try {
          const res = await sendJson('POST', '/api/weather/refresh', {});
          if (wxStatus) wxStatus.textContent = res.message || 'Done.';
          toast(res.message || 'Weather refreshed.', res.ok ? 'ok' : 'caution');
          if (res.ok) await pageHealth();
        } catch (err) {
          if (wxStatus) wxStatus.textContent = 'Could not refresh: ' + err.message;
          toast('Weather refresh failed: ' + err.message, 'error');
        }
        wxBtn.disabled = false;
      });
    }

    const runBtn = document.getElementById('h-run-analysis');
    const rebBtn = document.getElementById('h-rebuild-analysis');
    const runStatus = document.getElementById('h-run-status');
    async function triggerRun(rebuild) {
      if (runBtn) runBtn.disabled = true;
      if (rebBtn) rebBtn.disabled = true;
      if (runStatus) runStatus.textContent = rebuild ? 'Rebuilding derived tables & running analyses…' : 'Running analyses…';
      try {
        let res = await api('/api/analysis/run' + (rebuild ? '?rebuild=true' : ''), { method: 'POST' });
        while (res.status === 'running' && res.job) {
          await new Promise(resolve => setTimeout(resolve, 1500));
          res = await api('/api/analysis/jobs/' + encodeURIComponent(res.job));
        }
        if (res.status === 'failed' || res.failed) {
          if (runStatus) runStatus.textContent = 'Failed: ' + (res.message || 'see the log') + '.';
          toast('Analysis run failed.', 'error');
        } else {
          const msg = res.demo ? 'Skipped on example data.' : 'Done (' + (res.fitted || 0) + ' of ' + (res.total || 0) + ' fitted).';
          if (runStatus) runStatus.textContent = msg;
          toast(msg, 'ok');
          if (!res.demo) await pageHealth();
        }
      } catch (err) {
        if (runStatus) runStatus.textContent = 'Could not run analyses: ' + err.message + '.';
        toast('Analysis run error: ' + err.message, 'error');
      }
      if (runBtn) runBtn.disabled = false;
      if (rebBtn) rebBtn.disabled = false;
    }
    if (runBtn && !runBtn.dataset.wired) {
      runBtn.dataset.wired = '1';
      runBtn.addEventListener('click', () => triggerRun(false));
    }
    if (rebBtn && !rebBtn.dataset.wired) {
      rebBtn.dataset.wired = '1';
      rebBtn.addEventListener('click', () => triggerRun(true));
    }
  }

  // ---- Settings ----------------------------------------------------------------------------------
  const SETTING_GROUPS = [
    ['Location & House', [
      ['location_name', 'Place name', { text: true }, 'A label for the location'],
      ['housing_type', 'Home construction', {
        options: [
          ['site_built', 'Site-built home (IECC)'],
          ['manufactured_hud', 'Manufactured home (HUD)'],
        ],
      }, 'Selects the envelope benchmark used on the House & heat-pump scorecard.'],
      ['floor_area_sqft', 'Conditioned floor area (sq ft)', { decimal: true }, 'Used to benchmark your house heat loss per sq ft against IECC / HUD homes.'],
      ['lat', 'Latitude', { signedDecimal: true }, 'Decimal degrees, north positive. Needed for weather and sun position.'],
      ['lon', 'Longitude', { signedDecimal: true }, 'Decimal degrees, east positive (west is negative).'],
      ['elevation_m', 'Site elevation (m)', { signedDecimal: true }, 'Elevation above sea level in meters, used for barometric pressure fallbacks.'],
      ['tz', 'Time zone', { text: true }, 'IANA name, for example America/New_York. Days and times are shown in this zone. Needs a restart; after a change run `python -m hvac rebuild` so stored days use the new zone.'],
      ['nws_station', 'NWS airport station', { text: true }, 'e.g. KORD. Blank picks the nearest airport automatically; "off" uses Open-Meteo only.'],
      ['house_front_bearing', 'Front wall bearing (°)', { decimal: true }, 'Compass direction the front of the house faces, 0 to 360.'],
    ]],
    ['Heat Pump Ratings', [
      ['rated_btuh_47', 'Rated heat output at 47 °F (BTU/h)', { decimal: true }, 'From the heat pump data sheet (or look up on Your heat pump).'],
      ['rated_btuh_17', 'Rated heat output at 17 °F (BTU/h)', { decimal: true }, ''],
      ['rated_btuh_5', 'Rated heat output at 5 °F (BTU/h)', { decimal: true }, ''],
      ['duct_efficiency', 'Duct delivery efficiency (0.50–1.00)', { decimal: true }, 'Share of rated heat-pump output reaching living spaces (default 0.85; lower for unconditioned crawlspace/underbelly ducts).'],
    ]],
    ['Phone Alerts & Monitoring', [
      ['ntfy_server', 'ntfy server', { text: true }, 'Where phone alerts are sent.'],
      ['ntfy_topic', 'ntfy topic', { secret: 'ntfy_topic_set', clearKey: 'clear_ntfy_topic' }, 'Letters, digits, - and _. Anyone who knows the topic can read the alerts.'],
      ['digest_hour', 'Daily summary hour (0-23 or off)', { text: true }, 'Local hour for the daily morning ntfy summary (default 7 = 7 AM; "off" disables it).'],
      ['dashboard_url', 'Dashboard address in alerts', { text: true }, 'The link a phone alert opens.'],
      ['indoor_freeze_f', 'Freeze safety alert (°F)', { decimal: true }, 'High-priority alert if indoor temp stays at or below this temperature (default 52 °F).'],
      ['indoor_overheat_f', 'Overheat safety alert (°F)', { decimal: true }, 'High-priority alert if indoor temp stays at or above this temperature (default 88 °F).'],
      ['filter_interval_run_hours', 'Filter reminder (run hours)', { decimal: true }, 'Remind to change air filter after this many heating + cooling hours (default 350 h).'],
      ['filter_interval_days', 'Filter reminder (max days)', { decimal: true }, 'Maximum calendar days between filter reminders (default 90 d).'],
      ['alerts_muted', 'Muted alerts', { text: true }, 'Managed automatically by the Alert Center toggles below (or enter comma-separated names).'],
      ['heartbeat_url', 'Heartbeat / dead-man URL', { secret: 'heartbeat_url_set', clearKey: 'clear_heartbeat_url' }, 'Optional healthcheck webhook URL pinged periodically while the collector is healthy.'],
    ]],
    ['Network & Advanced', [
      ['web_host', 'Listen address', { text: true }, '127.0.0.1 = this PC only. 0.0.0.0 = every device on the network. Needs a restart.'],
      ['web_port', 'Listen port', { decimal: true }, 'Needs a restart.'],
      ['sensor_token', 'Room-sensor bearer token', { secret: 'sensor_token_set', clearKey: 'clear_sensor_token', password: true }, 'Optional token allowing stateless POST /api/sensors/reading pushes when a dashboard password is set.'],
      ['device_mac', 'Thermostat MAC address', { text: true }, 'Filled in automatically when blank. Needs a restart.'],
    ]],
  ];

  async function pageSettings() {
    const form = document.getElementById('settings-form');
    const j = await api('/api/settings');
    const allFields = SETTING_GROUPS.flatMap(([, fields]) => fields);
    const secretControls = {};
    form.replaceChildren();
    for (const [legend, fields] of SETTING_GROUPS) {
      const collapsed = legend === 'Heat Pump Ratings' || legend === 'Network & Advanced';
      const inner = h('div', { class: 'settings-grid' });
      for (const [key, label, spec, hint] of fields) {
        let control;
        let clearWrap = null;
        if (spec.options) {
          const cur = j.settings[key] || spec.options[0][0];
          control = h('select', { name: key }, spec.options.map(([val, txt]) => h('option', { value: val, selected: val === cur }, txt)));
        } else {
          const isSet = spec.secret ? !!j[spec.secret] : false;
          const inputMode = spec.decimal ? 'decimal' : 'text';
          control = h('input', {
            type: spec.password ? 'password' : 'text',
            inputmode: inputMode,
            name: key,
            value: spec.secret ? '' : (j.settings[key] || ''),
            placeholder: isSet ? 'Saved (leave blank to keep)' : '',
            autocomplete: spec.secret ? 'off' : null,
          });
          if (spec.secret) {
            const cb = h('input', { type: 'checkbox', name: spec.clearKey });
            clearWrap = h('label', { class: 'secret-clear', hidden: !isSet }, cb, ' Clear saved value');
            cb.addEventListener('change', () => { if (cb.checked) control.value = ''; });
            control.addEventListener('input', () => { if (control.value.trim()) cb.checked = false; });
            secretControls[key] = { control, clearWrap, cb, flagKey: spec.secret, clearKey: spec.clearKey };
          }
        }
        if (clearWrap) {
          inner.append(h('div', { class: 'field-group' },
            h('label', { class: 'field' }, label, control),
            clearWrap,
            hint ? h('span', { class: 'hint' }, hint) : null));
        } else {
          inner.append(h('label', { class: 'field' }, label, control, hint ? h('span', { class: 'hint' }, hint) : null));
        }
      }
      if (collapsed) {
        form.append(h('details', { class: 'settings-details full' }, h('summary', {}, legend), inner));
      } else {
        form.append(h('fieldset', { class: 'settings-group full' }, h('legend', {}, legend), inner));
      }
    }
    form.append(h('div', { class: 'full form-actions' }, h('button', { type: 'submit', class: 'btn-primary' }, 'Save settings')));
    form.addEventListener('submit', async ev => {
      ev.preventDefault();
      const body = {};
      for (const [key] of allFields) body[key] = form.elements[key].value;
      for (const sc of Object.values(secretControls)) {
        if (sc.cb.checked) body[sc.clearKey] = true;
      }
      try {
        const r = await sendJson('PUT', '/api/settings', body);
        for (const sc of Object.values(secretControls)) {
          const nowSet = !!r[sc.flagKey];
          sc.control.value = '';
          sc.control.placeholder = nowSet ? 'Saved (leave blank to keep)' : '';
          sc.cb.checked = false;
          sc.clearWrap.hidden = !nowSet;
        }
        const msg = 'Saved.' + (r.restart_required.length ? ' Restart HVAC Insight for ' + r.restart_required.join(' and ') + ' to take effect.' : '');
        text('settings-msg', msg);
        toast(msg, 'ok');
        await showAlertRules(false);
      } catch (err) {
        text('settings-msg', 'Not saved: ' + err.message);
        toast('Could not save settings: ' + err.message, 'error');
      }
    });
    await showAlerts();
    await showAlertRules(false);
    document.getElementById('alert-test').addEventListener('click', async () => {
      text('alert-msg', 'Sending…');
      try {
        const r = await sendJson('POST', '/api/alerts/test', {});
        text('alert-msg', r.message);
        toast(r.message, r.sent ? 'ok' : 'caution');
      } catch (err) {
        text('alert-msg', 'Could not send: ' + err.message);
        toast('Could not send test alert: ' + err.message, 'error');
      }
      await showAlerts();
    });
    const chkBtn = document.getElementById('alert-check');
    if (chkBtn) chkBtn.addEventListener('click', async () => {
      text('alert-msg', 'Checking alert rules…');
      try {
        const r = await sendJson('POST', '/api/alerts/check', {});
        text('alert-msg', r.message);
        toast(r.message, 'info');
      } catch (err) {
        text('alert-msg', 'Check failed: ' + err.message);
        toast('Alert check failed: ' + err.message, 'error');
      }
      await Promise.all([showAlerts(), showAlertRules(false)]);
    });
    const flt = document.getElementById('alert-filter');
    if (flt) flt.addEventListener('change', () => renderAlertHistory());
  }

  let _cachedAlerts = [];
  async function showAlerts() {
    const j = await api('/api/alerts');
    _cachedAlerts = j.alerts || [];
    const flt = document.getElementById('alert-filter');
    if (flt) {
      const prev = flt.value;
      const kinds = Array.from(new Set(_cachedAlerts.map(a => a.kind))).sort();
      flt.replaceChildren(h('option', { value: '' }, 'All alerts (' + _cachedAlerts.length + ')'),
        ...kinds.map(k => h('option', { value: k }, k)));
      if (kinds.includes(prev)) flt.value = prev;
    }
    renderAlertHistory();
  }

  function renderAlertHistory() {
    const list = document.getElementById('alert-list');
    const flt = document.getElementById('alert-filter');
    const want = flt ? flt.value : '';
    const rows = want ? _cachedAlerts.filter(a => a.kind === want) : _cachedAlerts;
    const labels = { sent: 'sent', muted: 'muted, not sent', not_sent: 'not sent' };
    list.replaceChildren(...(rows.length
      ? rows.map(a => h('li', {}, stamp(a.ts) + ': ' + a.message + ' (' + labels[a.state] + ')'))
      : [h('li', {}, 'No alerts yet.')]));
  }

  async function showAlertRules(syncSettingsInput = true) {
    const box = document.getElementById('alert-rules');
    if (!box) return;
    const j = await api('/api/alerts/rules');
    const rules = j.rules || [];
    if (syncSettingsInput) {
      const form = document.getElementById('settings-form');
      if (form && form.elements && form.elements.alerts_muted) {
        form.elements.alerts_muted.value = rules.filter(r => r.muted).map(r => r.kind).sort().join(',');
      }
    }
    const cards = rules.map(r => {
      const badge = r.muted
        ? h('span', { class: 'grade' }, 'Muted')
        : r.active
          ? h('span', { class: 'grade grade-D' }, 'Active')
          : h('span', { class: 'grade grade-A' }, 'OK');
      const toggle = h('button', { type: 'button', class: 'btn small' }, r.muted ? 'Unmute' : 'Mute');
      toggle.addEventListener('click', async () => {
        toggle.disabled = true;
        try {
          await sendJson('PUT', '/api/alerts/rules/' + encodeURIComponent(r.kind), { muted: !r.muted });
          toast((r.muted ? 'Unmuted ' : 'Muted ') + r.label + '.', 'ok');
          await showAlertRules(true);
        } catch (err) {
          text('alert-msg', 'Could not update rule: ' + err.message);
          toast('Could not update rule: ' + err.message, 'error');
          toggle.disabled = false;
        }
      });
      const actions = [toggle];
      if (r.active) {
        const clr = h('button', { type: 'button', class: 'btn small' }, 'Clear');
        clr.addEventListener('click', async () => {
          clr.disabled = true;
          try {
            await sendJson('PUT', '/api/alerts/rules/' + encodeURIComponent(r.kind), { clear_active: true });
            toast('Cleared active alert.', 'ok');
            await showAlertRules(true);
          } catch (err) {
            text('alert-msg', 'Could not clear episode: ' + err.message);
            toast('Could not clear episode: ' + err.message, 'error');
            clr.disabled = false;
          }
        });
        actions.push(clr);
      }
      const meta = 'Cooldown ' + (r.cooldown_h >= 24 ? Math.round(r.cooldown_h / 24) + 'd' : r.cooldown_h + 'h')
        + (r.last_ts ? ' · Last: ' + stamp(r.last_ts) : ' · Never triggered');
      return h('div', { class: 'rule-card' },
        h('div', { class: 'rule-head' }, h('strong', {}, r.label), badge),
        h('p', { class: 'more' }, r.description),
        h('div', { class: 'rule-foot' }, h('span', { class: 'hint' }, meta), h('div', { class: 'rule-acts' }, ...actions)));
    });
    box.replaceChildren(...cards);
  }

  // ---- House performance ---------------------------------------------------------------------------
  const ivCell = (lo, hi, d) => h('td', {}, lo != null && hi != null ? num(lo, d) + ' to ' + num(hi, d) : '');
  const fieldRow = (label, v, unit, d, lo, hi) => h('tr', {}, h('td', { class: 'l' }, label), h('td', {}, num(v, d)), h('td', { class: 'l' }, unit || ''), ivCell(lo, hi, d));
  const fieldTable = rows => h('div', { class: 'scroll' }, h('table', { class: 'table' },
    h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, ''), h('th', { scope: 'col' }, 'Value'), h('th', { scope: 'col', class: 'l' }, 'Unit'), h('th', { scope: 'col' }, '90% range'))), h('tbody', {}, rows)));

  // Thermal-model card: structure, UA, leakage, internal gains and (below it) the delivered-heat curve.
  function rcDetails(box, c) {
    const rc = c.rc;
    const rows = [];
    const addRow = (it, label) => rows.push(fieldRow(label || it.label, it.value, it.unit, it.digits, it.lo, it.hi));
    if (rc.ua) addRow(rc.ua);
    if (rc.infiltration) addRow(rc.infiltration);
    for (const g of rc.gains) addRow(g, 'Internal gains, ' + g.label);
    box.append(h('p', { class: 'explain-tech' }, 'Model: ' + rc.structure.label + ' (' + rc.structure.id + ').'));
    if (rows.length) box.append(fieldTable(rows));
    box.append(rc.absolute
      ? h('p', {}, 'Absolute values assume the heat pump delivers its rated output during long runs in the cold.')
      : h('div', { class: 'explain-pair' },
        h('p', { class: 'explain-plain' }, 'Relative heat-loss scale (look up your heat pump model on the Your heat pump page to convert these to BTU/h).'),
        h('p', { class: 'explain-tech', title: rc.reason_detail || '' }, 'Relative values only (per unit of the air\'s heat capacity): ' + rc.reason + '.')));
    box.append(h('p', {}, 'Delivered heat against outdoor temperature (' + rc.delivered.unit + '), with its 90% band:'));
    box.append(h('div', { id: 'perf-rc-' + c.kind, class: 'figure short', role: 'img', 'aria-label': 'Delivered heat curve against outdoor temperature with 90% confidence band' }));
  }

  function rcCurve(c) {
    const d = c.rc.delivered;
    const pts = d.points;
    const chart = chartIn('perf-rc-' + c.kind);
    if (!chart) return;
    chart.setOption({
      animation: false, tooltip: { trigger: 'axis', confine: true }, grid: { left: 56, right: 16, top: 30, bottom: 36 },
      xAxis: { type: 'value', name: 'outdoor °F', nameLocation: 'middle', nameGap: 24, min: 0, max: 60 },
      yAxis: { type: 'value', name: d.unit, scale: true },
      visualMap: [thermalMap(d.has_band ? 2 : 0, 0)],
      series: [
        ...(d.has_band ? [
          { name: 'low', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false }, data: pts.map(p => [p[0], p[2]]) },
          { name: '90% band', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { valueFormatter: (v, i) => rangeText(pts[i][2], pts[i][3]) }, areaStyle: { color: rgba(C.ink2, 0.18) }, data: pts.map(p => [p[0], p[3] - p[2]]) },
        ] : []),
        { name: 'delivered heat', type: 'line', symbol: 'none', lineStyle: { width: 3 }, data: pts.map(p => [p[0], p[1]]) },
      ],
    }, true);
  }

  async function pagePerformance() {
    const j = await api('/api/performance');
    const byKind = Object.fromEntries(j.cards.map(c => [c.kind, c]));
    const ok = k => byKind[k] && byKind[k].result.ok;
    const answer = document.getElementById('perf-answer');
    answer.replaceChildren();
    const rc = ok('rc_heat') && byKind.rc_heat.rc;
    if (ok('cp_heat')) {
      const r = byKind.cp_heat.result, v = r.values;
      const iv = range(r.intervals.heat_loss_index, 1);
      add(answer, h('p', {}, isEarly(r) ? 'Early estimate: about ' : 'About ', ...N(v.heat_loss_index, 1, 'min'), ' of heating for every °F-day colder than ' + (isEarly(r) ? 'roughly ' : '') + num(v.balance_point, 0) + '\u00A0°F, where heating starts.'),
        isEarly(r) ? earlyNote(r, iv ? iv + '\u00A0min' : null) : h('p', { class: 'more' }, (iv ? '90% range ' + iv + ', ' : ''), gradeOf(r), ', from ' + r.n + ' days.'));
    }
    if (rc && rc.ua) {
      const uaText = num(rc.ua.value, rc.ua.digits) + '\u00A0' + rc.ua.unit
        + (rc.ua.lo != null ? ' (' + num(rc.ua.lo, rc.ua.digits) + ' to ' + num(rc.ua.hi, rc.ua.digits) + ')' : '');
      if (rc.absolute) {
        answer.append(h('p', { class: 'more' }, 'The thermal model puts the heat loss at ' + uaText + ', ', gradeOf(byKind.rc_heat.result), '.'));
      } else {
        answer.append(h('p', { class: 'more explain-tech' }, 'Thermal model UA: ' + uaText + ' (per unit of air heat capacity), ', gradeOf(byKind.rc_heat.result), '.'));
      }
    }
    const caveats = [];
    if (byKind.cp_heat && (byKind.cp_heat.warnings || []).length) {
      for (const w of byKind.cp_heat.warnings) caveats.push({ text: 'Note: ' + w, caution: true });
    }
    for (const dn of (j.day_night_notes || [])) {
      caveats.push({ text: dn.text, caution: !!dn.wide });
    }
    if (caveats.length) {
      answer.append(h('details', { class: 'caveats-disclosure' },
        h('summary', {}, 'Notes & caveats (' + caveats.length + ')'),
        ...caveats.map(cv => h('p', { class: 'more' + (cv.caution ? ' status-caution' : '') }, cv.text))));
    }
    if (!answer.children.length) answer.append(waitingFor(byKind.cp_heat ? byKind.cp_heat.result : { message: 'not enough data yet: the heating baseline has not run' }, true));
    const marks = [];
    if (ok('cp_heat') && fin(byKind.cp_heat.result.values.balance_point)) marks.push({ temp: byKind.cp_heat.result.values.balance_point, label: isEarly(byKind.cp_heat.result) ? 'heating starts (early)' : 'heating starts', kind: 'balance', approx: isEarly(byKind.cp_heat.result) });
    if (ok('cp_cool') && fin(byKind.cp_cool.result.values.balance_point)) marks.push({ temp: byKind.cp_cool.result.values.balance_point, label: isEarly(byKind.cp_cool.result) ? 'cooling starts (early)' : 'cooling starts', kind: 'custom', approx: isEarly(byKind.cp_cool.result) });
    rail(marks);

    const sc = j.scatter;
    const pts = (key, season, excluded) => sc.days
      .filter(d => d[key] != null && (excluded ? d.excluded : !d.excluded) && (d.season === season || d.season == null))
      .map(d => [d.out_mean, d[key], d.date, d.excluded || '']);
    text('perf-scatter-note', sc.days.length ? 'Each dot is one day of the last 90, colored by its outdoor temperature on the rail\'s scale; hollow grey dots are days left out of the fits. The lines are the fitted baselines. Tap a dot to open that day on the timeline.'
      : '');
    function drawPerfScatter() {
      if (!sc.days.length) return;
      const scChart = chartIn('perf-scatter');
      if (!scChart) return;
      const coarseScatter = isCoarse();
      const lines = sc.fit_lines.map(f => ({ name: f.label + ' fit', type: 'line', showSymbol: false, data: f.points, color: f.season === 'heating' ? C.ink : C.action, lineStyle: { width: 2, color: f.season === 'heating' ? C.ink : C.action }, z: 5 }));
      scChart.setOption({
        animation: false, legend: { type: 'plain', top: 0, left: 0, right: 0, itemWidth: 14, itemGap: 10, textStyle: { fontSize: 11 } }, grid: { left: 52, right: 16, top: gridTop(62, 86), bottom: 44 },
        tooltip: {
          trigger: 'item', confine: true, enterable: coarseScatter,
          formatter: p => p.data && p.data[2]
            ? esc(p.data[2]) + '<br>' + p.data[0].toFixed(1) + '\u00A0°F, ' + Math.round(p.data[1]) + '\u00A0min'
              + (p.data[3] ? '<br>left out: ' + esc(p.data[3]) : '')
              + (coarseScatter ? '<br><a href="/timeline?date=' + encodeURIComponent(p.data[2]) + '">Open day →</a>' : '<br>Click to view timeline')
            : '',
        },
        xAxis: { type: 'value', name: 'outdoor mean °F', scale: true, nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'runtime min/day' },
        visualMap: [thermalMap(0, 0)],
        series: [
          { name: 'Heating days', type: 'scatter', color: C.warm, data: pts('runtime_heat_min', 'heating', false) },
          { name: 'Cooling days', type: 'scatter', color: C.action, data: pts('runtime_cool_min', 'cooling', false) },
          { name: 'Left out', type: 'scatter', color: C.ink2, itemStyle: { color: 'transparent', borderColor: C.ink2, borderWidth: 1 }, data: sc.days.filter(d => d.excluded && d.runtime_heat_min != null).map(d => [d.out_mean, d.runtime_heat_min + (d.runtime_cool_min || 0), d.date, d.excluded]) },
          ...lines,
        ],
      }, true);
    }
    if (!sc.days.length) {
      emptyChart('perf-scatter');
      if (!ok('cp_heat')) answer.append(h('p', { class: 'more' }, 'The chart of runtime against outdoor temperature appears once daily summaries exist (after the first nightly analysis).'));
    } else {
      drawPerfScatter();
      registerRedraw(drawPerfScatter);
      const scChart = chartIn('perf-scatter');
      scChart.on('click', params => {
        if (!isCoarse() && params.data && params.data[2]) location.href = '/timeline?date=' + encodeURIComponent(params.data[2]);
      });
    }

    summers(j.cooling || []);

    // trends: the thermal model's UA trend (sun handled physically) first; see trend_info notes for the others
    const holder = document.getElementById('perf-trends');
    const info = j.trend_info || {};
    const ordered = [...j.cards].filter(c => (j.trends[c.kind] || []).length).sort((a, b) => ((info[b.kind] || {}).headline ? 1 : 0) - ((info[a.kind] || {}).headline ? 1 : 0));
    const lead = ordered[0];
    const ta = document.getElementById('perf-trend-answer');
    if (!lead) ta.replaceChildren(waiting('Not enough data yet: no month has a fitted result. The first monthly point appears after a month of heating or cooling data.'));
    else {
      const t = j.trends[lead.kind], f = info[lead.kind] || lead.fields[0] || {};
      if (t.length < 2) ta.replaceChildren(waiting('Needs at least two months with a fit to show a change; there is ' + t.length + ' so far (' + t[0].date.slice(0, 7) + ').'));
      else {
        const a = t[0], b = t[t.length - 1], pct = fin(a.value) && a.value ? (b.value - a.value) / Math.abs(a.value) * 100 : null;
        const overlap = a.lo != null && b.lo != null && a.hi != null && b.hi != null && !(b.hi < a.lo || b.lo > a.hi);
        const sig = v => num(v, Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : Math.abs(v) >= 1 ? 2 : 3);
        const what = lead.title + ': ' + (f.label || 'value').replace(/^./, ch => ch.toLowerCase());
        const span = ' between ' + a.date.slice(0, 7) + ' and ' + b.date.slice(0, 7);
        ta.replaceChildren(pct != null && Math.abs(pct) < 1
          ? h('p', {}, what + ' stayed about the same (' + sig(a.value) + ' and ' + sig(b.value) + ')' + span + '.')
          : h('p', {}, what + ' went from ' + sig(a.value) + ' to ' + sig(b.value) + span + (pct != null ? ', ' : '.'),
            ...(pct != null ? [...NT((pct > 0 ? '+' : '−') + num(Math.abs(pct), 0), '%')] : []), pct != null ? '.' : ''),
          h('p', { class: 'more' }, overlap ? 'The 90% ranges overlap, so this is not yet a clear change.' : h('span', { class: pct < 0 ? 'status-ok' : 'status-caution' }, 'The 90% ranges do not overlap: a real change' + (/cool/.test(lead.kind) ? (pct < 0 ? ', less heat getting in.' : ', more heat getting in.') : pct < 0 ? ', less heat lost.' : ', more heat lost.'))));
      }
    }
    for (const c of ordered) {
      const t = j.trends[c.kind];
      const ti = info[c.kind];
      const f = ti || c.fields[0];
      holder.append(h('h3', {}, c.title + (f ? ': ' + f.label + (f.unit ? ' (' + f.unit + ')' : '') : '')));
      if (ti && ti.note) holder.append(h('p', { class: 'details' }, ti.note));
      const id = 'perf-trend-' + c.kind;
      holder.append(h('div', { id, class: 'figure short', role: 'img', 'aria-label': 'Monthly trend for ' + c.title }));
      const drawTrend = () => {
        const ch = chartIn(id);
        if (!ch) return;
        ch.setOption({
          animation: false, tooltip: { trigger: 'axis', confine: true }, grid: { left: 56, right: 16, top: 30, bottom: 30 },
          xAxis: { type: 'category', data: t.map(p => p.date.slice(0, 7)) },
          yAxis: { type: 'value', scale: true },
          series: [
            { name: 'low', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false }, data: t.map(p => p.lo) },
            { name: '90% range', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { valueFormatter: (v, i) => rangeText(t[i].lo, t[i].hi) }, areaStyle: { color: rgba(C.action, 0.15) }, data: t.map(p => p.lo != null && p.hi != null ? p.hi - p.lo : null) },
            { name: f ? f.label : 'value', type: 'line', color: C.action, data: t.map(p => p.value) },
          ],
        }, true);
      };
      drawTrend();
      registerRedraw(drawTrend);
    }

    // every model, quietly (waiting/off-season models collapsed by default for phone scrolling)
    const cards = document.getElementById('perf-cards');
    const renderCard = (target, c) => {
      const r = c.result;
      const early = EARLY_KINDS.includes(c.kind);
      const box = h('div', { class: 'details' }, h('h3', {}, c.title, r.ok && !isEarly(r) ? h('span', { class: 'sub' }, ', ', gradeOf(r), ', from ' + r.n + ' days') : null, isEarly(r) ? h('span', { class: 'sub' }, ', early estimate') : null));
      if (!r.ok) box.append(waitingFor(r, early));
      if (r.ok) {
        if (isEarly(r)) box.append(earlyNote(r));
        for (const w of (c.warnings || [])) box.append(h('p', { class: 'more status-caution' }, 'Note: ' + w));
        const rows = c.fields.filter(f => r.values[f.key] != null).map(f => { const iv = r.intervals[f.key]; return fieldRow(f.label, r.values[f.key], f.unit, f.digits, iv && iv[0], iv && iv[1]); });
        if (rows.length) box.append(fieldTable(rows));
        if (c.rc) rcDetails(box, c);
      }
      target.append(box);
      if (c.rc && c.rc.delivered) {
        rcCurve(c);
        registerRedraw(() => rcCurve(c));
      }
    };
    const ready = j.cards.filter(c => c.result.ok);
    const waitingCards = j.cards.filter(c => !c.result.ok);
    for (const c of ready) renderCard(cards, c);
    if (waitingCards.length) {
      const grp = h('details', { class: 'waiting-group' },
        h('summary', {}, 'Waiting for season or more data (' + waitingCards.length + ' ' + (waitingCards.length === 1 ? 'model' : 'models') + ')'));
      for (const c of waitingCards) renderCard(grp, c);
      cards.append(grp);
    }
  }

  // month by month, how well the house cools
  function summers(months) {
    const answer = document.getElementById('cool-answer'), list = document.getElementById('cool-months');
    if (!months.length) {
      answer.replaceChildren(h('p', { class: 'waiting' }, 'No cooling recorded yet. The first month appears once the heat pump has cooled.'));
      return;
    }
    const name = m => new Date(+m.slice(0, 4), +m.slice(5, 7) - 1, 1).toLocaleDateString('en-US', { month: 'long', year: 'numeric' });
    const rated = months.filter(m => m.min_per_degree_day != null);
    const now = rated[rated.length - 1], last = months[months.length - 1];
    if (!now) answer.replaceChildren(h('p', {}, 'In ' + name(last.month) + ' it cooled for ', ...N(last.hours, 0, 'h'), '. It has been too mild to say how well the house holds up.'));
    else {
      const yearAgo = rated.find(m => m.month === (now.month.slice(0, 4) - 1) + now.month.slice(4));
      // both years with the mugginess evened out when both have it, else both as measured
      const key = yearAgo && now.adjusted_min_per_degree_day != null && yearAgo.adjusted_min_per_degree_day != null ? 'adjusted_min_per_degree_day' : 'min_per_degree_day';
      const change = yearAgo && yearAgo[key] ? (now[key] / yearAgo[key] - 1) * 100 : null;
      const evened = key === 'adjusted_min_per_degree_day' ? ' (allowing for how muggy each was)' : '';
      answer.replaceChildren(h('p', {}, 'In ' + name(now.month) + ' it took ', ...N(now.min_per_degree_day, 0, 'min'), ' of cooling per degree-day.'),
        h('p', { class: 'more' }, change == null ? 'There is no ' + name((now.month.slice(0, 4) - 1) + now.month.slice(4)) + ' to compare with yet.'
          : Math.abs(change) < 5 ? 'About the same as a year earlier' + evened + '.'
          : h('span', { class: change < 0 ? 'status-ok' : 'status-caution' }, num(Math.abs(change), 0) + '% ' + (change < 0 ? 'less than a year earlier' : 'more than a year earlier') + evened + (change < 0 ? ': it cools more easily.' : ': it is working harder.'))));
    }
    const above = v => v == null ? '–' : v > 0.5 ? num(v, 1) + '\u00A0°F over' : 'held';
    const cell = (v, d, unit) => v == null ? '–' : num(v, d) + (unit || '');
    const muggy = v => v == null ? '–' : (v >= 65 ? 'muggy' : v >= 55 ? 'sticky' : 'dry') + ', dew point ' + num(v, 0) + '\u00A0°F';
    const adjusted = months.some(m => m.adjusted_min_per_degree_day != null);
    list.replaceChildren(h('div', { class: 'scroll' }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, ['Month', 'Min per degree-day', ...(adjusted ? ['Allowing for mugginess'] : []), 'Cooling hours', 'Setting', 'Outdoor air', 'Indoor humidity', 'Hottest day', 'Days counted'].map(t => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, [...months].reverse().map(m => h('tr', {}, h('td', {}, name(m.month)), h('td', {}, cell(m.min_per_degree_day, 1)), adjusted ? h('td', {}, cell(m.adjusted_min_per_degree_day, 1)) : null, h('td', {}, cell(m.hours, 0)),
        h('td', {}, above(m.above_setting_f)), h('td', {}, muggy(m.muggy_dew_point_f)), h('td', {}, cell(m.humidity, 0, '%')),
        h('td', {}, m.hottest_f == null ? '–' : num(m.hottest_f, 0) + '\u00A0°F, ran ' + num(m.hottest_day_hours, 1) + '\u00A0h'), h('td', {}, String(m.days))))))));
    const chart = document.getElementById('cool-chart');
    chart.hidden = rated.length < 2;
    if (rated.length >= 2) {
      const drawCool = () => chartIn('cool-chart').setOption({
        animation: false, tooltip: { trigger: 'axis', confine: true }, grid: { left: 44, right: 16, top: 30, bottom: 30 },
        xAxis: { type: 'category', data: rated.map(m => m.month) }, yAxis: { type: 'value', name: 'min per degree-day', nameTextStyle: { align: 'left' } },
        series: [{ name: 'min per degree-day', type: 'bar', color: C.action, data: rated.map(m => m.min_per_degree_day) }],
      }, true);
      drawCool();
      registerRedraw(drawCool);
    }
  }

  // ---- Sun -----------------------------------------------------------------------------------------
  // cooling days: the same sunny-against-overcast look, shown only once the heat pump has cooled
  function summerSun(j) {
    const box = document.getElementById('sun-summer');
    box.hidden = !j.cooling_seen;
    if (!j.cooling_seen) return;
    const p = j.pairs_cool, sum = document.getElementById('sun-cool-summary');
    if (!p.ok) sum.append(waiting(p.message));
    else {
      const d = p.values.runtime_diff_min;
      sum.append(h('p', {}, 'On clear days the heat pump cooled ', ...N(Math.abs(d), 0, 'min'), (d >= 0 ? ' longer' : ' less') + ' than on matching overcast days.'),
        h('p', { class: 'more' }, (p.intervals.runtime_diff_min ? '90% range ' + range(p.intervals.runtime_diff_min, 0) + '\u00A0min, ' : '') + 'across ' + p.n + ' pairs with about ' + num(p.values.sun_diff_kwh, 1) + '\u00A0kWh/m² more sun.'));
      const rows = j.cool_pair_rows.map(r => h('tr', {}, h('td', {}, r.clear), h('td', {}, num(r.clear_sun_kwh, 1)), h('td', {}, duration(r.clear_runtime_min)),
        h('td', {}, r.cloudy), h('td', {}, num(r.cloudy_sun_kwh, 1)), h('td', {}, duration(r.cloudy_runtime_min)),
        h('td', {}, Math.round(r.clear_runtime_min - r.cloudy_runtime_min) + '\u00A0min')));
      document.getElementById('sun-cool-pairs').append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
        h('thead', {}, h('tr', {}, ...['Clear day', 'Sun kWh/m²', 'Runtime', 'Overcast day', 'Sun kWh/m²', 'Runtime', 'Difference'].map(c => h('th', { scope: 'col' }, c)))),
        h('tbody', {}, rows))));
    }
    if (j.added_today_min != null) sum.append(h('p', { class: 'more' }, "Today's sun so far added about " + num(j.added_today_min, 0) + '\u00A0min of cooling (same-day effect only).'));
    const o = j.cool_overshoot_f, side = v => num(Math.abs(v), 1) + '\u00A0°F ' + (v >= 0 ? 'above' : 'below');
    if (o && o.clear != null && o.cloudy != null) document.getElementById('sun-cool-overshoot').append(h('p', {},
      'Between noon and 5 pm the warmest reading was on average ' + side(o.clear) + ' the cooling setting on clear days (' + o.n_clear + ' days), and ' + side(o.cloudy) + ' on overcast days (' + o.n_cloudy + ' days).'));
    const pr = j.cool_profile;
    if (!(pr.clear && pr.cloudy)) { emptyChart('sun-cool-profile'); return; }
    text('sun-cool-profile-note', 'Mean cooling run time in each hour of the day (local time) on the clear and the overcast days of the pairs.');
    const drawCoolProfile = () => chartIn('sun-cool-profile').setOption({
      animation: false, legend: { type: 'plain', top: 0, left: 0, right: 0, itemGap: 12 }, tooltip: { trigger: 'axis', confine: true }, grid: { left: 52, right: 16, top: 48, bottom: 30 },
      xAxis: { type: 'category', data: Array.from({ length: 24 }, (_, i) => String(i).padStart(2, '0') + ':00') }, yAxis: { type: 'value', name: 'min per hour', max: 60 },
      series: [
        { name: 'Clear days', type: 'line', color: C.sun, lineStyle: { width: 2.5 }, data: pr.clear },
        { name: 'Overcast days', type: 'line', color: C.ink2, data: pr.cloudy },
      ],
    }, true);
    drawCoolProfile();
    registerRedraw(drawCoolProfile);
  }

  async function pageSun() {
    const j = await api('/api/sun');
    const s = j.solar, heat = j.seasons.heating, cool = j.seasons.cooling;
    const answer = document.getElementById('sun-answer');
    answer.replaceChildren();
    if (s.ok && heat && heat.ok) {
      answer.append(h('p', {}, 'On an average heating day the sun takes about ', ...N(Math.abs(heat.effect_min_per_day), 0, 'min'), ' off the heat pump\'s runtime.'),
        h('p', { class: 'more' }, num(Math.abs(heat.sun_coef), 1) + '\u00A0min per kWh/m² of sun' + (heat.interval ? ' (90% range ' + range(heat.interval.map(Math.abs).sort((a, b) => a - b), 1) + ')' : '') + ', on ' + num(heat.mean_sun_kwh, 1) + '\u00A0kWh/m² a day; ', gradeOf(s), '.'));
    } else answer.append(waiting(s.ok ? 'Heating season: ' + ((heat && heat.refusal) || 'no result yet') : s.message));
    if (s.ok && cool && cool.ok) answer.append(h('p', { class: 'more' }, 'On an average cooling day it adds about ' + num(Math.abs(cool.effect_min_per_day), 0) + '\u00A0min of cooling.'));
    else if (s.ok && cool) answer.append(h('p', { class: 'more' }, 'Cooling season: ' + sentence(cool.refusal || 'no result yet')));

    const cards = document.getElementById('sun-cards');
    const night = j.night, allDay = j.all_day, t = j.today;
    cards.append(night.ok
      ? h('p', {},
        (isEarly(night)
          ? 'Early estimate' + (night.early && night.early.days_have != null ? ', ' + night.early.days_have + ' of ' + night.early.days_needed + ' days' : '') + ': after dark the heat-loss index is '
          : 'After dark the heat-loss index is ')
        + num(night.values.heat_loss_index, 1) + '\u00A0min per °F-day'
        + (range(night.intervals.heat_loss_index, 1) ? ' (' + range(night.intervals.heat_loss_index, 1) + ')' : '')
        + (allDay.ok && allDay.values.heat_loss_index != null ? ', against ' + num(allDay.values.heat_loss_index, 1) + ' over whole days: the night-only figure leaves the sun out' : '')
        + '. From ' + night.n + ' nights, two hours after sunset to sunrise.')
      : waitingFor({ message: 'Night-only heat loss: ' + night.message }, true));
    const nc = j.night_cool, dc = j.all_day_cool;
    if (nc.ok) {
      const e = nc.early || {};
      const iv = range(nc.intervals.heat_gain_index, 1);
      cards.append(h('p', {}, (isEarly(nc) ? 'Early estimate' + (e.days_have != null ? ', ' + e.days_have + ' of ' + e.days_needed + ' days' : '') + ': after dark the heat-gain index is ' : 'After dark the heat-gain index is ')
        + num(nc.values.heat_gain_index, 1) + '\u00A0min per °F-day' + (iv ? ' (' + iv + ')' : '')
        + (dc.ok && dc.values.heat_gain_index != null ? ', against ' + num(dc.values.heat_gain_index, 1) + ' over whole days: the night-only figure leaves the sun out' : '')
        + '. From ' + nc.n + ' nights, two hours after sunset to sunrise.'));
    } else if (dc.ok) cards.append(waitingFor({ message: 'Night-only heat gain: ' + nc.message }, true));
    cards.append(h('p', {}, t.sun_kwh == null ? 'No sun figure yet today.' : 'Sun so far today: ' + num(t.sun_kwh, 2) + '\u00A0kWh/m²' + (t.sun_saved_min == null ? '.' : ', which saved about ' + num(t.sun_saved_min, 0) + '\u00A0min of heating (same-day effect only: the warmth the sun stores in the house shows up later and is not counted).')));

    summerSun(j);

    const p = j.pairs;
    const sum = document.getElementById('sun-pairs-summary');
    if (!p.ok) sum.append(waiting(p.message));
    else {
      sum.append(h('p', {}, 'On overcast days the heat pump ran ', ...N(p.values.runtime_diff_min, 0, 'min'), ' longer than on matching clear days.'),
        h('p', { class: 'more' }, (p.intervals.runtime_diff_min ? '90% range ' + range(p.intervals.runtime_diff_min, 0) + '\u00A0min, ' : '') + 'across ' + p.n + ' pairs with about ' + num(p.values.sun_diff_kwh, 1) + '\u00A0kWh/m² less sun.'));
      const rows = j.pair_rows.map(r => h('tr', {}, h('td', {}, r.clear), h('td', {}, num(r.clear_sun_kwh, 1)), h('td', {}, duration(r.clear_runtime_min)),
        h('td', {}, r.cloudy), h('td', {}, num(r.cloudy_sun_kwh, 1)), h('td', {}, duration(r.cloudy_runtime_min)),
        h('td', {}, Math.round(r.cloudy_runtime_min - r.clear_runtime_min) + '\u00A0min')));
      document.getElementById('sun-pairs').append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
        h('thead', {}, h('tr', {}, ...['Clear day', 'Sun kWh/m²', 'Runtime', 'Overcast day', 'Sun kWh/m²', 'Runtime', 'Difference'].map(c => h('th', { scope: 'col' }, c)))),
        h('tbody', {}, rows))));
    }

    const pr = j.profile;
    const hasProfile = pr.clear && pr.cloudy;
    text('sun-profile-note', hasProfile ? 'Mean runtime in each hour of the day (local time) on the clear and the overcast days of the pairs.' : '');
    if (hasProfile) {
      const hoursAxis = Array.from({ length: 24 }, (_, i) => String(i).padStart(2, '0') + ':00');
      const drawProfile = () => chartIn('sun-profile').setOption({
        animation: false, legend: { type: 'plain', top: 0, left: 0, right: 0, itemGap: 12 }, tooltip: { trigger: 'axis', confine: true }, grid: { left: 52, right: 16, top: 48, bottom: 30 },
        xAxis: { type: 'category', data: hoursAxis }, yAxis: { type: 'value', name: 'min per hour', max: 60 },
        series: [
          { name: 'Clear days', type: 'line', color: C.sun, lineStyle: { width: 2.5 }, data: pr.clear },
          { name: 'Overcast days', type: 'line', color: C.ink2, data: pr.cloudy },
        ],
      }, true);
      drawProfile();
      registerRedraw(drawProfile);
    } else emptyChart('sun-profile');

    const w = j.walls;
    if (w.rows.length) {
      text('sun-walls-note', 'Bars show ' + w.unit + (w.rows.some(r => r.lo != null) ? '; lines are 90% intervals.' : '.'));
      const drawWalls = () => chartIn('sun-walls').setOption({
        animation: false, grid: { left: 52, right: 16, top: 30, bottom: 30 }, tooltip: { trigger: 'axis', confine: true, axisPointer: { type: 'shadow' } },
        xAxis: { type: 'category', data: w.rows.map(r => r.label + ' (' + r.compass + ')') },
        yAxis: { type: 'value', name: w.unit },
        series: [
          { name: 'Sun let in', type: 'bar', color: C.sun, barMaxWidth: 64, data: w.rows.map(r => r.value) },
          ...(w.rows.some(r => r.lo != null) ? [{ name: '90% range', type: 'custom', z: 5, data: w.rows.map((r, i) => [i, r.lo, r.hi]),
            tooltip: { valueFormatter: (v, i) => rangeText(w.rows[i].lo, w.rows[i].hi) },
            renderItem: (params, a) => { const x = a.coord([a.value(0), 0])[0], y0 = a.coord([0, a.value(1)])[1], y1 = a.coord([0, a.value(2)])[1];
              return { type: 'group', children: [{ type: 'line', shape: { x1: x, y1: y0, x2: x, y2: y1 }, style: { stroke: C.ink, lineWidth: 2 } }] }; } }] : []),
        ],
      }, true);
      drawWalls();
      registerRedraw(drawWalls);
    } else {
      emptyChart('sun-walls');
      document.getElementById('sun-walls-note').replaceWith(waiting(j.walls_reason || (s.ok ? 'the thermal model has no walls to report yet' : 'not enough data yet: ' + (s.refusal || 'the sun analysis has not run'))));
    }

    const o = j.overshoot_f;
    const os = document.getElementById('sun-overshoot');
    const side = v => num(Math.abs(v), 1) + '\u00A0°F ' + (v >= 0 ? 'above' : 'below');
    os.append(o && o.clear != null && o.cloudy != null
      ? h('p', {}, 'Between noon and 5 pm, with the heat off, the warmest reading was on average ', ...NT(num(Math.abs(o.clear), 1), '°F'), ' ' + (o.clear >= 0 ? 'above' : 'below') + ' the heating setting on clear days (' + o.n_clear + ' days), and ' + side(o.cloudy) + ' on overcast days (' + o.n_cloudy + ' days).')
      : waiting('Not enough data yet: ' + (p.ok ? 'no idle afternoon hours on the paired days.' : 'there are no sunny and cloudy pairs to compare.')));
  }

  // ---- Humidity ------------------------------------------------------------------------------------
  async function pageHumidity() {
    const j = await api('/api/humidity');
    const ax = j.air_exchange;
    const answer = document.getElementById('hum-answer');
    const t = j.trend;
    if (!ax.ok) answer.replaceChildren(waiting(ax.message));
    else {
      const a = t.length > 1 ? t[0] : null, b = t.length > 1 ? t[t.length - 1] : null;
      answer.replaceChildren(h('p', {}, 'The air-exchange index is ', ...N(ax.values.index, 0), ', where 100 is the first window measured.'),
        h('p', { class: 'more' }, (range(ax.intervals.index, 0) ? '90% range ' + range(ax.intervals.index, 0) + ', ' : ''), gradeOf(ax), ', from ' + ax.n + ' days.'
          + (a && b ? ' It went from ' + num(a.value, 0) + ' in ' + a.date.slice(0, 7) + ' to ' + num(b.value, 0) + ' in ' + b.date.slice(0, 7) + (a.lo != null && b.lo != null && !(b.hi < a.lo || b.lo > a.hi) ? '; the ranges overlap, so not a clear change yet.' : '.') : '')));
    }
    const holder = document.getElementById('hum-trend');
    if (t.length) {
      holder.append(h('div', { id: 'hum-trend-chart', class: 'figure short', role: 'img', 'aria-label': 'Monthly air-exchange index trend with 90% confidence band' }));
      const drawHumTrend = () => chartIn('hum-trend-chart').setOption({
        animation: false, tooltip: { trigger: 'axis', confine: true }, grid: { left: 52, right: 16, top: 30, bottom: 30 },
        xAxis: { type: 'category', data: t.map(p => p.date) }, yAxis: { type: 'value', scale: true },
        series: [
          { name: 'low', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false }, data: t.map(p => p.lo) },
          { name: '90% range', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { valueFormatter: (v, i) => rangeText(t[i].lo, t[i].hi) }, areaStyle: { color: rgba(C.action, 0.15) }, data: t.map(p => p.lo != null && p.hi != null ? p.hi - p.lo : null) },
          { name: 'Air-exchange index', type: 'line', color: C.action, data: t.map(p => p.value) },
        ],
      }, true);
      drawHumTrend();
      registerRedraw(drawHumTrend);
    }

    const sc = j.scatter;
    text('hum-scatter-note', sc.dT.length ? 'Each dot is one cold heating day: indoor minus outdoor moisture (g/kg) against the indoor-outdoor temperature difference.' : '');
    if (sc.dT.length) {
      const drawHumScatter = () => chartIn('hum-scatter').setOption({
        animation: false, grid: { left: 52, right: 16, top: 36, bottom: 44 },
        tooltip: { trigger: 'item', confine: true, formatter: p => p.data && fin(p.data[0]) && fin(p.data[1]) ? esc(p.data[2]) + '<br>' + p.data[0].toFixed(1) + '\u00A0°F, ' + p.data[1].toFixed(2) + '\u00A0g/kg' : '' },
        xAxis: { type: 'value', name: 'indoor − outdoor °F', scale: true, nameLocation: 'middle', nameGap: 26 },
        yAxis: { type: 'value', name: 'moisture added, g/kg', scale: true },
        series: [{ type: 'scatter', name: 'Days', color: C.action, data: sc.dT.map((x, i) => [x, sc.dW[i] * 1000, sc.dates[i]]) }],
      }, true);
      drawHumScatter();
      registerRedraw(drawHumScatter);
    } else {
      emptyChart('hum-scatter');
      document.getElementById('hum-scatter-note').replaceWith(waiting('Not enough data yet: the air-exchange fit needs more cold heating days with indoor humidity readings.'));
    }

    const ms = j.moisture_summer;
    const cards = document.getElementById('hum-cards');
    const comfort = j.comfort || [];
    const last = comfort[0];
    add(cards, last ? h('div', { class: 'answer' }, h('p', {}, 'In the last ' + last.days + ' days the air was humid (above 60%) for ', ...N(last.mould_risk_h, 0, 'h'), ' and dry (below 25%) for ' + num(last.dry_h, 0) + '\u00A0h.')) : null);
    if (!ms.ok) cards.append(h('div', { class: 'details' }, h('h3', {}, 'Summer moisture'), waiting(ms.message)));
    else {
      const rows = [['indoor_w', 'Indoor moisture', 'g/kg', 1, 1000], ['outdoor_w', 'Outdoor moisture', 'g/kg', 1, 1000], ['high_rh_fraction', 'Cooling hours above 60% humidity', '%', 0, 100], ['indoor_rh_mean', 'Indoor humidity', '%', 0, 1]]
        .filter(([k]) => ms.values[k] != null).map(([k, label, unit, d, f]) => { const iv = ms.intervals[k]; return fieldRow(label, ms.values[k] * f, unit, d, iv && iv[0] * f, iv && iv[1] * f); });
      cards.append(h('div', { class: 'details' }, h('h3', {}, 'Summer moisture, ', gradeOf(ms), ', from ' + ms.n + ' days'), fieldTable(rows)));
    }
    const rows = comfort.map(c => h('tr', {}, h('td', {}, 'Last ' + c.days + ' days'), h('td', {}, num(c.mould_risk_h, 0) + '\u00A0h'),
      h('td', {}, num(c.dry_h, 0) + '\u00A0h'), h('td', {}, c.indoor_dew_point_mean == null ? 'no readings' : num(c.indoor_dew_point_mean, 1) + '\u00A0°F')));
    document.getElementById('hum-comfort').append(h('div', { class: 'scroll' }, h('table', { class: 'table' }, h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, ''), h('th', { scope: 'col' }, 'Humid (above 60%)'), h('th', { scope: 'col' }, 'Dry (below 25%)'), h('th', { scope: 'col' }, 'Mean indoor dew point'))), h('tbody', {}, rows))));
  }

  // ---- Hot and cold weather --------------------------------------------------------------------------
  function hotMarks(j) {
    const hot = j.hot, marks = [], phys = hot.physical, emp = hot.empirical, d = hot.day;
    if (phys.ok) marks.push({ temp: phys.values.limit_f, label: 'falls behind in heat', kind: 'hotlimit' });
    if (emp.ok) marks.push({ temp: emp.values.limit_f, label: phys.ok ? 'behind in heat, measured' : 'falls behind in heat', kind: phys.ok ? 'custom' : 'hotlimit' });
    // the rail replaces every default of a kind the page sets, so the design high goes with the design low
    if (hot.design_temp_f != null) marks.push({ temp: hot.design_temp_f, label: 'design high', kind: 'design' });
    if (d.ok && j.season === 'cooling') marks.push({ temp: d.high_f, label: d.day + '\'s high', kind: 'high' });
    return marks;
  }

  function renderDutyScatter(id, sc, baseColor) {
    const ch = chartIn(id);
    if (!ch || !sc.points.length) return;
    const xs = sc.points.map(p => p[0]), lo = Math.min(...xs), hi = Math.max(...xs);
    const pctPoints = sc.points.map(p => [p[0], +(p[1] * 100).toFixed(1)]);
    const series = [{
      name: 'Hours', type: 'scatter', symbolSize: 5, color: baseColor, itemStyle: { opacity: 0.72 },
      data: pctPoints,
      markLine: {
        silent: true,
        symbol: 'none',
        lineStyle: { type: 'dashed', color: C.ink2, width: 1.5 },
        label: { formatter: '100% Continuous', position: 'insideEndTop', color: C.ink2, fontSize: 11 },
        data: [{ yAxis: 100 }],
      },
    }];
    if (sc.line) {
      const seg = clippedDutyLine(lo, hi, sc.line.intercept, sc.line.slope);
      if (seg.length) {
        series.push({
          name: 'Busiest 10% of hours', type: 'line', showSymbol: false,
          color: C.ink, lineStyle: { width: 2, color: C.ink }, itemStyle: { color: C.ink },
          data: seg,
        });
      }
    }
    ch.setOption({
      animation: false,
      grid: { left: 54, right: 16, top: 38, bottom: 44 },
      tooltip: {
        trigger: 'item',
        confine: true,
        formatter: p => {
          if (!p.data || !fin(p.data[0]) || !fin(p.data[1])) return '';
          return p.data[0].toFixed(1) + '\u00A0°F · ' + Math.round(p.data[1]) + '% duty';
        },
      },
      visualMap: [thermalMap(0, 0)],
      xAxis: { type: 'value', name: 'outdoor °F', scale: true, nameLocation: 'middle', nameGap: 26 },
      yAxis: { type: 'value', name: 'duty (% of hour)', nameTextStyle: { align: 'left' }, min: 0, max: 100, axisLabel: { formatter: '{value}%' } },
      series,
    }, true);
  }

  function hotPart(hot) {
    const emp = hot.empirical, phys = hot.physical;
    const best = phys.ok ? ['thermal model', phys] : emp.ok ? ['measured hours', emp] : null;
    const answer = document.getElementById('hot-answer');
    if (best) {
      const r = best[1], iv = range(r.intervals.limit_f, 0);
      answer.replaceChildren(h('p', {}, 'Up to about ', ...N(r.values.limit_f, 0, '°F'), '. Hotter than that, the heat pump runs flat out and the house starts to warm.'),
        h('p', { class: 'more' }, 'From the ' + best[0] + (iv ? ', 90% range ' + iv + '\u00A0°F' : '') + ', ', gradeOf(r), '.'
          + (phys.ok && emp.ok ? ' The measured hours put it at ' + num(emp.values.limit_f, 0) + '\u00A0°F.' : '')));
    } else answer.replaceChildren(waiting((phys.message || emp.message).replace(/\.?$/, '.') + ' The limit is worked out every night from hot days of cooling, so it appears after the first hot spell.'));

    const rows = [];
    const lim = (label, r, key) => { if (r.ok && r.values[key] != null) { const iv = r.intervals[key]; rows.push(fieldRow(label, r.values[key], '°F', 0, iv && iv[0], iv && iv[1])); } };
    lim('Limit from the hours lived through (daytime cooling hours, resampled by day)', emp, 'limit_f');
    lim('Limit from the thermal model (sunny afternoon, daytime gains, usual setting)', phys, 'limit_f');
    lim('The same with no sun', phys, 'limit_nosun_f');
    if (hot.design_temp_f != null) rows.push(fieldRow('Design high: hotter than this for only 1% of hours in a typical year', hot.design_temp_f, '°F', 0));
    const cc = document.getElementById('hot-cards');
    if (rows.length) cc.append(fieldTable(rows));
    if (best && !emp.ok) cc.append(waiting('Measured limit: ' + emp.message));
    if (best && !phys.ok) cc.append(waiting('Thermal-model limit: ' + phys.message));
    if (hot.design_temp_f == null) cc.append(waiting('Design high: ' + (hot.design_note || 'no typical year yet')));

    const d = hot.day, box = document.getElementById('hot-day');
    text('hot-day-ask', 'Will the heat be a problem ' + d.day + '?');
    if (!d.ok) box.append(waiting(d.message));
    else {
      const verdict = hotVerdict(d.high_f, best ? best[1].values.limit_f : null);
      box.append(h('p', {}, verdict ? h('span', { class: verdict[0] }, verdict[1]) : null, verdict ? ' ' : null, d.day === 'today' ? 'The hottest still to come is ' : 'The forecast high is ', ...N(d.high_f, 0, '°F'), ' around ' + clock(Date.parse(d.at)) + '.'));
      box.append(d.hold_h != null ? h('p', { class: 'more' }, 'With the cooling off from the ' + num(d.setpoint_f, 0) + '\u00A0°F setting, the house would take about ' + num(d.hold_h, 1) + '\u00A0h to warm 10\u00A0°F at that temperature.')
        : d.message ? waiting('Hold time: ' + d.message) : h('p', { class: 'more' }, 'With the cooling off the house would not warm 10\u00A0°F within 72 hours at that temperature.'));
    }

    const sc = hot.scatter;
    text('hot-scatter-note', sc.points.length ? 'Each dot is one daytime hour of cooling (' + sc.points.length + ' shown): the percentage of the hour the heat pump ran, colored by the outdoor temperature. The line runs through the busiest 10% of hours' + (sc.line ? ' and reaches 100% at ' + num(sc.line.limit_f, 0) + '\u00A0°F.' : '.') : '');
    if (sc.points.length) {
      const drawHotSc = () => renderDutyScatter('hot-scatter', sc, C.action);
      drawHotSc();
      registerRedraw(drawHotSc);
    } else {
      emptyChart('hot-scatter');
      document.getElementById('hot-scatter-note').replaceWith(waiting('Not enough data yet: no daytime cooling hours above the balance point in the last 90 days.'));
    }

    const f = hot.forecast;
    const fa = document.getElementById('hot-forecast-answer');
    if (!f.ok) { fa.append(waiting(f.message)); emptyChart('hot-forecast'); return; }
    const worst = f.days.reduce((a, x) => (x.max_over_f || 0) > (a ? a.max_over_f || 0 : -1) ? x : a, null);
    const hottest = f.days.reduce((a, x) => !a || x.high_f > a.high_f ? x : a, null);
    if (worst && worst.max_over_f > 0.5) fa.append(h('p', {}, h('span', { class: 'status-caution' }, 'A shortfall is possible.'), ' On ' + day(worst.date) + ' the house may rise ', ...N(worst.max_over_f, 1, '°F'), ' above the setting.'));
    else fa.append(h('p', {}, h('span', { class: 'status-ok' }, 'No shortfall expected.'), hottest ? [' The hottest is ' + day(hottest.date) + ', up to ', ...N(hottest.high_f, 0, '°F'), '.'] : null));
    text('hot-forecast-note', 'Simulated with the thermal model under last week\'s setpoints for the same hours. A shortfall right after the setting is lowered is normal catching up and is not counted.');
    const pts = key => f.rows.map(r => [wall(r.ts), r[key]]);
    const drawHotFc = () => chartIn('hot-forecast').setOption({
      animation: false, useUTC: true, legend: { type: 'plain', top: 0, left: 0, right: 0, itemWidth: 14, itemGap: 10, textStyle: { fontSize: 11 } }, tooltip: { trigger: 'axis', confine: true }, grid: { left: 52, right: 52, top: gridTop(62, 84), bottom: 30 },
      visualMap: [thermalMap(0, 1)],
      xAxis: { type: 'time' },
      yAxis: [{ type: 'value', name: '°F', scale: true }, { type: 'value', name: 'min per hour', min: 0, max: 60, splitLine: { show: false } }],
      series: [
        { name: 'Outside', type: 'line', showSymbol: false, color: C.warm, lineStyle: { width: 2 }, data: pts('temp') },
        { name: 'Indoor (simulated)', type: 'line', showSymbol: false, color: C.ink, lineStyle: { color: C.ink }, data: pts('sim_indoor_f') },
        { name: 'Setpoint', type: 'line', showSymbol: false, step: 'end', color: C.ink2, lineStyle: { type: 'dashed', width: 1.5, color: C.ink2 }, data: pts('setpoint_f') },
        { name: 'Expected runtime', type: 'bar', yAxisIndex: 1, color: rgba(C.action, 0.35), data: pts('expected_min') },
      ],
    }, true);
    drawHotFc();
    registerRedraw(drawHotFc);
    const rows2 = f.days.map(x => h('tr', {}, h('td', {}, day(x.date)), h('td', {}, num(x.low_f, 0) + ' to ' + num(x.high_f, 0) + '\u00A0°F'),
      h('td', {}, x.expected_min == null ? '–' : duration(x.expected_min)), h('td', {}, duration(x.sim_min)),
      h('td', {}, x.max_over_f > 0.5 ? num(x.max_over_f, 1) + '\u00A0°F' : 'none')));
    document.getElementById('hot-days').append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, ...['Day', 'Outside', 'Expected runtime', 'Model runtime', 'Worst above the setting'].map(c => h('th', { scope: 'col' }, c)))),
      h('tbody', {}, rows2))));
  }

  async function pageCold() {
    const j = await api('/api/cold');
    const emp = j.empirical, phys = j.physical;
    const best = phys.ok ? ['thermal model', phys] : emp.ok ? ['measured hours', emp] : null;
    const answer = document.getElementById('cold-answer');
    if (best) {
      const r = best[1], iv = range(r.intervals.limit_f, 0);
      const isCont = (r.limit_kind || (r.details || {}).limit_kind) === 'continuous_run';
      answer.replaceChildren(h('p', {}, isCont ? 'Runs continuously below about ' : 'Down to about ', ...N(r.values.limit_f, 0, '°F'), isCont ? '. On a variable-speed heat pump this is normal operation, not necessarily falling behind.' : '. Colder than that, the heat pump runs flat out and the house starts to cool.'),
        h('p', { class: 'more' }, 'From the ' + best[0] + (iv ? ', 90% range ' + iv + '\u00A0°F' : '') + ', ', gradeOf(r), '.'
          + (phys.ok && emp.ok ? ' The measured hours put it at ' + num(emp.values.limit_f, 0) + '\u00A0°F.' : '')));
    } else answer.replaceChildren(waiting((phys.message || emp.message).replace(/\.?$/, '.') + ' The limit is worked out every night from heating hours in cold weather, so it appears after the first cold spell.'));
    const t = j.tonight;
    const marks = [];
    if (phys.ok) marks.push({ temp: phys.values.limit_f, label: 'heat pump falls behind', kind: 'coldlimit' });
    if (emp.ok) {
      const empLbl = (emp.limit_kind || (emp.details || {}).limit_kind) === 'continuous_run' ? 'steady run below' : 'heat pump falls behind';
      marks.push(phys.ok ? { temp: emp.values.limit_f, label: 'falls behind, measured', kind: 'custom' } : { temp: emp.values.limit_f, label: empLbl, kind: 'coldlimit' });
    }
    if (j.design_temp_f != null) marks.push({ temp: j.design_temp_f, label: 'design low', kind: 'design' });
    if (t.ok) marks.push({ temp: t.low_f, label: 'tonight\'s low', kind: 'low' });
    rail(marks.concat(j.hot ? hotMarks(j) : []));   // an app not restarted since an update sends no hot half
    if (j.season === 'cooling') document.getElementById('cold-part').before(document.getElementById('hot-part'));
    if (j.hot) hotPart(j.hot);
    else document.getElementById('hot-part').hidden = true;

    const rows = [];
    const lim = (label, r, key) => { if (r.ok && r.values[key] != null) { const iv = r.intervals[key]; rows.push(fieldRow(label, r.values[key], '°F', 0, iv && iv[0], iv && iv[1])); } };
    lim('Limit from the hours lived through (sun-free heating hours, resampled by day)', emp, 'limit_f');
    lim('Limit from the thermal model (no sun, night-time gains, usual setting)', phys, 'limit_f');
    lim('The same with a 10 mph wind', phys, 'limit_wind10_f');
    if (j.design_temp_f != null) rows.push(fieldRow('Design low: colder than this for only 1% of hours in a typical year', j.design_temp_f, '°F', 0));
    const cc = document.getElementById('cold-cards');
    if (rows.length) cc.append(fieldTable(rows));
    if (best && !emp.ok) cc.append(waiting('Measured limit: ' + emp.message));
    if (best && !phys.ok) cc.append(waiting('Thermal-model limit: ' + phys.message));
    if (j.design_temp_f == null) cc.append(waiting('Design low: ' + (j.design_note || 'no typical year yet')));

    const box = document.getElementById('cold-tonight');
    const climit = best ? best[1].values.limit_f : null;
    if (!t.ok) box.append(waiting(t.message));
    else {
      const verdict = climit == null ? null : t.low_f <= climit ? ['status-problem', 'Yes, it may be.'] : t.low_f <= climit + 5 ? ['status-caution', 'Possibly.'] : ['status-ok', 'No.'];
      box.append(h('p', {}, verdict ? h('span', { class: verdict[0] }, verdict[1]) : null, verdict ? ' ' : null, 'The forecast low is ', ...N(t.low_f, 0, '°F'), ' around ' + clock(Date.parse(t.at)) + '.'));
      box.append(t.hold_h != null ? h('p', { class: 'more' }, 'With the heat off from the ' + num(t.setpoint_f, 0) + '\u00A0°F setting, the house would take about ' + num(t.hold_h, 1) + '\u00A0h to fall 10\u00A0°F at that temperature.')
        : t.message ? waiting('Hold time: ' + t.message) : h('p', { class: 'more' }, 'With the heat off the house would not fall 10\u00A0°F within 72 hours at that temperature.'));
    }

    const sc = j.scatter;
    text('cold-scatter-note', sc.points.length ? 'Each dot is one sun-free hour of heating (' + sc.points.length + ' shown): the percentage of the hour the heat pump ran, colored by the outdoor temperature. The line runs through the busiest 10% of hours' + (sc.line ? ' and reaches 100% (continuous running) at ' + num(sc.line.limit_f, 0) + '\u00A0°F.' : '.') : '');
    if (sc.points.length) {
      const drawColdSc = () => renderDutyScatter('cold-scatter', sc, C.warm);
      drawColdSc();
      registerRedraw(drawColdSc);
    } else {
      emptyChart('cold-scatter');
      document.getElementById('cold-scatter-note').replaceWith(waiting('Not enough data yet: no sun-free heating hours below the balance point in the last 90 days.'));
    }

    const f = j.forecast;
    const fa = document.getElementById('cold-forecast-answer');
    if (!f.ok) { fa.append(waiting(f.message)); emptyChart('cold-forecast'); return; }
    const worst = f.days.reduce((a, d) => (d.max_deficit_f || 0) > (a ? a.max_deficit_f || 0 : -1) ? d : a, null);
    const coldest = f.days.reduce((a, d) => !a || d.low_f < a.low_f ? d : a, null);
    if (worst && worst.max_deficit_f > 0.5) fa.append(h('p', {}, h('span', { class: 'status-caution' }, 'A shortfall is possible.'), ' On ' + day(worst.date) + ' the house may fall ', ...N(worst.max_deficit_f, 1, '°F'), ' below the setting.'));
    else fa.append(h('p', {}, h('span', { class: 'status-ok' }, 'No shortfall expected.'), coldest ? [' The coldest is ' + day(coldest.date) + ', down to ', ...N(coldest.low_f, 0, '°F'), '.'] : null));
    text('cold-forecast-note', 'Simulated with the thermal model under last week\'s setpoints for the same hours. A shortfall right after a setpoint rise is a normal recovery and is not counted.');
    const pts = key => f.rows.map(r => [wall(r.ts), r[key]]);
    const drawColdFc = () => chartIn('cold-forecast').setOption({
      animation: false, useUTC: true, legend: { type: 'plain', top: 0, left: 0, right: 0, itemGap: 10 }, tooltip: { trigger: 'axis', confine: true }, grid: { left: 52, right: 52, top: gridTop(62, 84), bottom: 30 },
      visualMap: [thermalMap(0, 1)],
      xAxis: { type: 'time' },
      yAxis: [{ type: 'value', name: '°F', scale: true }, { type: 'value', name: 'min per hour', min: 0, max: 60, splitLine: { show: false } }],
      series: [
        { name: 'Outside', type: 'line', showSymbol: false, color: C.warm, lineStyle: { width: 2 }, data: pts('temp') },
        { name: 'Indoor (simulated)', type: 'line', showSymbol: false, color: C.ink, lineStyle: { color: C.ink }, data: pts('sim_indoor_f') },
        { name: 'Setpoint', type: 'line', showSymbol: false, step: 'end', color: C.ink2, lineStyle: { type: 'dashed', width: 1.5, color: C.ink2 }, data: pts('setpoint_f') },
        { name: 'Expected runtime', type: 'bar', yAxisIndex: 1, color: rgba(C.action, 0.35), data: pts('expected_min') },
      ],
    }, true);
    drawColdFc();
    registerRedraw(drawColdFc);
    const rows2 = f.days.map(d => h('tr', {}, h('td', {}, day(d.date)), h('td', {}, num(d.low_f, 0) + ' to ' + num(d.high_f, 0) + '\u00A0°F'),
      h('td', {}, d.expected_min == null ? '–' : duration(d.expected_min)), h('td', {}, duration(d.sim_min)),
      h('td', {}, d.max_deficit_f > 0.5 ? num(d.max_deficit_f, 1) + '\u00A0°F' : 'none')));
    document.getElementById('cold-days').append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, ...['Day', 'Outside', 'Expected runtime', 'Model runtime', 'Worst shortfall'].map(c => h('th', { scope: 'col' }, c)))),
      h('tbody', {}, rows2))));
  }

  // header connection status pill on every page
  function setOfflinePill() {
    const pill = document.getElementById('nav-status');
    const txt = document.getElementById('nav-status-text');
    if (!pill || !txt) return;
    pill.className = 'status-pill is-problem';
    txt.textContent = 'Offline';
    pill.hidden = false;
  }
  function applyStatusPill(s) {
    const pill = document.getElementById('nav-status');
    const txt = document.getElementById('nav-status-text');
    if (!pill || !txt || !s) return;
    let cls = '', label = '';
    if (s.live === false) { cls = 'is-files'; label = 'Files'; }
    else if (s.ongoing_outage) { cls = 'is-problem'; label = 'Offline'; }
    else if (s.connected === false) { cls = 'is-caution'; label = 'Polling'; }
    else if (s.silent_s != null) { cls = 'is-ok'; label = 'Live'; }
    else { pill.hidden = true; return; }
    pill.className = 'status-pill ' + cls;
    txt.textContent = label;
    pill.hidden = false;
  }
  let pillTimer = null;
  async function updateStatusPill() {
    try { applyStatusPill(await api('/api/status')); } catch (e) { setOfflinePill(); }
  }
  if (PAGE !== 'now') {
    const schedulePill = () => {
      clearTimeout(pillTimer);
      if (document.hidden) return;
      pillTimer = setTimeout(async () => { await updateStatusPill(); schedulePill(); }, 30000);
    };
    updateStatusPill().then(schedulePill);
    document.addEventListener('visibilitychange', () => { if (document.hidden) clearTimeout(pillTimer); else updateStatusPill().then(schedulePill); });
    window.addEventListener('pageshow', ev => { if (ev.persisted) updateStatusPill().then(schedulePill); });
    window.addEventListener('pagehide', () => clearTimeout(pillTimer));
  }

  // ---- Plain / Technical explanation toggle (persistently visible in header chrome) ---------------
  function applyExplainMode(mode) {
    const tech = mode === 'tech';
    if (tech) document.documentElement.dataset.explain = 'tech';
    else delete document.documentElement.dataset.explain;
    document.querySelectorAll('[data-explain-set]').forEach(btn => {
      btn.setAttribute('aria-pressed', String(btn.dataset.explainSet === (tech ? 'tech' : 'plain')));
    });
  }
  let savedExplain = 'plain';
  try { if (localStorage.getItem('hvac-explain-mode') === 'tech') savedExplain = 'tech'; } catch (e) {}
  applyExplainMode(savedExplain);
  document.addEventListener('click', ev => {
    const btn = ev.target.closest('[data-explain-set]');
    if (!btn) return;
    const mode = btn.dataset.explainSet === 'tech' ? 'tech' : 'plain';
    try { localStorage.setItem('hvac-explain-mode', mode); } catch (e) { /* storage disabled */ }
    applyExplainMode(mode);
  });

  const pages = { performance: pagePerformance, humidity: pageHumidity, now: pageNow, timeline: pageTimeline, days: pageDays, log: pageLog, health: pageHealth, settings: pageSettings };
  pages.sun = pageSun;
  pages.cold = pageCold;
  if (pages[PAGE]) {
    Promise.resolve(pages[PAGE]()).catch(err => showBanner({ level: 'error', text: 'This page failed to load: ' + err.message + '. Reload the page; if it keeps failing, the details are in the HVAC Insight log.' }));
  }
})();
