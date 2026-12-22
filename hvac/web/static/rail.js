/* The temperature rail: a permanent outdoor-temperature scale (°F) along the left edge of every page (a
   horizontal strip under the header on phones), painted in the thermal-camera ("ironbow") scale. Pages pin
   their answers on it:

     window.Rail.set([{ temp: 46, label: 'now outside', kind: 'now' }, ...], { animate: true })

   kinds: now, balance, coldlimit, design, low, hotlimit, high, custom. `approx: true` draws a marker as approximate (an early
   estimate: dashed pin, lighter label, a ≈ before the number). A page's markers replace the default marker of the
   same kind (custom markers are always added); the defaults (now outside, heating starts, cold limit,
   design low, tonight's low) come from /api/rail, so a page that never calls Rail.set still shows them.
   Markers without a finite temperature are not drawn. `animate` slides the "now" marker in from the cold
   end once (skipped under prefers-reduced-motion). Loaded in <head>, so Rail.set works from any script.
   Also exposes window.Thermal: the colour of a temperature on the same scale, for charts. */
'use strict';
try { if (localStorage.getItem('hvac-explain-mode') === 'tech') document.documentElement.dataset.explain = 'tech'; } catch (e) {}
(function () {
  // cold -> warm -> hot, one stop every 20 °F; above 75 °F it turns rose and crimson so hot days can be told apart
  const STOPS = ['#1B1446', '#7A1F7E', '#D9412B', '#F6A21E', '#FDF1B0', '#E0607A', '#7A0C2E'];
  const SCALE_LO = -5, SCALE_HI = 115;                                         // where the colours sit (fixed)
  const AXIS_HI = 75;                                                          // the rail's top until a marker is hotter
  const KINDS = ['now', 'balance', 'coldlimit', 'design', 'low', 'hotlimit', 'high', 'custom'];

  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  function color(t) {
    const f = Math.min(1, Math.max(0, (t - SCALE_LO) / (SCALE_HI - SCALE_LO))) * (STOPS.length - 1);
    const i = Math.min(STOPS.length - 2, Math.floor(f)), u = f - i;
    const a = rgb(STOPS[i]), b = rgb(STOPS[i + 1]);
    return '#' + a.map((x, k) => Math.round(x + (b[k] - x) * u).toString(16).padStart(2, '0')).join('');
  }
  window.Thermal = { stops: STOPS.slice(), lo: SCALE_LO, hi: SCALE_HI, color };

  let defaults = [], page = null, animateNow = false, animated = false, root = null;

  const finite = m => m && typeof m.temp === 'number' && isFinite(m.temp);
  function shown() {
    const mine = (page || []).filter(finite);
    const taken = new Set(mine.filter(m => m.kind !== 'custom').map(m => m.kind));
    return defaults.filter(finite).filter(m => !taken.has(m.kind)).concat(mine)
      .map(m => ({ temp: m.temp, label: String(m.label || ''), kind: KINDS.includes(m.kind) ? m.kind : 'custom', approx: !!m.approx }));
  }

  function range(marks) {
    let lo = SCALE_LO, hi = AXIS_HI;
    for (const m of marks) { lo = Math.min(lo, m.temp - 5); hi = Math.max(hi, m.temp + 5); }
    return [Math.floor(lo / 5) * 5, Math.ceil(hi / 5) * 5];
  }

  const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
  const deg = t => (Math.round(t * 10) / 10).toString().replace('-', '−') + '°';
  const horizontal = () => window.matchMedia('(max-width: 760px)').matches;
  const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Push label boxes apart along the axis so none overlap, keeping them inside [0, len].
  function spread(items, len, gap) {
    items.sort((a, b) => a.want - b.want);
    for (let i = 0; i < items.length; i++) {
      const prev = items[i - 1];
      items[i].at = Math.max(items[i].want - items[i].size / 2, prev ? prev.at + prev.size + gap : 0);
    }
    for (let i = items.length - 1; i >= 0; i--) {
      const next = items[i + 1];
      items[i].at = Math.min(items[i].at, (next ? next.at - gap : len) - items[i].size);
    }
    for (const it of items) it.at = Math.max(0, it.at);
  }

  function render() {
    if (!root) return;
    const flat = horizontal();
    const marks = shown().filter(m => !(flat && m.kind === 'design'));   // a phone shows today's numbers
    const [lo, hi] = range(marks);
    root.classList.toggle('rail-flat', flat);
    const scale = root.querySelector('.rail-scale') || root.appendChild(el('div', 'rail-scale'));
    scale.setAttribute('aria-hidden', 'true');
    scale.replaceChildren();
    if (!flat) scale.style.height = '';
    const bar = el('div', 'rail-bar');
    const steps = 8;
    const stops = Array.from({ length: steps + 1 }, (_, i) => color(lo + (hi - lo) * i / steps) + ' ' + (100 * i / steps).toFixed(1) + '%');
    bar.style.background = 'linear-gradient(' + (flat ? 'to right' : 'to top') + ', ' + stops.join(', ') + ')';
    scale.append(bar);
    const len = flat ? scale.clientWidth : scale.clientHeight;
    if (!len) return;
    const pos = t => (t - lo) / (hi - lo) * len;             // distance from the cold end
    const along = (node, d) => { if (flat) node.style.left = d + 'px'; else node.style.bottom = d + 'px'; };

    // markers: on phones (flat) render crisp tick pins on the bar + a clean wrapped pill-chip strip underneath (zero text overlap!)
    const chips = root.querySelector('.rail-chips');
    if (flat) {
      const sorted = marks.slice().sort((a, b) => a.temp - b.temp);
      for (const m of sorted) {
        const pin = el('div', 'rail-pin kind-' + m.kind + (m.approx ? ' approx' : ''));
        along(pin, pos(m.temp));
        scale.append(pin);
        if (m.kind === 'now' && animateNow && !animated) {
          animated = true;
          if (!reduced()) {
            pin.style.transition = 'none';
            pin.style.transform = 'translateX(' + (-pos(m.temp)) + 'px)';
            void scale.offsetWidth;
            pin.style.transition = 'transform 900ms cubic-bezier(.2,.7,.2,1)';
            pin.style.transform = '';
          }
        }
      }
      scale.style.height = '14px';
      const chipWrap = chips || root.appendChild(el('div', 'rail-chips'));
      chipWrap.setAttribute('aria-hidden', 'true');
      chipWrap.replaceChildren(...sorted.map(m => {
        const chip = el('span', 'rail-chip kind-' + m.kind + (m.approx ? ' approx' : ''));
        const dot = el('i', 'rail-dot');
        dot.style.background = m.kind === 'now' ? 'var(--action)' : color(m.temp);
        const shortLbl = m.label
          .replace(/^now outside$/i, 'now')
          .replace(/^today's high$/i, 'high')
          .replace(/^tomorrow's high$/i, 'tmrw high')
          .replace(/^tonight's low$/i, 'low')
          .replace(/^heating starts$/i, 'heat')
          .replace(/^heating starts \(early\)$/i, 'heat (early)')
          .replace(/^steady run below$/i, 'steady')
          .replace(/^heat pump falls behind$/i, 'limit');
        chip.append(dot, el('b', null, (m.approx ? '≈' : '') + deg(m.temp)), ' ', el('span', null, shortLbl));
        return chip;
      }));
      // screen reader list
      let list = root.querySelector('.rail-list');
      if (!list) { list = root.appendChild(el('ul', 'sr-only rail-list')); }
      list.replaceChildren(...sorted.slice().reverse().map(m => el('li', null, m.label + ': ' + (m.approx ? 'about ' : '') + deg(m.temp) + 'F')));
      return;
    }
    if (chips) chips.remove();

    const items = [];
    for (const m of marks) {
      const label = el('div', 'rail-label kind-' + m.kind + (m.approx ? ' approx' : ''));
      label.append(el('span', 'rail-temp', (m.approx ? '≈' : '') + deg(m.temp)), '', el('span', 'rail-text', m.label));
      scale.append(label);
      items.push({ m, label, want: pos(m.temp), size: label.offsetHeight });
    }
    spread(items, len, 4);

    for (const it of items) {
      const pin = el('div', 'rail-pin kind-' + it.m.kind + (it.m.approx ? ' approx' : ''));
      along(pin, it.want);
      scale.append(pin);
      it.label.style.bottom = it.at + 'px';
      const mid = it.at + it.size / 2;
      if (Math.abs(mid - it.want) > 2) {
        const lead = el('div', 'rail-lead');
        along(lead, Math.min(mid, it.want));
        lead.style.height = Math.abs(mid - it.want) + 'px';
        scale.append(lead);
      }
      if (it.m.kind === 'now' && animateNow && !animated) {
        animated = true;
        if (!reduced()) {
          const moving = [pin, it.label];
          for (const n of moving) { n.style.transition = 'none'; n.style.transform = 'translateY(' + it.want + 'px)'; }
          void scale.offsetWidth;
          for (const n of moving) { n.style.transition = 'transform 900ms cubic-bezier(.2,.7,.2,1)'; n.style.transform = ''; }
        }
      }
    }

    scale.style.height = '';

    // ticks every 10 °F (20 on a phone), hidden where a marker sits
    const every = 10;
    const busy = items.map(it => [Math.min(it.at, it.want) - 10, Math.max(it.at + it.size, it.want) + 10]);
    for (let t = Math.ceil(lo / every) * every; t <= hi && !flat; t += every) {
      const d = pos(t);
      const tick = el('div', 'rail-tick', deg(t));
      along(tick, d);
      if (busy.some(([a, b]) => d >= a && d <= b) && !flat) tick.classList.add('rail-tick-muted');
      scale.prepend(tick);
    }

    // the same information for screen readers
    let list = root.querySelector('.rail-list');
    if (!list) { list = root.appendChild(el('ul', 'sr-only rail-list')); }
    list.replaceChildren(...items.slice().sort((a, b) => b.want - a.want).map(it => el('li', null, it.m.label + ': ' + (it.m.approx ? 'about ' : '') + deg(it.m.temp) + 'F')));
  }

  let queued = false;
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; render(); });
  }

  window.Rail = {
    /** Pin this page's markers; same-kind defaults step aside. opts.animate slides the "now" marker in once. */
    set(markers, opts) {
      page = Array.isArray(markers) ? markers.slice() : [];
      if (opts && opts.animate) animateNow = true;
      schedule();
    },
    /** The markers currently drawn. */
    markers: shown,
    defaults(markers) { defaults = Array.isArray(markers) ? markers.slice() : []; schedule(); },
  };

  function start() {
    root = document.getElementById('rail');
    if (!root) return;
    const head = document.querySelector('header.top');
    const sizeHead = () => document.documentElement.style.setProperty('--head-h', (head ? head.offsetHeight : 0) + 'px');
    sizeHead();
    window.addEventListener('resize', () => { sizeHead(); schedule(); });
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(schedule);
    schedule();
    fetch('/api/rail').then(r => r.ok ? r.json() : null).then(j => { if (j && Array.isArray(j.markers)) window.Rail.defaults(j.markers); }).catch(() => {});
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
