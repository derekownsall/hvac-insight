/* Setbacks page. Text goes in with textContent only. */
'use strict';
(function () {
  const TZ = document.body.dataset.tz || 'UTC';
  const stampFmt = new Intl.DateTimeFormat('en-US', { timeZone: TZ, month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const ok = v => typeof v === 'number' && isFinite(v);
  const num = (v, d) => ok(v) ? v.toFixed(d).replace('-', '−') : '–';
  const span = (cls, text) => h('span', { class: cls }, text);
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const stamp = ms => ms == null ? '–' : stampFmt.format(ms);
  let names = {};   // preset number -> name, where the thermostat gives names
  const label = p => p === 'all' ? 'All presets' : (p === 'none' || names[p] === 'none' ? 'No preset' : names[p] ? cap(names[p].replace(/_/g, ' ')) : 'Preset ' + p);
  const bandLabel = b => b === 'all' ? 'all temperatures' : b + '\u00A0°F';
  // the words and element ids that differ between heating and cooling setbacks
  const MODES = {
    heat: { word: 'heating', step: 'drop of the heating setpoint', suffix: '' },
    cool: { word: 'cooling', step: 'rise of the cooling setpoint', suffix: '-cool' },
  };

  function cell(c, n) {
    if (!c) return h('td', {}, '–');
    if (!c.ok) return h('td', { class: 'l cell-refusal' }, cap(c.refusal || 'not enough data yet'));   // the reason itself: a phone has no hover
    const iv = c.lo != null && c.hi != null ? h('span', { class: 'range' }, ' ' + num(c.lo, 1) + ' to ' + num(c.hi, 1)) : null;
    return h('td', {}, num(c.pct, 1) + '%', iv, h('span', { class: 'range' }, ' n = ' + n));
  }

  // a range that is all below zero is a saving; one that straddles zero is not clearly one
  const saves = c => c && c.ok && ok(c.pct) && c.hi != null && c.hi < 0;

  function answer(j, mode) {
    const all = j.table.find(t => t.preset === 'all' && t.band === 'all') || {};
    const m = all.measured, s = all.simulated;
    const main = (m && m.ok && ok(m.pct)) ? ['measured', m] : (s && s.ok && ok(s.pct)) ? ['simulated', s] : null;
    if (!main) {
      const why = j.measured.message || j.simulated.message || 'not enough data yet: no setbacks have been analyzed';
      return [h('p', { class: 'waiting' }, cap(why) + '. The answer appears once enough setback days and ordinary days have been recorded; the nightly run checks again.')];
    }
    const [how, c] = main;
    const less = c.pct <= 0;
    const range = c.lo != null && c.hi != null ? ' (' + num(-c.hi, 0) + '–' + num(-c.lo, 0) + '%)' : '';
    const other = how === 'measured' && s && s.ok && ok(s.pct) ? '; the thermal-model simulation says about ' + num(Math.abs(s.pct), 0) + '% ' + (s.pct <= 0 ? 'less' : 'more') : '';
    const out = [h('p', { class: 'answer' }, less ? 'Yes: setbacks ' : 'No: setbacks ', how === 'measured' ? 'used about ' : 'are expected to use about ',
      span('num', num(Math.abs(c.pct), 0)), span('unit', '%'), (less ? ' less' : ' more') + ' ' + MODES[mode].word + ' runtime on the days they ran' + (less ? range : '') + other + '.')];
    if (!saves(c)) out.push(h('p', { class: 'status-caution' }, 'The range includes no saving at all, so this is not clearly different from zero yet.'));
    return out;
  }

  function status(title, r, unit) {
    return h('p', {}, h('b', {}, title + ': '), r.ok ? 'fitted on ' + r.n + ' ' + unit + '.' : h('span', { class: 'waiting' }, cap(r.message || 'not enough data yet') + '.'));
  }

  function advice(rows, mode) {
    const lines = [];
    for (const t of rows) {
      const s = t.simulated;
      if (t.preset !== 'all' || t.band === 'all' || !s || !s.ok) continue;
      const at = 'At ' + bandLabel(t.band) + (mode === 'cool' ? ' outside' : '');
      const what = mode === 'cool' ? ' raising the cooling setpoint' : ' a setback';
      if (s.hi != null && s.hi < 0) lines.push(at + what + ' is expected to save about ' + num(-s.pct, 0) + '% of ' + MODES[mode].word + ' runtime on those days.');
      else lines.push(at + ' the simulated saving is not clearly different from zero.');
    }
    return lines;
  }

  // one mode's answer, advice and table; "other" is whether the other mode has something to show
  function show(j, mode, seen, other) {
    const m = MODES[mode];
    const id = base => document.getElementById(base + m.suffix);
    const adv = id('sb-advice');
    // nothing at all for this mode (most homes in the off season): one line, no table. Heating alone keeps its full message.
    if (!seen && (mode === 'cool' || other)) {
      id('sb-answer').replaceChildren(h('p', { class: 'waiting' }, 'No ' + m.word + ' setbacks to report: no ' + m.step + ' of 2\u00A0°F or more lasting an hour has been recorded in the last 120 days.'));
      adv.hidden = true;
      document.getElementById('sb-table' + m.suffix + '-section').hidden = true;
      return;
    }
    id('sb-answer').replaceChildren(...answer(j, mode));
    const sameRefusal = !j.measured.ok && !j.simulated.ok && j.measured.message === j.simulated.message;   // already said in the answer
    if (!sameRefusal) id('sb-status').replaceChildren(status('Measured', j.measured, m.word + ' days'), status('Simulated', j.simulated, 'setback events'));

    adv.replaceChildren(...advice(j.table, mode).map(l => h('li', {}, l)));
    adv.hidden = !adv.children.length;

    const tbl = id('sb-table');
    tbl.replaceChildren();
    if (!j.table.length) {
      tbl.append(h('p', { class: 'waiting' }, 'No rows yet: the table fills in once setbacks have been recorded and analyzed.'));
    } else {
      tbl.append(h('div', { class: 'table-scroll' }, h('table', { class: 'table' },
        h('caption', {}, 'Change in ' + m.word + ' runtime on setback days (90% range and number of days or events)'),
        h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Preset'), h('th', { scope: 'col' }, 'Outdoor mean'), h('th', { scope: 'col' }, 'Measured'), h('th', { scope: 'col' }, 'Simulated'))),
        h('tbody', {}, j.table.map(t => h('tr', {}, h('th', { scope: 'row' }, label(t.preset)), h('td', { class: 'l' }, bandLabel(t.band)),
          cell(t.measured, t.measured ? t.measured.n_setback + ' setback / ' + t.measured.n_other + ' other days' : ''),
          cell(t.simulated, t.simulated ? t.simulated.n + ' events' : '')))))));
    }
  }

  async function main() {
    const r = await fetch('/api/setbacks');
    if (r.status === 401) { location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search)); return; }
    if (!r.ok) throw new Error('the setback results could not be read (HTTP ' + r.status + ')');
    const j = await r.json();
    names = j.preset_names || {};
    show(j, 'heat', j.seen.heat, j.seen.cool);
    show(j.cooling, 'cool', j.seen.cool, j.seen.heat);

    const ev = document.getElementById('sb-events');
    ev.replaceChildren();
    if (!j.events.length) {
      ev.append(h('p', { class: 'waiting' }, 'None yet: no heating setpoint drop or cooling setpoint rise of 2\u00A0°F or more lasting an hour has been recorded in the last 120 days. Setbacks show here the day after one happens.'));
    } else {
      ev.append(h('div', { class: 'table-scroll' }, h('table', { class: 'table' },
        h('caption', {}, 'The most recent setbacks, newest first'),
        h('thead', {}, h('tr', {}, ['Start', 'End', 'Hours', 'For', 'From °F', 'To °F', 'Preset', 'Back at setpoint after', 'Recovery °F/h'].map(x => h('th', { scope: 'col' }, x)))),
        h('tbody', {}, j.events.map(e => h('tr', {}, h('th', { scope: 'row' }, stamp(e.start)), h('td', {}, stamp(e.end)), h('td', {}, num(e.hours, 1)),
          h('td', { class: 'l' }, cap(MODES[e.mode].word)), h('td', {}, num(e.from_sp, 0)), h('td', {}, num(e.to_sp, 0)), h('td', { class: 'l' }, label(e.preset)),
          h('td', {}, e.recovery_min == null ? 'not seen' : Math.round(e.recovery_min) + '\u00A0min'),
          h('td', {}, num(e.recovery_rate_f_per_h, 1))))))));
    }
  }
  main().catch(err => {
    document.getElementById('sb-answer').replaceChildren(h('p', { class: 'status-problem' }, 'This page could not load: ' + err.message + '. Reload the page to try again.'));
    document.getElementById('sb-answer-cool').replaceChildren();
  });
})();
