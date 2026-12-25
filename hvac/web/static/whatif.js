/* What-if planner page. Text goes in with textContent only. */
'use strict';
(function () {
  const Core = window.HVACCore || {};
  const JOB_KEY = 'hvac_whatif_job';
  const JOB_MAX_AGE_MS = 30 * 60 * 1000;
  const EST_SECONDS = 60;
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v === true ? '' : v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const toast = (msg, kind) => { if (Core.toast) Core.toast(msg, kind); };
  const ok = v => typeof v === 'number' && isFinite(v);
  const MINUS = '−';
  const num = (v, d) => ok(v) ? v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', MINUS) : '–';
  const pctText = v => (v > 0 ? '+' : '') + num(v, 0) + '%';
  const span = (cls, text) => h('span', { class: cls }, text);
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const PLAIN_NAMES = {
    k_ua: 'Heat loss through walls and roof',
    k_inf: 'Air leakage',
    a_n: 'Sun through north windows',
    a_e: 'Sun through east windows',
    a_s: 'Sun through south windows',
    a_w: 'Sun through west windows',
    a_roof: 'Sun on the roof',
    q0: 'Heat-pump capacity',
  };
  const SHORT = { k_ua: 'heat loss', k_inf: 'air leakage', a_n: 'north sun', a_e: 'east sun', a_s: 'south sun', a_w: 'west sun', a_roof: 'roof sun', q0: 'capacity', q1: 'capacity at cold' };
  const PRESET_LABELS = {
    attic_insulation: 'attic insulation', air_sealing: 'air sealing', window_film_south: 'south window film',
    new_windows: 'new windows', heat_pump_capacity_plus_10: 'a heat pump with 10% more capacity',
  };
  const sliders = {};
  let info = null;
  let running = false;

  function saveJob(jobId, started, changes) {
    try { sessionStorage.setItem(JOB_KEY, JSON.stringify({ job: jobId, started, changes })); } catch (e) { /* storage disabled */ }
  }
  function loadJob() {
    try {
      const raw = sessionStorage.getItem(JOB_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !parsed.job || (Date.now() - (parsed.started || 0)) > JOB_MAX_AGE_MS) {
        sessionStorage.removeItem(JOB_KEY);
        return null;
      }
      return parsed;
    } catch (e) { return null; }
  }
  function clearJob() {
    try { sessionStorage.removeItem(JOB_KEY); } catch (e) { /* ignore */ }
  }

  function paramLabel(k) {
    const plain = PLAIN_NAMES[k] || k.replace(/_/g, ' ');
    return [
      h('span', { class: 'g-plain' }, plain),
      h('span', { class: 'g-tech' }, plain + ' (' + k + ')'),
    ];
  }

  function setSliders(changes) {
    for (const [k, s] of Object.entries(sliders)) {
      const v = changes && changes[k] != null ? Math.round(changes[k] * 100) : 0;
      s.input.value = String(v);
      s.out.textContent = pctText(v);
    }
  }

  function currentChanges() {
    const out = {};
    for (const [k, s] of Object.entries(sliders)) {
      const v = Number(s.input.value);
      if (v !== 0) out[k] = v / 100;
    }
    return out;
  }

  function markPreset(name) {
    for (const b of document.querySelectorAll('#wi-presets button')) b.setAttribute('aria-pressed', b.dataset.preset === name ? 'true' : 'false');
  }

  // "heat loss −8%, air leakage −10%, window sun −30%"
  function describe(ch) {
    const c = Object.assign({}, ch);
    const sides = ['a_n', 'a_e', 'a_s', 'a_w'];
    const parts = [];
    delete c.q1;
    for (const [k, v] of Object.entries(c)) {
      if (!sides.includes(k)) parts.push((SHORT[k] || k) + ' ' + pctText(v * 100));
    }
    const sun = sides.filter(k => k in c);
    if (sun.length === 4 && sun.every(k => c[k] === c.a_n)) parts.push('window sun ' + pctText(c.a_n * 100));
    else for (const k of sun) parts.push((SHORT[k] || k) + ' ' + pctText(c[k] * 100));
    return parts.join(', ');
  }

  // preset values that have no slider (q1, a_roof, ...) ride along with the preset that set them
  let extra = {};

  function buildControls() {
    const pbox = document.getElementById('wi-presets');
    for (const [name, ch] of Object.entries(info.presets)) {
      const b = h('button', { type: 'button', class: 'btn preset', 'data-preset': name, 'aria-pressed': 'false' },
        'Try ' + (PRESET_LABELS[name] || name.replace(/_/g, ' ')), ' ', h('span', { class: 'preset-what' }, describe(ch)));
      b.addEventListener('click', () => {
        extra = {};
        for (const [k, v] of Object.entries(ch)) if (!(k in sliders)) extra[k] = v;
        setSliders(ch);
        markPreset(name);
        run();
      });
      pbox.append(b);
    }
    const sbox = document.getElementById('wi-sliders');
    const [lo, hi] = info.slider_range;
    for (const k of info.sliders) {
      const id = 'wi-s-' + k;
      const out = h('output', { for: id }, '0%');
      const input = h('input', { id, type: 'range', min: String(lo * 100), max: String(hi * 100), step: '1', value: '0' });
      input.addEventListener('input', () => { out.textContent = pctText(Number(input.value)); delete extra[k]; markPreset(null); });
      sliders[k] = { input, out };
      sbox.append(h('div', { class: 'wi-slider' }, h('label', { for: id }, ...paramLabel(k)), input, out));
    }
    document.getElementById('wi-heat-sp').value = String(Math.round(info.defaults.heat_sp));
    document.getElementById('wi-cool-sp').value = String(Math.round(info.defaults.cool_sp));
    document.getElementById('wi-run').addEventListener('click', run);
    document.getElementById('wi-reset').addEventListener('click', () => { extra = {}; setSliders(null); markPreset(null); });
  }

  function iv(r, key, d, unit) {
    const p = r.intervals && r.intervals[key];
    return p ? ' (range ' + num(p[0], d) + ' to ' + num(p[1], d) + (unit || '') + ')' : '';
  }

  // a percentage change said as "less"/"more" with its range in the same words: "7% less (6–7%)"
  function pctPhrase(r, key) {
    const v = r.values[key], p = r.intervals && r.intervals[key];
    const less = v <= 0;
    let range = '';
    if (p) {
      if ((p[0] <= 0 && p[1] <= 0) || (p[0] >= 0 && p[1] >= 0)) {
        const a = [Math.abs(p[0]), Math.abs(p[1])].sort((x, y) => x - y);
        range = ' (' + num(a[0], 0) + '–' + num(a[1], 0) + '%)';
      } else {
        range = ' (anywhere from ' + num(Math.abs(p[0]), 0) + '% less to ' + num(p[1], 0) + '% more)';
      }
    }
    return [span('num', num(Math.abs(v), 0)), span('unit', '%'), (less ? ' less' : ' more') + range];
  }

  function reason(r, key) {
    const d = r.details || {};
    return d[key + '_reason'] || ((key.startsWith('cooling') || key.startsWith('summer')) ? d.cooling_reason : d.heating_reason) || 'not available';
  }

  // one plain sentence per result; the key number is set large
  function sentences(r) {
    const v = r.values, d = r.details || {};
    const out = [];
    const hb = v.heating_hours_base, hn = v.heating_hours_new;
    if (ok(hb) && ok(hn)) {
      out.push(h('p', { class: 'answer' }, 'Heating would run about ', ...pctPhrase(r, 'heating_change_pct'),
        ': ' + num(hn, 0) + ' hours a year instead of ' + num(hb, 0) + '.'));
      if (window.Costs) out.push(window.Costs.line(hn - hb));
    } else {
      out.push(h('p', { class: 'waiting' }, 'No heating estimate: ' + reason(r, 'heating_hours_base') + '.'));
    }
    const cb = v.cooling_hours_base, cn = v.cooling_hours_new;
    if (ok(cb) && ok(cn)) {
      out.push(h('p', {}, 'Cooling would run about ', ...pctPhrase(r, 'cooling_change_pct'), ': ' + num(cn, 0) + ' hours a year instead of ' + num(cb, 0) + '.'));
      if (window.Costs) out.push(window.Costs.line(cn - cb, 'cool'));
    } else out.push(h('p', { class: 'waiting' }, 'No cooling estimate: ' + reason(r, 'cooling_hours_base') + '.'));
    const lb = v.cold_limit_base, ln = v.cold_limit_new;
    if (ok(lb) && ok(ln)) {
      const same = Math.abs(ln - lb) < 0.5;
      out.push(h('p', {}, same ? 'The heat pump would still keep up down to about ' + num(ln, 0) + '\u00A0°F.'
        : 'The heat pump would keep up down to ' + num(ln, 0) + '\u00A0°F instead of ' + num(lb, 0) + '\u00A0°F' + iv(r, 'cold_limit_new', 0, '\u00A0°F') + '.'));
    } else out.push(h('p', { class: 'waiting' }, 'No cold limit: ' + reason(r, 'cold_limit_base') + '.'));
    const tb = v.hold_time_base, tn = v.hold_time_new;
    const design = ok(d.design_temp_f) ? ' at ' + num(d.design_temp_f, 0) + '\u00A0°F outdoors' : ' on a design-low night';
    out.push(ok(tb) && ok(tn)
      ? h('p', {}, 'With the heat off' + design + ', the house would ' + (num(tn, 1) === num(tb, 1) ? 'still take about ' + num(tn, 1) + ' hours'
        : 'take ' + num(tn, 1) + ' hours instead of ' + num(tb, 1)) + ' to cool by 10\u00A0°F.')
      : h('p', { class: 'waiting' }, 'No hold time: ' + reason(r, 'hold_time_base') + '.'));
    const sb = v.summer_peak_runtime_base, sn = v.summer_peak_runtime_new;
    if (ok(sb) && ok(sn)) out.push(h('p', {}, 'On the busiest summer day it would ' + (num(sn, 1) === num(sb, 1) ? 'still run about ' + num(sn, 1) + ' hours.'
      : 'run ' + num(sn, 1) + ' hours instead of ' + num(sb, 1) + '.')));
    return out;
  }

  const ROWS = [
    ['Heating run hours a year', 'heating_hours_base', 'heating_hours_new', 'heating_change_pct', 0, 'h'],
    ['Cooling run hours a year', 'cooling_hours_base', 'cooling_hours_new', 'cooling_change_pct', 0, 'h'],
    ['Cold limit (the heat pump keeps up down to)', 'cold_limit_base', 'cold_limit_new', null, 1, '°F'],
    ['Hold time at the design temperature (10 °F drop, heat off)', 'hold_time_base', 'hold_time_new', null, 1, 'h'],
    ['Busiest summer day, run hours', 'summer_peak_runtime_base', 'summer_peak_runtime_new', null, 1, 'h'],
  ];

  function table(r) {
    const v = r.values;
    const cellIv = (key, d) => { const p = r.intervals && r.intervals[key]; return p ? h('span', { class: 'range' }, ' ' + num(p[0], d) + ' to ' + num(p[1], d)) : null; };
    const body = ROWS.map(([label, b, n, pct, d, unit]) => {
      const cells = v[b] == null
        ? [h('td', { colspan: '3', class: 'l' }, 'Not available (see above)')]
        : [h('td', {}, num(v[b], d) + '\u00A0' + unit, cellIv(b, d)),
           h('td', {}, num(v[n], d) + '\u00A0' + unit, cellIv(n, d)),
           h('td', {}, pct ? pctText(v[pct]) : (v[n] - v[b] > 0 ? '+' : '') + num(v[n] - v[b], d) + '\u00A0' + unit, pct ? cellIv(pct, 1) : null)];
      return h('tr', {}, h('th', { scope: 'row' }, label), cells);
    });
    return h('table', { class: 'table' }, h('caption', {}, 'The numbers behind the sentences (small figures are 95% ranges)'),
      h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Result'), h('th', { scope: 'col' }, 'As it is'), h('th', { scope: 'col' }, 'With the change'), h('th', { scope: 'col' }, 'Difference'))),
      h('tbody', {}, body));
  }

  function pinRail(r) {
    if (!(window.Rail && typeof window.Rail.set === 'function')) return;
    const v = (r && r.ok && r.values) || {}, d = (r && r.details) || {};
    const m = [];
    if (ok(v.cold_limit_base)) m.push({ temp: v.cold_limit_base, label: 'keeps up now ' + num(v.cold_limit_base, 0) + '°', kind: 'coldlimit' });
    if (ok(v.cold_limit_new) && !(ok(v.cold_limit_base) && Math.abs(v.cold_limit_new - v.cold_limit_base) < 0.5)) {
      m.push({ temp: v.cold_limit_new, label: 'with the change ' + num(v.cold_limit_new, 0) + '°', kind: 'custom' });
    }
    if (ok(d.design_temp_f)) m.push({ temp: d.design_temp_f, label: 'design low ' + num(d.design_temp_f, 1) + '°', kind: 'design' });
    try { window.Rail.set(m); } catch (e) { /* the rail is decoration; never let it break the page */ }
  }

  function show(r) {
    const box = document.getElementById('wi-results');
    const note = document.getElementById('wi-note');
    box.replaceChildren();
    note.replaceChildren();
    if (!r.ok) {
      box.append(h('p', { class: r.failed ? 'status-problem' : 'waiting' }, cap((r.failed ? 'the planner failed: ' : '') + (r.message || 'not enough data yet')) + '.'));
      pinRail(null);
      return;
    }
    box.append(...sentences(r), table(r));
    const d = r.details || {};
    note.append(h('p', {}, cap(d.note || 'These are estimates.')), ...(d.no_effect || []).map(t => h('p', {}, cap(t) + '.')));
    pinRail(r);
  }

  const sleep = ms => new Promise(res => setTimeout(res, ms));
  const redirectLogin = () => { location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search)); return new Promise(() => {}); };
  let seq = 0;
  let activeTick = null;

  function ensureBusyControls() {
    const busy = document.getElementById('wi-busy');
    if (!busy) return {};
    let bar = document.getElementById('wi-busy-bar');
    let fill = document.getElementById('wi-busy-fill');
    let cancelBtn = document.getElementById('wi-busy-cancel');
    if (!cancelBtn) {
      cancelBtn = h('button', { type: 'button', id: 'wi-busy-cancel', class: 'btn small' }, 'Cancel');
      cancelBtn.style.marginLeft = '10px';
      cancelBtn.addEventListener('click', () => {
        seq += 1;
        clearInterval(activeTick);
        activeTick = null;
        clearJob();
        setRunning(false);
        setBusyMessage('Simulation cancelled.', '', false);
        toast('What-if simulation cancelled.', 'info');
      });
      busy.append(' ', cancelBtn);
    }
    if (!bar) {
      fill = h('i', { id: 'wi-busy-fill' });
      bar = h('div', { id: 'wi-busy-bar', class: 'meter-bar', role: 'progressbar', 'aria-label': 'Simulation progress', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '5' }, fill);
      bar.style.marginTop = '8px';
      busy.append(bar);
    }
    return { bar, fill, cancelBtn };
  }

  function setBusyMessage(msg, elapsed, showProgress) {
    const busy = document.getElementById('wi-busy');
    const say = document.getElementById('wi-busy-say') || busy;
    const el = document.getElementById('wi-busy-elapsed');
    const { bar, cancelBtn } = ensureBusyControls();
    if (say) say.textContent = msg || '';
    if (el) el.textContent = elapsed || '';
    if (bar) bar.hidden = !showProgress;
    if (cancelBtn) cancelBtn.hidden = !showProgress;
    if (busy) busy.hidden = !msg;
  }

  function updateProgress(started) {
    const s = Math.max(0, Math.round((Date.now() - started) / 1000));
    const el = document.getElementById('wi-busy-elapsed');
    if (el) el.textContent = s >= 2 ? ' (' + s + '\u00A0s so far)' : '';
    const pct = Math.min(94, Math.max(6, Math.round((1 - Math.exp(-s / EST_SECONDS)) * 96)));
    const bar = document.getElementById('wi-busy-bar');
    const fill = document.getElementById('wi-busy-fill');
    if (bar) bar.setAttribute('aria-valuenow', String(pct));
    if (fill) fill.style.width = pct + '%';
  }

  function setRunning(on) {
    running = on;
    for (const b of document.querySelectorAll('#wi-run, #wi-presets button')) b.disabled = on || !(info && info.ready);
    const tools = document.querySelector('.tools');
    if (tools) tools.setAttribute('aria-busy', on ? 'true' : 'false');
  }

  async function pollJob(jobId, mine, started) {
    let r = { status: 202 };
    let j = { job: jobId };
    while (r.status === 202) {
      await sleep(2000);
      if (mine !== seq) return null;
      r = await fetch('/api/whatif/jobs/' + encodeURIComponent(j.job));
      if (r.status === 401) return redirectLogin();
      j = await r.json().catch(() => ({}));
      if (r.status === 404) {
        clearJob();
        throw new Error(typeof j.detail === 'string' ? j.detail : 'this simulation is no longer available; run it again');
      }
      if (r.status !== 200 && r.status !== 202) {
        clearJob();
        throw new Error(typeof j.detail === 'string' ? j.detail : 'the server answered HTTP ' + r.status);
      }
    }
    clearJob();
    return j;
  }

  async function resumeSavedJob(saved) {
    if (running) return;
    if (saved.changes) setSliders(saved.changes);
    const mine = ++seq;
    const started = saved.started || Date.now();
    setRunning(true);
    setBusyMessage('Resuming simulation… this takes about a minute.', '', true);
    updateProgress(started);
    clearInterval(activeTick);
    activeTick = setInterval(() => updateProgress(started), 1000);
    try {
      const j = await pollJob(saved.job, mine, started);
      if (!j || mine !== seq) return;
      show(j);
      setBusyMessage('', '', false);
      toast('What-if simulation finished.', 'ok');
    } catch (e) {
      if (mine === seq) setBusyMessage('The previous simulation could not be resumed: ' + e.message + '.', '', false);
    } finally {
      if (mine === seq) {
        clearInterval(activeTick);
        activeTick = null;
        setRunning(false);
      }
    }
  }

  // POST starts a background job (202 + id); poll it until it is done. An older run's answer is ignored.
  async function run() {
    if (running) return;
    const changes = Object.assign({}, extra, currentChanges());
    if (!Object.keys(changes).length) { setBusyMessage('Nothing to run yet: pick a common change or move a slider first.', '', false); return; }
    const mine = ++seq;
    setRunning(true);
    const started = Date.now();
    setBusyMessage('Simulating a typical year with and without the change… this takes about a minute.', '', true);
    updateProgress(started);
    clearInterval(activeTick);
    activeTick = setInterval(() => updateProgress(started), 1000);
    try {
      let r = await fetch('/api/whatif', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          changes, heat_sp: Number(document.getElementById('wi-heat-sp').value), cool_sp: Number(document.getElementById('wi-cool-sp').value),
        }),
      });
      if (r.status === 401) return redirectLogin();
      let j = await r.json();
      if (r.status !== 200 && r.status !== 202) throw new Error(typeof j.detail === 'string' ? j.detail : 'the server answered HTTP ' + r.status);
      if (r.status === 202 && j.job) {
        saveJob(j.job, started, changes);
        j = await pollJob(j.job, mine, started);
        if (!j) return;
      }
      if (mine !== seq) return;
      show(j);
      setBusyMessage('', '', false);
      toast('What-if simulation finished.', 'ok');
    } catch (e) {
      clearJob();
      if (mine === seq) setBusyMessage('The what-if could not run: ' + e.message + '. Check the setpoints (40 to 90\u00A0°F) and try again.', '', false);
    } finally {
      if (mine === seq) {
        clearInterval(activeTick);
        activeTick = null;
        setRunning(false);
      }
    }
  }

  async function main() {
    const r = await fetch('/api/whatif');
    if (r.status === 401) return redirectLogin();
    if (!r.ok) throw new Error('the planner settings could not be read (HTTP ' + r.status + ')');
    info = await r.json();
    const status = document.getElementById('wi-status');
    if (!info.ready) {
      status.append(h('p', { class: 'waiting' }, cap(info.message || 'not enough data yet') + '. The changes below can be set now and run once it is ready.'));
    } else if (!info.has_heating_model) {
      status.append(h('p', { class: 'waiting' }, cap(info.heating_message || 'there is no heating thermal model yet') + '. Only cooling results will be shown.'));
    } else if (!info.has_cooling_model) {
      status.append(h('p', { class: 'waiting' }, 'There is no cooling thermal model yet, so cooling results will not be shown until a summer of data has been fitted.'));
    }
    buildControls();
    setRunning(false);
    const saved = loadJob();
    if (saved) resumeSavedJob(saved);
  }
  main().catch(e => document.getElementById('wi-status').append(h('p', { class: 'status-problem' }, 'The planner could not load: ' + e.message + '. Reload the page to try again.')));
})();
