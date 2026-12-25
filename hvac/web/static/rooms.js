'use strict';
/* The Rooms page: list, add, remove and fill the optional thermometers. */
(function () {
  const Core = window.HVACCore || {};
  const $ = id => document.getElementById(id);
  const el = (tag, attrs, ...kids) => { const e = document.createElement(tag); Object.assign(e, attrs); e.append(...kids); return e; };
  const add = $('rm-add');
  let chart = null;
  let units = [];
  let lastTimeline = null;
  let lastSensors = [];
  let resizeTimer = null;

  const TZ = document.body.dataset.tz || 'UTC';
  const OFFSET_CACHE_LIMIT = 512;
  const offsetCache = new Map();
  const partsFmt = new Intl.DateTimeFormat('en-US', {
    timeZone: TZ, hourCycle: 'h23', year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric',
  });
  function wall(ms) {
    if (Core.wall) return Core.wall(ms, TZ);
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
  function pickedSystem() {
    if (Core.pickedSystem) return Core.pickedSystem();
    const q = new URLSearchParams(location.search).get('system');
    if (q && /^\d+$/.test(q)) return q;
    const sel = document.getElementById('system-pick');
    if (sel && /^\d+$/.test(sel.value)) return sel.value;
    const m = /(?:^|;\s*)system=(\d+)/.exec(document.cookie || '');
    return m ? m[1] : '1';
  }
  function toast(msg, kind) {
    if (Core.toast) Core.toast(msg, kind);
  }
  function confirmAction(title, body, okLabel) {
    if (Core.confirmDialog) return Core.confirmDialog(title, body, okLabel);
    return Promise.resolve(window.confirm(body));
  }

  async function call(path, body) {
    const options = body === undefined ? {} : { method: 'POST', body: body instanceof FormData ? body : JSON.stringify(body) };
    if (body !== undefined && !(body instanceof FormData)) options.headers = { 'Content-Type': 'application/json' };
    const r = await fetch(path, options);
    if (r.status === 401) {
      location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
      return new Promise(() => {});
    }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'request failed (' + r.status + ')');
    return j;
  }

  const ago = ts => {
    const min = Math.max(0, Math.round((Date.now() - ts) / 60000));
    return min < 90 ? min + '\u00A0min ago' : min < 2880 ? Math.round(min / 60) + '\u00A0h ago' : Math.round(min / 1440) + ' days ago';
  };
  const versus = s => {
    if (s.difference == null) return 'Nothing to compare with yet.';
    if (Math.abs(s.difference) < 0.5) return 'About the same as ' + s.compared_with + ' this week.';
    return Math.abs(s.difference).toFixed(1) + '\u00A0°F ' + (s.difference < 0 ? 'colder' : 'warmer') + ' than ' + s.compared_with + ' this week.';
  };

  function card(s) {
    const value = el('span', { className: 'answer' });
    if (s.temp == null) value.textContent = 'No readings yet.';
    else value.append(el('span', { className: 'num', textContent: s.temp.toFixed(1) }), el('span', { className: 'unit', textContent: '°F' }));
    const remove = el('button', { type: 'button', className: 'small', textContent: 'Remove' });
    remove.addEventListener('click', async () => {
      const ok = await confirmAction('Remove thermometer?', 'Remove "' + s.name + '"? Its past readings are kept.', 'Remove');
      if (!ok) return;
      try {
        await call('/api/sensors/remove', { id: s.id });
        toast('Removed "' + s.name + '".', 'ok');
        load();
      } catch (e) { toast('Could not remove: ' + e.message, 'error'); }
    });
    const settings = [];
    if (s.place === 'inside') {
      const input = (label, value, attrs) => { const i = el('input', Object.assign({ value }, attrs)); settings.push(i); return el('label', {}, label, i); };
      const zone = input('Zone', s.zone, { type: 'text', maxLength: 40, placeholder: "the thermostat's" });
      const heat = input('Winter °F', s.target_heat, { type: 'number', min: 55, max: 80 });
      const cool = input('Summer °F', s.target_cool, { type: 'number', min: 65, max: 85 });
      const note = el('span', { className: 'more' });
      const save = el('button', { type: 'button', className: 'small', textContent: 'Save' });
      save.addEventListener('click', async () => {
        try {
          await call('/api/sensors/update', { id: s.id, zone: settings[0].value, target_heat: settings[1].value, target_cool: settings[2].value });
          toast('Saved room settings.', 'ok');
          load();
        } catch (e) { note.textContent = 'Not saved: ' + e.message + '.'; toast('Not saved: ' + e.message, 'error'); }
      });
      settings.box = el('details', {}, el('summary', { textContent: 'Zone and comfort temperature' }), zone, heat, cool, save, note);
      if (units.length > 1) {
        const pick = el('select', {}, ...units.map(u => el('option', { value: u.id, textContent: u.name })));
        pick.value = s.system;
        pick.addEventListener('change', async () => {
          try {
            await call('/api/sensors/update', { id: s.id, zone: s.zone, target_heat: s.target_heat, target_cool: s.target_cool, system: pick.value });
            load();
          } catch (e) { note.textContent = 'Not saved: ' + e.message + '.'; pick.value = s.system; }
        });
        settings.box.append(el('label', {}, 'Heat pump that serves it', pick));
      }
    }
    return el('div', {},
      el('span', { className: 'label', textContent: s.name + (s.place === 'outside' ? ' (outside)' : '') }), value,
      el('p', { className: 'more', textContent: (s.rh == null ? '' : s.rh.toFixed(0) + '% humidity. ') + (s.ts ? 'Read ' + ago(s.ts) + '. ' : '') + versus(s) }),
      el('p', { className: 'more', textContent: 'id: ' + s.id }), ...(settings.box ? [settings.box] : []), remove);
  }

  function renderChart(d, list) {
    const rooms = d.rooms.filter(r => r.ts.length);
    $('rm-chart-box').hidden = !list.length || !rooms.length;
    if ($('rm-chart-box').hidden) return;
    if (!chart || (chart.isDisposed && chart.isDisposed())) {
      chart = echarts.init($('rm-chart'));
    }
    const zip = (t, v) => t.map((x, i) => [wall(x), v[i]]);
    const css = getComputedStyle(document.documentElement);
    const ink = (css.getPropertyValue('--ink') || '').trim() || '#1E2A36';
    const colors = ['#2E9C8F', '#B36BD4', '#5C8F3A', '#C25A7A', '#8A7A2E', '#4C78C9'];
    chart.setOption({
      useUTC: true,
      animation: false,
      legend: { top: 0, type: rooms.length > 5 ? 'scroll' : 'plain', itemGap: 10 },
      tooltip: { trigger: 'axis', confine: true, valueFormatter: v => typeof v === 'number' && isFinite(v) ? v.toFixed(1) + '\u00A0°F' : '–' },
      grid: { left: 44, right: 14, top: rooms.length > 2 ? 56 : 40, bottom: 30 },
      xAxis: { type: 'time' },
      yAxis: { type: 'value', scale: true, axisLabel: { formatter: '{value}°' } },
      series: [{ name: 'Thermostat', type: 'line', showSymbol: false, lineStyle: { width: 2.2, color: ink }, itemStyle: { color: ink }, data: zip(d.series.ts, d.series.indoor) }]
        .concat(rooms.map((r, i) => ({ name: r.name, type: 'line', showSymbol: false, lineStyle: { width: 1.8, color: colors[i % colors.length] }, itemStyle: { color: colors[i % colors.length] }, data: zip(r.ts, r.temp) }))),
    }, true);
  }

  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (chart && !(chart.isDisposed && chart.isDisposed())) chart.resize();
    }, 100);
  });

  window.addEventListener('hvac:themechange', () => {
    if (lastTimeline && lastSensors.length) renderChart(lastTimeline, lastSensors);
  });

  async function draw(list) {
    const end = Date.now(), q = '?start=' + encodeURIComponent(new Date(end - 7 * 86400000).toISOString()) + '&end=' + encodeURIComponent(new Date(end).toISOString());
    const d = await call('/api/timeline' + q + '&system=' + encodeURIComponent(pickedSystem()));
    lastTimeline = d;
    lastSensors = list;
    renderChart(d, list);
  }

  async function report() {
    const j = await call('/api/sensors/report');
    const f = (v, unit) => v == null ? 'not known yet' : v.toFixed(1) + unit;
    $('rm-rank').replaceChildren(...j.rooms.map(r => el('tr', {}, ...[
      r.name + (r.zone ? ' (' + r.zone + ')' : ''), f(r.average, '\u00A0°F'),
      r.name === 'Thermostat' ? '' : (r.difference > 0 ? '+' : '') + f(r.difference, '\u00A0°F'),
      f(r.loss_per_hour, '\u00A0°F'), f(r.swing, '\u00A0°F'), r.notes.join(', '),
    ].map(t => el('td', { textContent: t })))));
    $('rm-waiting').textContent = j.waiting.length ? 'Waiting for a day of readings from: ' + j.waiting.join(', ') + '.' : '';
    $('rm-rank-box').hidden = !j.rooms.length && !j.waiting.length;
    $('rm-zones').replaceChildren(...j.zones.map(z => el('div', {},
      el('h3', { textContent: (z.zone || "The thermostat's zone") + ', ' + j.season }), el('p', { textContent: z.advice }))));
    $('rm-zone-box').hidden = !j.zones.length;
  }

  async function load() {
    const j = await call('/api/sensors');
    const list = j.sensors;
    units = j.systems;
    $('rm-system').hidden = units.length < 2;
    add.elements.system.replaceChildren(...units.map(u => el('option', { value: u.id, textContent: u.name })));
    $('rm-empty').hidden = !!list.length;
    $('rm-list').replaceChildren(...list.map(card));
    const select = $('rm-import').elements.sensor;
    select.replaceChildren(...list.map(s => el('option', { value: s.id, textContent: s.name })));
    $('rm-import-box').hidden = !list.length;
    $('rm-push-box').hidden = !list.some(s => s.source === 'push');
    $('rm-url').textContent = location.origin + '/api/sensors/reading';
    draw(list).catch(e => {
      $('rm-chart-box').hidden = true;
      toast('Could not load room chart: ' + e.message, 'error');
    });
    report().catch(e => {
      $('rm-waiting').textContent = 'Could not load room report: ' + e.message + '.';
      $('rm-rank-box').hidden = false;
    });
  }

  add.elements.source.addEventListener('change', async () => {
    const ha = add.elements.source.value === 'home_assistant';
    $('rm-ha-temp').hidden = $('rm-ha-rh').hidden = !ha;
    $('rm-add-note').textContent = '';
    if (!ha) return;
    $('rm-add-note').textContent = 'Looking in Home Assistant.';
    try {
      const j = await call('/api/sensors/find', {});
      const options = items => items.map(i => el('option', { value: i.entity_id, textContent: i.name }));
      add.elements.entity.replaceChildren(...options(j.temperature));
      add.elements.humidity_entity.replaceChildren(el('option', { value: '', textContent: 'None' }), ...options(j.humidity));
      $('rm-add-note').textContent = j.temperature.length ? '' : 'Home Assistant has no temperature sensors.';
    } catch (e) { $('rm-add-note').textContent = 'Could not look: ' + e.message + '.'; }
  });

  add.addEventListener('submit', async ev => {
    ev.preventDefault();
    try {
      const s = await call('/api/sensors/add', Object.fromEntries(new FormData(add)));
      $('rm-add-note').textContent = 'Added ' + s.name + '.';
      toast('Added thermometer "' + s.name + '".', 'ok');
      add.elements.name.value = '';
      load();
    } catch (e) { $('rm-add-note').textContent = 'Not added: ' + e.message + '.'; }
  });

  $('rm-import').addEventListener('submit', async ev => {
    ev.preventDefault();
    $('rm-import-note').textContent = 'Reading the file.';
    try {
      const res = await call('/api/sensors/import', new FormData(ev.target));
      $('rm-import-note').textContent = res.message;
      toast(res.message || 'Sensor readings imported.', 'ok');
      load();
    } catch (e) { $('rm-import-note').textContent = 'Not uploaded: ' + e.message + '.'; }
  });

  load().catch(e => { $('rm-empty').hidden = false; $('rm-empty').textContent = 'Could not load the thermometers: ' + e.message + '.'; });
})();
