/* "Electric bills" page. Text goes in with textContent only. */
'use strict';
(function () {
  const Core = window.HVACCore || {};
  const $ = id => document.getElementById(id);
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v === true ? '' : v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const toast = (msg, kind) => { if (Core.toast) Core.toast(msg, kind); };
  const FIELDS = ['start_date', 'end_date', 'kwh', 'total', 'energy_charges', 'fixed_charges', 'price_per_kwh'];
  const MAX_BYTES = 10 * 1024 * 1024;
  const isNum = v => typeof v === 'number' && isFinite(v);
  const num = (v, d) => isNum(v) ? v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–';
  const money = (v, d) => isNum(v) ? (v < 0 ? '−$' : '$') + num(Math.abs(v), d === undefined ? 2 : d) : '–';
  const dayFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const day = iso => dayFmt.format(new Date(iso + 'T00:00:00Z'));
  const period = b => day(b.start_date) + ' to ' + day(b.end_date);

  function redirectLogin() {
    location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
    return new Promise(() => {});
  }

  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (r.status === 401) return redirectLogin();
    let body = null;
    try { body = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error(r.status === 413 ? 'The file is larger than 10 MB.' : (body && body.detail) || ('HTTP ' + r.status));
    return body;
  }

  function say(id, text, problem) {
    const e = $(id);
    e.className = problem ? 'status-problem' : 'details';
    e.textContent = text;
  }

  // ---- the form ---------------------------------------------------------------------------------
  function clearFound() {
    $('bl-notes').replaceChildren();
    $('bl-notes').hidden = true;
    for (const p of document.querySelectorAll('.bl-line')) p.textContent = '';
    for (const k of FIELDS) $('bl-' + k).classList.remove('bl-missing');
  }

  function showFound(res) {
    for (const k of FIELDS) {
      const f = res.fields[k], input = $('bl-' + k);
      input.value = f.value == null ? '' : String(f.value);
      input.classList.toggle('bl-missing', f.value == null);
      document.querySelector('.bl-line[data-for="' + k + '"]').textContent =
        f.value == null ? 'Not found on the bill.' : 'From: ' + f.lines.join('\n');
    }
    $('bl-notes').replaceChildren(...res.notes.map(n => h('li', {}, n)));
    $('bl-notes').hidden = !res.notes.length;
  }

  async function readPdf(e) {
    const input = (e && e.target) || $('bl-file');
    const file = input.files && input.files[0];
    if (!file) return;
    try {
      $('bl-form').reset();
      clearFound();
      say('bl-save-msg', '');
      if (file.size > MAX_BYTES) { say('bl-read-msg', 'The file is larger than 10 MB.', true); return; }
      say('bl-read-msg', 'Reading the bill…');
      const res = await api('/api/bills/read', { method: 'POST', headers: { 'Content-Type': 'application/pdf' }, body: file });
      showFound(res);
      say('bl-read-msg', 'Check every number against the bill, correct what is wrong, then save. Nothing is saved yet.');
    } catch (err) {
      say('bl-read-msg', err.message, true);
    } finally {
      input.value = '';
    }
  }

  async function save(ev) {
    ev.preventDefault();
    const data = {};
    for (const k of FIELDS) {
      const v = $('bl-' + k).value.trim();
      data[k] = v === '' ? null : k.endsWith('_date') ? v : Number(v);
    }
    try {
      const res = await api('/api/bills', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
      $('bl-form').reset();
      $('bl-file').value = '';
      clearFound();
      say('bl-read-msg', '');
      const msg = 'Saved the bill for ' + period(res.bill) + '.' +
        (res.overlaps.length ? ' Its period overlaps another saved bill; delete one if they are the same bill.' : '');
      say('bl-save-msg', msg, res.overlaps.length > 0);
      toast(res.overlaps.length ? 'Bill saved (period overlaps an existing bill).' : 'Bill saved.', res.overlaps.length ? 'caution' : 'ok');
      await refresh();
    } catch (err) {
      say('bl-save-msg', 'Not saved: ' + err.message, true);
      toast('Could not save bill: ' + err.message, 'error');
    }
  }

  // ---- what is stored ----------------------------------------------------------------------------
  function showPrice(j) {
    const answer = $('bl-answer'), source = $('bl-source');
    if (!j.price) {
      answer.replaceChildren(h('span', { class: 'waiting' }, 'No price per kWh yet. Add an electric bill below.'));
      source.textContent = '';
      return;
    }
    answer.replaceChildren(h('span', { class: 'num' }, money(j.price.price, 3)), h('span', { class: 'unit' }, ' per kWh'));
    source.textContent = 'From ' + j.price.source + '.';
  }

  function showCost(j) {
    const box = $('bl-cost'), c = j.cost;
    box.replaceChildren();
    if (!c.ok) {
      box.append(h('p', { class: 'waiting' }, 'No estimate yet: ' + c.reason + '.'));
    } else {
      box.append(h('p', { class: 'answer' }, 'About ', h('span', { class: 'num' }, money(c.dollars, 0)),
        ' to run the heat pump for heating in a typical weather year' + (c.interval ? ' (range ' + money(c.interval[0], 0) + ' to ' + money(c.interval[1], 0) + ')' : '') +
        (c.rough ? '. This is a rough estimate.' : '.')),
        h('p', { class: 'more' }, num(c.hours, 0) + ' heating hours × ' + num(j.power.kw, 2) + '\u00A0kW = ' + num(c.kwh, 0) +
          '\u00A0kWh, at ' + money(j.price.price, 3) + ' each. Backup heat strips are not included.' + (c.interval ? ' The range reflects uncertainty in typical-year hours and estimated power.' : '')));
    }
    const cool = j.cooling_cost;
    box.append(cool.ok
      ? h('p', { class: 'more' }, 'Cooling would add about ' + money(cool.dollars, 0) + (cool.interval ? ' (range ' + money(cool.interval[0], 0) + ' to ' + money(cool.interval[1], 0) + ')' : '') +
        ': ' + num(cool.hours, 0) + ' cooling hours × ' + num(cool.kw, 2) + '\u00A0kW' + (cool.rough ? '. This is a rough estimate.' : '.') + ' Power while cooling: ' + cool.source + '.')
      : h('p', { class: 'waiting' }, 'No cooling estimate yet: ' + cool.reason + '.'));
    if (j.power) box.append(h('p', { class: 'more' }, 'Power while heating: ' + num(j.power.kw, 2) + '\u00A0kW, ' + j.power.source + '.'));
  }

  function showList(j) {
    const box = $('bl-list');
    box.replaceChildren();
    if (!j.bills.length) { box.append(h('p', { class: 'waiting' }, 'No bills saved yet.')); return; }
    const overlapping = new Set(j.overlaps.flat());
    if (overlapping.size) box.append(h('p', { class: 'status-caution' }, 'Some saved periods overlap (marked below). If a bill was added twice, delete one.'));
    const rows = j.bills.map(b => {
      const button = h('button', { type: 'button', class: 'btn small', 'aria-label': 'Delete the bill for ' + period(b) }, 'Delete');
      let resetTimer = null;
      const resetButton = () => {
        clearTimeout(resetTimer);
        resetTimer = null;
        delete button.dataset.sure;
        button.textContent = 'Delete';
        button.classList.remove('is-armed');
      };
      button.addEventListener('blur', resetButton);
      button.addEventListener('click', async () => {
        if (button.dataset.sure !== 'yes') {
          button.dataset.sure = 'yes';
          button.textContent = 'Delete for good?';
          button.classList.add('is-armed');
          clearTimeout(resetTimer);
          resetTimer = setTimeout(resetButton, 5000);
          return;
        }
        resetButton();
        button.disabled = true;
        try {
          await api('/api/bills/' + b.id, { method: 'DELETE' });
          toast('Deleted bill for ' + period(b) + '.', 'ok');
          await refresh();
        } catch (err) {
          say('bl-save-msg', 'Not deleted: ' + err.message, true);
          toast('Not deleted: ' + err.message, 'error');
          button.disabled = false;
        }
      });
      return h('tr', {},
        h('th', { scope: 'row', class: 'l' }, period(b), overlapping.has(b.id) ? h('span', { class: 'chip suggested' }, 'overlaps') : null),
        h('td', {}, num(b.kwh, 0)), h('td', {}, money(b.total)), h('td', {}, money(b.energy_charges)),
        h('td', {}, money(b.fixed_charges)), h('td', {}, money(b.price_per_kwh, 3)), h('td', {}, button));
    });
    box.append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, ['Period', 'kWh', 'Total', 'Usage charges', 'Fixed charges', 'Per kWh', ''].map(t => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, rows))));
  }

  function showUsage(j) {
    const box = $('bl-usage');
    box.replaceChildren();
    if (!j.usage.length) { box.append(h('p', { class: 'waiting' }, 'Save a bill to compare it with the heating and cooling hours of its period.')); return; }
    const cooled = j.usage.some(u => u.cooling_hours !== undefined);   // present only once there has been cooling
    const head = ['Period', 'kWh', 'kWh a day', 'Heating hours', 'Days with data', 'Heating hours a day'].concat(cooled ? ['Cooling hours', 'Cooling hours a day'] : []);
    box.append(h('div', { class: 'scroll' }, h('table', { class: 'table' },
      h('caption', {}, (cooled ? 'Heating and cooling hours come' : 'Heating hours come') + ' from the thermostat and count only days with complete data, so compare the per-day columns. The bill covers the whole house, not just ' + (cooled ? 'heating and cooling.' : 'heating.')),
      h('thead', {}, h('tr', {}, head.map(t => h('th', { scope: 'col' }, t)))),
      h('tbody', {}, j.usage.map(u => h('tr', {}, h('th', { scope: 'row', class: 'l' }, period(u)), h('td', {}, num(u.kwh, 0)),
        h('td', {}, num(u.kwh_per_day, 1)), h('td', {}, num(u.heating_hours, 0)), h('td', {}, u.data_days + ' of ' + u.days),
        h('td', {}, num(u.heating_hours_per_day, 1)),
        cooled ? [h('td', {}, num(u.cooling_hours, 0)), h('td', {}, num(u.cooling_hours_per_day, 1))] : null))))));
  }

  async function refresh() {
    try {
      const j = await api('/api/bills');
      showPrice(j);
      showCost(j);
      showList(j);
      showUsage(j);
    } catch (err) {
      $('bl-answer').replaceChildren(h('span', { class: 'status-problem' }, 'Could not load the saved bills: ' + err.message));
    }
  }

  async function importSmartHub(e) {
    const input = (e && e.target) || $('bl-sh-file');
    const file = input && input.files && input.files[0];
    if (!file) return;
    try {
      if (file.size > 10 * 1024 * 1024) { say('bl-sh-msg', 'That CSV is over 10 MB.', true); return; }
      say('bl-sh-msg', 'Importing usage CSV…');
      const r = await fetch('/api/bills/smarthub', { method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: await file.arrayBuffer() });
      if (r.status === 401) return redirectLogin();
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(j.detail || 'HTTP ' + r.status);
      const hp = j.hp_estimate;
      let msg;
      if (j.granularity === 'daily') {
        msg = 'Imported ' + j.days + ' days (' + j.start + ' to ' + j.end + ', ' + num(j.total_kwh, 0) + '\u00A0kWh).';
        if (hp) msg += ' Estimated heating draw: ~' + num(hp.avg_hp_kw, 2) + '\u00A0kW (baseload ~' + num(hp.baseload_kwh_day, 1) + '\u00A0kWh/day, R² = ' + num(hp.r2, 2) + ' over ' + hp.n_days + ' days).';
      } else {
        msg = 'Imported ' + j.hours + ' hours (' + num(j.total_kwh, 1) + '\u00A0kWh).';
        if (hp) msg += ' Estimated heat-pump draw: ~' + num(hp.avg_hp_kw, 2) + '\u00A0kW (baseload ~' + num(hp.baseload_kw, 2) + '\u00A0kW, R² = ' + num(hp.r2, 2) + ', ' + hp.n_hours + ' matched hours).';
      }
      say('bl-sh-msg', msg);
      toast('Usage CSV imported.', 'ok');
      await refresh();
    } catch (err) {
      say('bl-sh-msg', 'Could not import CSV: ' + err.message, true);
      toast('CSV import failed: ' + err.message, 'error');
    } finally {
      if (input) input.value = '';
    }
  }

  $('bl-file').addEventListener('change', readPdf);
  if ($('bl-sh-file')) $('bl-sh-file').addEventListener('change', importSmartHub);
  $('bl-form').addEventListener('submit', save);
  $('bl-form').addEventListener('reset', () => { clearFound(); $('bl-file').value = ''; say('bl-read-msg', ''); });
  refresh();
})();
