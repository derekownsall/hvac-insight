/* "Your heat pump" page. Text goes in with textContent only. */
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
  const isNum = v => typeof v === 'number' && isFinite(v);
  const thousands = v => isNum(v) ? Math.round(v).toLocaleString('en-US') : '–';
  const plain = v => isNum(v) ? String(+v.toFixed(2)) : '–';

  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (r.status === 401) {
      location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
      return new Promise(() => {});
    }
    let body = null;
    try { body = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.detail) || ('HTTP ' + r.status));
    return body;
  }
  const post = (path, data) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });

  let state = null;     // the latest GET /api/heatpump
  let lookedUp = null;  // {model, rows}
  let chosen = null;    // the picked pairing

  function valueText(row) {
    if (row.value == null) return '–';
    if (!isNum(row.value)) return String(row.value);
    const big = row.unit === 'BTU/h';
    return (big ? thousands(row.value) : plain(row.value)) + (row.unit ? '\u00A0' + row.unit : '');
  }

  function showCurrent(j) {
    state = j;
    const cur = j.current, answer = $('hp-answer'), source = $('hp-source');
    answer.replaceChildren();
    answer.className = 'answer';
    if (j.answer) {
      answer.textContent = j.answer;
    } else {
      answer.className = 'waiting';
      answer.textContent = 'No ratings stored yet. Type the model number from the outdoor unit\'s label below, look it up, and pick your indoor unit; the thermal model then reports its estimates in BTU/h.';
    }
    source.replaceChildren();
    if (cur.source === 'record') {
      source.append(cur.specs_source + '. ',
        h('a', { href: j.product_finder_url, rel: 'noopener noreferrer', target: '_blank' }, 'ENERGY STAR product finder'),
        cur.ahri_ref ? ' (search for AHRI ' + cur.ahri_ref + ')' : '', '.');
    } else if (cur.source === 'entered') {
      source.append('These capacities were entered by hand in Settings. Look up the model below to check them against the certified record and fill in the other ratings.');
    }
    const body = $('hp-table').tBodies[0];
    body.replaceChildren(...j.table.filter(r => r.value != null || cur.source !== 'none').map(r =>
      h('tr', {}, h('th', { scope: 'row' }, r.label), h('td', { class: 'tnum' }, valueText(r)), h('td', { class: 'hp-meaning' }, r.meaning))));
    $('hp-table').hidden = !body.rows.length;
    $('hp-hint').textContent = j.hints.note + (cur.outdoor_model ? '' : ' So the model number has to come from the label on the outdoor unit.');
    const input = $('hp-model');
    if (!input.value && j.prefill) input.value = j.prefill;
  }

  function sameAsStored(row) {
    const v = state.current.values;
    return row.btuh_47 === v.rated_btuh_47 && row.btuh_17 === v.rated_btuh_17 && row.btuh_5 === v.rated_btuh_5;
  }

  function showPairings(res) {
    lookedUp = res;
    chosen = null;
    $('hp-apply').disabled = true;
    const body = document.querySelector('.hp-picker tbody'), cur = state.current;
    const stored = r => cur.indoor_model && r.indoor_model === cur.indoor_model && r.ahri_refs.includes(cur.ahri_ref);
    body.replaceChildren(...res.rows.map((r, i) => {
      const id = 'hp-pick-' + i;
      const radio = h('input', { type: 'radio', name: 'hp-pick', id, value: String(i) });
      radio.addEventListener('change', () => { chosen = r; $('hp-apply').disabled = false; });
      const notes = [];
      if (stored(r)) notes.push(h('span', { class: 'status-ok' }, ' stored now'));
      else if (sameAsStored(r)) notes.push(h('span', { class: 'status-ok' }, ' matches the entered capacities'));
      const tr = h('tr', {},
        h('td', {}, radio),
        h('td', { class: 'hp-left' }, h('label', { for: id }, r.indoor_model || '(none)'), notes),
        h('td', { class: 'hp-left' }, r.ahri_refs.join(', ')),
        h('td', { class: 'tnum' }, [r.btuh_47, r.btuh_17, r.btuh_5].map(thousands).join(' / ')),
        h('td', { class: 'tnum' }, thousands(r.cooling_btuh)),
        h('td', { class: 'tnum' }, plain(r.seer2)),
        h('td', { class: 'tnum' }, plain(r.hspf2)),
        h('td', { class: 'tnum' }, plain(r.cop_5f)));
      if (stored(r)) { radio.checked = true; chosen = r; $('hp-apply').disabled = false; }
      return tr;
    }));
    $('hp-pairings').hidden = !res.rows.length;
  }

  async function lookup(ev) {
    ev.preventDefault();
    const msg = $('hp-msg'), model = $('hp-model').value;
    msg.className = 'details';
    msg.textContent = 'Asking ENERGY STAR…';
    $('hp-pairings').hidden = true;
    try {
      const res = await post('/api/heatpump/lookup', { model });
      if (!res.rows.length) {
        msg.className = 'waiting';
        msg.textContent = 'ENERGY STAR has no certified record for ' + res.model + '. Check the model number on the outdoor unit\'s label; the last letters (such as -O or a voltage code) can be left off.';
        return;
      }
      const first = res.rows[0];
      msg.textContent = first.brand + ' ' + first.series + ' ' + res.model + ': ' + res.rows.length + ' certified pairing' + (res.rows.length === 1 ? '' : 's') + '.';
      showPairings(res);
    } catch (err) {
      msg.className = 'status-problem';
      msg.textContent = 'Lookup failed: ' + err.message + '.';
    }
  }

  async function apply() {
    if (!chosen || !lookedUp) return;
    const msg = $('hp-msg');
    $('hp-apply').disabled = true;
    try {
      const res = await post('/api/heatpump/apply', { model: lookedUp.model, indoor: chosen.indoor_model, ahri: chosen.ahri_ref });
      showCurrent(res);
      showPairings(lookedUp);
      msg.className = 'status-ok';
      msg.textContent = 'Stored the ratings of AHRI ' + res.current.ahri_ref + '.' +
        (res.recompute ? ' The rated capacities changed, so the thermal model\'s past windows are recomputed tonight.' : ' The heat capacities were already the same, so no analysis needs recomputing.') +
        (res.kept.length ? ' The record has no value for ' + res.kept.join(', ') + '; those were left as they were.' : '');
      toast('Stored AHRI ' + res.current.ahri_ref + ' ratings.', 'ok');
    } catch (err) {
      msg.className = 'status-problem';
      msg.textContent = 'Not stored: ' + err.message + '.';
      toast('Could not store ratings: ' + err.message, 'error');
      $('hp-apply').disabled = false;
    }
  }

  $('hp-lookup').addEventListener('submit', lookup);
  $('hp-apply').addEventListener('click', apply);
  api('/api/heatpump').then(showCurrent).catch(err => {
    $('hp-answer').className = 'status-problem';
    $('hp-answer').textContent = 'Could not load the stored ratings: ' + err.message + '.';
  });
})();
