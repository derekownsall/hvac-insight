/* Power and cost page. Text goes in with textContent only. */
'use strict';
(function () {
  const RELOAD_FLAG = 'hvac_power_reloaded';
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const $ = id => document.getElementById(id);
  const ok = v => typeof v === 'number' && isFinite(v);
  const num = (v, d) => ok(v) ? v.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }).replace(/^-(?=[0.,]+$)/, '').replace(/^-/, '−') : '–';
  const money = v => ok(v) ? '$' + num(v, 2) : '–';
  const pct = v => ok(v) ? num(v * 100, 0) + '%' : '–';
  const big = (v, d, unit) => [h('span', { class: 'num' }, num(v, d)), h('span', { class: 'unit' }, unit)];
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const dayFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const monthFmt = new Intl.DateTimeFormat('en-US', { month: 'long', year: 'numeric', timeZone: 'UTC' });
  const day = iso => dayFmt.format(new Date(iso + 'T12:00:00Z'));
  const month = ym => monthFmt.format(new Date(ym + '-15T12:00:00Z'));
  const NAME = { heat_pump: 'Heat pump', air_handler: 'Air handler', whole_home: 'Whole house' };
  const CONF_LABEL = { A: 'high confidence', B: 'good confidence', C: 'rough estimate', D: 'low confidence', insufficient: 'low confidence' };
  const gradeOf = r => h('span', {
    class: 'grade grade-' + r.grade,
    title: 'How reliable this estimate is — not a grade of your house or heat pump (n = ' + r.n + ').',
  }, h('span', { class: 'g-plain' }, CONF_LABEL[r.grade] || 'rough estimate'), h('span', { class: 'g-tech' }, r.grade === 'insufficient' ? 'fit: insufficient' : 'fit grade ' + r.grade));
  const waiting = (box, text) => box.append(h('p', { class: 'waiting' }, (/^(not enough|only)/i.test(text) ? cap(text) : 'Not enough data yet: ' + text) + '.'));

  let charts = [];
  let lastData = null;
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      charts = charts.filter(c => c && !(c.isDisposed && c.isDisposed()));
      charts.forEach(c => c.resize());
    }, 100);
  });

  function disposeCharts() {
    while (charts.length) {
      const c = charts.pop();
      try { if (c && !(c.isDisposed && c.isDisposed())) c.dispose(); } catch (e) { /* already disposed */ }
    }
  }

  function tokens() {
    const root = getComputedStyle(document.documentElement);
    const token = (name, fallback) => root.getPropertyValue(name).trim() || fallback;
    const action = token('--action', '#2F6FA6');
    const ink2 = token('--ink-2', '#5B6878');
    return {
      action,
      ink2,
      series: { heat_pump: action, air_handler: ink2, whole_home: '#7A1F7E' },
    };
  }
  let T = tokens();

  function chart(box, option, label) {
    const el = h('div', { class: 'figure chart short tool-chart', role: 'img', 'aria-label': label });
    box.append(el);
    const c = echarts.init(el);
    charts.push(c);
    c.setOption(Object.assign({ animation: false, tooltip: { trigger: 'axis', confine: true } }, option));
  }
  const table = (caption, head, rows) => h('table', { class: 'table' }, h('caption', {}, caption),
    h('thead', {}, h('tr', {}, head.map(x => h('th', { scope: 'col' }, x)))),
    h('tbody', {}, rows.map(r => h('tr', {}, h('th', { scope: 'row' }, r[0]), r.slice(1).map(x => h('td', {}, x))))));

  function answer(j) {
    const box = $('pw-status'), head = j.recent.headline;
    box.replaceChildren();
    if (!head) {
      box.append(h('p', { class: 'waiting' }, 'No power readings in the last 30 days.' + (j.last_reading ? ' The last one was on ' + day(new Date(j.last_reading).toISOString().slice(0, 10)) + '.' : '')));
      return;
    }
    box.append(h('p', { class: 'answer' }, head.label + ': ', ...big(head.kwh, 0, 'kWh'), head.cost == null ? '' : [', about ', h('span', { class: 'num' }, money(head.cost))],
      ' in the last 30 days, as far as the monitor measured (' + pct(head.coverage) + ' of the time since ' + day(head.since) + ').'));
    if (!j.priced) box.append(h('p', { class: 'waiting' }, 'No price per kWh is known yet, so there is no cost. A confirmed electric bill or the electricity_price setting gives one.'));
    if (ok(head.coverage) && head.coverage < 0.95) box.append(h('p', { class: 'status-caution' }, 'The monitor was silent part of the time, so the real use is higher than this.'));
  }

  function days(j) {
    const circuits = Object.keys(j.recent.circuits);
    $('pw-days').replaceChildren();
    $('pw-totals').replaceChildren();
    if (!circuits.length) return;
    chart($('pw-days'), {
      legend: { top: 0 }, grid: { left: 52, right: 16, top: 34, bottom: 28 },
      xAxis: { type: 'category', data: j.recent.days.map(d => d.date.slice(5)) }, yAxis: { type: 'value', name: 'kWh' },
      series: circuits.map(c => ({ name: NAME[c], type: 'bar', itemStyle: { color: T.series[c] }, data: j.recent.days.map(d => ok(d.kwh[c]) ? +d.kwh[c].toFixed(2) : null) })),
    }, 'Measured kWh per day for the last 30 days');
    $('pw-totals').append(table('Last 30 days by circuit', ['Circuit', 'kWh', 'Cost', 'Time measured', 'Days with readings'],
      circuits.map(c => { const x = j.recent.circuits[c]; return [NAME[c], num(x.kwh, 1), money(x.cost), pct(x.coverage), x.days_measured]; })));
  }

  function months(j) {
    const box = $('pw-months');
    box.replaceChildren();
    if (!j.months.length) { waiting(box, 'no month has readings yet'); return; }
    const rows = [];
    for (const m of [...j.months].reverse()) for (const c of Object.keys(m.kwh)) rows.push([month(m.month), NAME[c], num(m.kwh[c], 1), money(m.cost[c]), pct(m.coverage[c])]);
    box.append(table('Measured use by month (the first and current months may be partial)', ['Month', 'Circuit', 'kWh', 'Cost', 'Time measured'], rows));
  }

  function temperature(j) {
    const box = $('pw-temp');
    box.replaceChildren();
    if (!j.bins.length) { waiting(box, j.load && !j.load.ok ? j.load.message : 'no temperature band has 3 running hours yet'); return; }
    const modes = ['heat', 'cool'].filter(m => j.bins.some(b => b.mode === m));
    const label = { heat: 'Heating', cool: 'Cooling' };
    const top = j.bins.reduce((a, b) => b.hours > a.hours ? b : a);
    box.append(h('p', { class: 'answer' }, 'Around ' + top.from_f + ' to ' + (top.from_f + 5) + '\u00A0°F outdoors it draws about ', ...big(top.watts, 0, 'W'), ' while ' + label[top.mode].toLowerCase() + '.'));
    chart(box, {
      legend: { top: 0 }, grid: { left: 60, right: 16, top: 34, bottom: 40 },
      xAxis: { type: 'value', scale: true, name: 'outdoor °F', nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'W' },
      series: modes.map(m => ({ name: label[m], type: 'line', itemStyle: { color: m === 'heat' ? '#D9412B' : T.action },
        data: j.bins.filter(b => b.mode === m).map(b => [b.from_f + 2.5, Math.round(b.watts)]) })),
    }, 'Average running watts against outdoor temperature');
    box.append(h('details', {}, h('summary', {}, 'Numbers behind the chart'), table('Running draw by outdoor temperature', ['Outdoor °F', 'Mode', 'Average W', 'Hours'],
      j.bins.map(b => [b.from_f + ' to ' + (b.from_f + 5), label[b.mode], num(b.watts, 0), b.hours]))));
  }

  function expected(j) {
    const box = $('pw-expected'), x = j.expected;
    box.replaceChildren();
    if (!x || !x.ok) { box.append(h('p', { class: 'waiting' }, x ? x.message : 'No estimate yet.')); return; }
    const span = r => Math.round(r.high) > Math.round(r.low) ? num(r.low, 0) + ' to ' + num(r.high, 0) : num(r.full, 0);
    if (x.now) box.append(h('p', { class: 'answer' }, 'Estimate at ' + num(x.now.temp, 0) + '\u00A0°F, the latest outdoor temperature: ', h('span', { class: 'num' }, span(x.now)), h('span', { class: 'unit' }, 'W'), ' while heating.'));
    if (!x.measured) box.append(h('p', { class: 'waiting' }, 'No heating has been measured long enough to compare yet.'));
    else if (x.above) box.append(h('p', { class: 'status-caution' }, 'At some temperatures it drew more than the estimate for its highest speed. Worth a look (filter, outdoor coil) or a word with a technician; it is not a diagnosis.'));
    else box.append(h('p', { class: 'status-ok' }, 'It has not drawn more than the estimate suggests.'));
    box.append(table('Estimate from the certified ratings beside measured watts, heating', ['Outdoor °F', 'Estimate, W', 'Estimate at full output, W', 'Measured while running, W', 'Measured in non-stop hours, W', 'Above estimate?'],
      x.rows.map(r => [r.from_f == null ? String(r.at_f) : r.from_f + ' to ' + (r.from_f + 5), span(r), num(r.full, 0),
        r.watts == null ? '–' : num(r.watts, 0) + ' (' + r.hours + '\u00A0h)', r.hard_watts == null ? '–' : num(r.hard_watts, 0) + ' (' + r.hard_hours + '\u00A0h)', r.watts == null ? '–' : r.above ? 'Yes' : 'No'])));
    if (x.measured && !x.includes_fan) box.append(h('p', { class: 'details' }, 'The estimate includes the indoor fan; your monitor measures only the heat pump circuit, so the measured figures read a little low against it.'));
  }

  function load(j) {
    const box = $('pw-load'), l = j.load;
    box.replaceChildren();
    if (!l || !l.ok) { waiting(box, l ? l.message : 'no power readings yet'); return; }
    box.append(h('p', { class: 'answer' }, 'It ran below half of its own maximum ', ...big(l.below_half_share * 100, 0, '%'), ' of the running time.'));
    chart(box, {
      grid: { left: 52, right: 16, top: 30, bottom: 40 },
      xAxis: { type: 'category', data: l.bands.map(b => b.from_pct + '–' + (b.from_pct + 10) + '%'), name: 'share of maximum draw', nameLocation: 'middle', nameGap: 26 },
      yAxis: { type: 'value', name: '% of time' },
      series: [{ name: '% of running time', type: 'bar', itemStyle: { color: T.action }, data: l.bands.map(b => +(b.share * 100).toFixed(1)) }],
    }, 'Share of running time at each level of power draw');
    box.append(h('p', { class: 'details' }, 'The maximum is the unit’s own observed one, ' + num(l.max_w, 0) + '\u00A0W (not a rating), over ' + num(l.running_h, 0) + ' running hours.'));
  }

  // heating always; cooling once it has a fit, or once cooling has run so its reason is worth saying
  function baseline(j) {
    const box = $('pw-base'), c = j.baseline_cool;
    box.replaceChildren();
    energy(box, j.baseline, false);
    if (c && (c.ok || c.ran > 0)) energy(box, c, true);
  }

  function energy(box, b, cooling) {
    const what = cooling ? 'Cooling' : 'Heating';
    if (!b || !b.ok) { waiting(box, b ? b.message : 'no power readings yet'); return; }
    const iv = b.kwh_per_dd_interval;
    box.append(h('p', { class: 'answer' }, what + ': ' + (b.early ? 'early estimate, about ' : 'about '), ...big(b.kwh_per_dd, 2, 'kWh'), ' for each °F-day'
      + (iv ? ' (90% range ' + num(iv[0], 2) + ' to ' + num(iv[1], 2) + ')' : '') + ', from ' + b.n + ' days, ', gradeOf(b), '.'));
    const xs = b.points.map(p => p.out_mean), lo = Math.min(...xs), hi = Math.max(...xs);
    const fit = [];
    for (let i = 0; i <= 40; i++) { const t = lo + (hi - lo) * i / 40; fit.push([t, b.base_kwh + b.kwh_per_dd * Math.max(0, cooling ? t - b.balance_point : b.balance_point - t)]); }
    chart(box, {
      tooltip: { trigger: 'item', confine: true }, legend: { top: 0 }, grid: { left: 52, right: 16, top: 34, bottom: 40 },
      xAxis: { type: 'value', scale: true, name: 'mean outdoor °F', nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', name: 'kWh a day' },
      series: [
        { name: 'Measured day', type: 'scatter', itemStyle: { color: T.ink2 }, data: b.points.map(p => [p.out_mean, +p.kwh.toFixed(2)]) },
        { name: 'Fitted', type: 'line', showSymbol: false, itemStyle: { color: T.action }, data: fit },
      ],
    }, what + ' days: daily kWh against mean outdoor temperature with the fitted line');
  }

  function rising(j) {
    const box = $('pw-rising');
    box.replaceChildren();
    const sides = [['heating', j.rising], ['cooling', j.rising_cool]].filter(([, r], i) => i === 0 || (r && r.ok));
    for (const [what, r] of sides) {
      if (!r || !r.ok) { waiting(box, r ? r.message : 'no power readings yet'); continue; }
      const iv = r.interval;
      box.append(h('p', { class: 'answer' }, h('span', { class: r.rising ? 'status-caution' : 'status-ok' }, r.rising ? 'Yes, it looks that way. ' : 'No clear sign of it. '),
        'When ' + what + ', the draw at the same outdoor temperature differs by ', ...big(r.change_pct, 0, '%'), ' (90% range ' + num(iv[0], 0) + ' to ' + num(iv[1], 0) + ').'),
      h('p', { class: 'details' }, r.recent_days + ' days from ' + day(r.recent_from) + ' to ' + day(r.recent_to) + ', against ' + r.baseline_days + ' days from ' + day(r.baseline_from) + ' to ' + day(r.baseline_to) + '.'));
    }
  }

  function idle(j) {
    const box = $('pw-idle'), rows = Object.entries(j.standby);
    box.replaceChildren();
    if (!rows.length) { waiting(box, 'no idle readings from the heat pump or air handler in the last 30 days'); return; }
    box.append(h('ul', { class: 'tool-list' }, rows.map(([c, s]) => h('li', {}, NAME[c] + ': ', ...big(s.watts, 0, 'W'),
      ' while idle; ' + num(s.kwh, 1) + '\u00A0kWh over the ' + num(s.hours, 0) + ' idle hours measured in the last 30 days.'))));
  }

  function renderAll(j) {
    lastData = j;
    T = tokens();
    disposeCharts();
    answer(j); days(j); months(j); temperature(j); expected(j); load(j); baseline(j); rising(j); idle(j);
  }

  window.addEventListener('hvac:themechange', () => {
    if (lastData) renderAll(lastData);
  });

  async function main() {
    const r = await fetch('/api/power');
    if (r.status === 401) { location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search)); return; }
    if (!r.ok) throw new Error('the power readings could not be read (HTTP ' + r.status + ')');
    const j = await r.json();
    if (!j.monitor) {
      let alreadyReloaded = false;
      try { alreadyReloaded = sessionStorage.getItem(RELOAD_FLAG) === '1'; } catch (e) { /* ignore */ }
      if (!alreadyReloaded) {
        try { sessionStorage.setItem(RELOAD_FLAG, '1'); } catch (e) { /* ignore */ }
        window.location.reload();
        return;
      }
      try { sessionStorage.removeItem(RELOAD_FLAG); } catch (e) { /* ignore */ }
      $('pw-status').replaceChildren(h('p', { class: 'waiting' }, 'No power monitor is connected for this heat pump yet. Add one on the ', h('a', { href: '/setup' }, 'Setup'), ' page.'));
      return;
    }
    try { sessionStorage.removeItem(RELOAD_FLAG); } catch (e) { /* ignore */ }
    renderAll(j);
  }
  main().catch(err => {
    $('pw-status').replaceChildren(h('p', { class: 'status-problem' }, 'This page could not load: ' + err.message + '. Reload the page to try again.'));
  });
})();
