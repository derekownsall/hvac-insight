/* Equipment page. Text goes in with textContent only. */
'use strict';
(function () {
  const Core = window.HVACCore || {};
  const TZ = document.body.dataset.tz || 'UTC';
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v === true ? '' : v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const ok = v => typeof v === 'number' && isFinite(v);
  const num = (v, d) => ok(v) ? v.toFixed(d).replace('-', '−') : '–';
  const span = (cls, text) => h('span', { class: cls }, text);
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const dayFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const day = iso => { try { return dayFmt.format(new Date(String(iso).slice(0, 10) + 'T00:00:00Z')); } catch (e) { return iso; } };
  const todayInTz = () => Core.todayLocal ? Core.todayLocal(TZ) : new Intl.DateTimeFormat('en-CA', { timeZone: TZ }).format(new Date());
  const toast = (msg, kind) => { if (Core.toast) Core.toast(msg, kind); };
  const redirectLogin = () => {
    location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
    return new Promise(() => {});
  };
  const CONF_LABEL = { A: 'high confidence', B: 'good confidence', C: 'rough estimate', D: 'low confidence', insufficient: 'low confidence' };
  const gradeOf = r => h('span', {
    class: 'grade grade-' + r.grade,
    title: 'How reliable this estimate is — not a grade of your house or heat pump (n = ' + r.n + ').',
  }, h('span', { class: 'g-plain' }, CONF_LABEL[r.grade] || 'rough estimate'), h('span', { class: 'g-tech' }, r.grade === 'insufficient' ? 'fit: insufficient' : 'fit grade ' + r.grade));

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

  function isDark() {
    const t = document.documentElement.dataset.theme;
    if (t === 'dark') return true;
    if (t === 'light') return false;
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  // colors from the page's tokens when the stylesheet defines them; clean defaults otherwise
  function palette() {
    const dark = isDark();
    const root = getComputedStyle(document.documentElement);
    const pick = (name, light, darkv) => root.getPropertyValue(name).trim() || (dark ? darkv : light);
    return {
      ink: pick('--ink', '#1E2A36', '#E3E8EE'),
      ink2: pick('--ink-2', '#5B6878', '#98A4B3'),
      rule: pick('--rule', '#CBD3DC', '#2C3642'),
      action: pick('--action', '#2F6FA6', '#7DB2E3'),
      problem: pick('--problem', '#B3261E', '#FF8A80'),
      cold: '#7A1F7E',
      warm: '#D9412B', // the thermal scale, for temperature series
    };
  }
  let C = palette();

  function themed(option) {
    const axis = a => Object.assign({}, a, {
      axisLabel: { color: C.ink2 },
      nameTextStyle: { color: C.ink2 },
      axisLine: { lineStyle: { color: C.rule } },
      splitLine: { show: a.type !== 'time', lineStyle: { color: C.rule } },
    });
    return Object.assign({}, option, {
      textStyle: { color: C.ink },
      legend: option.legend && Object.assign({ textStyle: { color: C.ink } }, option.legend),
      xAxis: axis(option.xAxis),
      yAxis: axis(option.yAxis),
    });
  }
  function chart(holder, option, label) {
    const box = h('div', { class: 'figure chart short tool-chart', role: 'img', 'aria-label': label });
    holder.append(box);
    const c = echarts.init(box);
    charts.push(c);
    c.setOption(themed(option));
  }
  const waiting = (box, text) => box.append(h('p', { class: 'waiting' }, (/^not enough data/i.test(text) ? cap(text) : 'Not enough data yet: ' + text) + '.'));
  const markLines = markers => ({
    silent: true, symbol: 'none', lineStyle: { type: 'dashed', color: C.ink2 },
    label: { formatter: p => p.data.name, position: 'insideEndTop', color: C.ink2 },
    data: markers.map(m => ({ xAxis: m.date, name: m.category === 'filter_change' ? 'filter' : 'maintenance' })),
  });
  const alarmPoints = (alarms, series, valueAt) => alarms.filter(a => a.series === series && a.method === 'bocpd')
    .map(a => ({ name: 'change', coord: [a.date, valueAt(a.date)] })).filter(p => p.coord[1] != null);

  // the answer: one sentence from whichever signs exist
  function status(j) {
    const r = j.result;
    if (!r.ok) return [h('p', { class: 'waiting' }, cap(r.message || 'not enough data yet') + '. The checks fill in as heating or cooling days, setbacks and thermal-model fits accumulate.')];
    const v = r.values;
    const change = (p, what) => !ok(p) ? null : Math.abs(p) < 3 ? what + ' is about the same as at the start'
      : what + ' is ' + num(Math.abs(p), 0) + '% ' + (p < 0 ? 'lower' : 'higher') + ' than at the start';
    const parts = [change(v.recovery_change_pct, 'recovery after setbacks'), change(v.q17_change_pct, 'delivery at 17\u00A0°F'),
      change(v.cool_recovery_change_pct, 'cooling back down after a raised setting'), change(v.cool_q95_change_pct, 'cooling at 95\u00A0°F')].filter(Boolean);
    const out = [];
    const drop = [v.recovery_change_pct, v.q17_change_pct, v.cool_recovery_change_pct, v.cool_q95_change_pct].some(p => ok(p) && p <= -10);
    if (parts.length) {
      out.push(h('p', { class: 'answer' }, (drop ? 'Possibly not: ' : 'Yes, as far as the data shows: ') + parts.join(', and ') + ' (', gradeOf(r), ', ' + r.n + ' points).'));
    } else {
      out.push(h('p', { class: 'answer' }, 'Not known yet: there is no earlier period to compare against (', gradeOf(r), ').'));
    }
    const facts = [];
    if (ok(v.recovery_latest)) facts.push(h('li', {}, 'Latest week: the house recovered ', span('num', num(v.recovery_latest, 2)), span('unit', ' °F an hour'), ' at 30\u00A0°F outdoors.'));
    if (ok(v.q17_latest)) {
      const iv = r.intervals.q17_latest;
      facts.push(h('li', {}, 'Delivery at 17\u00A0°F: ' + num(v.q17_latest, 2) + ' (relative)' + (iv ? ', range ' + num(iv[0], 2) + ' to ' + num(iv[1], 2) : '') + '.'));
    }
    if (ok(v.short_cycles_per_day)) facts.push(h('li', {}, 'About ' + num(v.short_cycles_per_day, 1) + ' short cycles a day.'));
    if (ok(v.cool_recovery_latest)) facts.push(h('li', {}, 'Latest cooling week: the house cooled back down ', span('num', num(v.cool_recovery_latest, 2)), span('unit', ' °F an hour'), ' at 85\u00A0°F outdoors.'));
    if (ok(v.cool_q95_latest)) {
      const iv = r.intervals.cool_q95_latest;
      facts.push(h('li', {}, 'Cooling at 95\u00A0°F: ' + num(v.cool_q95_latest, 2) + ' (relative)' + (iv ? ', range ' + num(iv[0], 2) + ' to ' + num(iv[1], 2) : '') + '.'));
    }
    if (ok(v.cool_short_cycles_per_day)) facts.push(h('li', {}, 'About ' + num(v.cool_short_cycles_per_day, 1) + ' short cooling cycles a day.'));
    if (facts.length) out.push(h('ul', { class: 'tool-list' }, facts));
    return out;
  }

  function alarms(j) {
    const box = document.getElementById('eq-alarms');
    box.replaceChildren();
    if (!j.result.ok) return;
    if (!j.alarms.length) { box.append(h('p', { class: 'status-ok' }, 'No change alarms.')); return; }
    box.append(...j.alarms.map(a => h('p', { class: a.direction === 'down' ? 'status-caution' : '' },
      cap(j.series_labels[a.series] || a.series) + ': a ' + (a.direction === 'down' ? 'drop' : 'rise') + ' around ' + day(a.date) + ' (' + a.method.toUpperCase() + '), noticed ' + day(a.detected) + '.' +
      (a.direction !== 'down' ? ' A rise is shown for information only; it is never sent as an alert.'
        : a.series.startsWith('cool_') ? ' Check the filter and both coils.' : ' Check the filter and the outdoor coil.'))));
  }

  // one season's data and wording; the three checks below draw either
  const seasons = j => ({
    heat: {
      id: 'eq-', series: '', data: j, refOut: '30\u00A0°F', none: 'heating', short: 'heating',
      temps: [['q_at_17', 'At 17 °F', 'cold'], ['q_at_47', 'At 47 °F', 'warm']], mild: 'above 45\u00A0°F',
    },
    cool: {
      id: 'eq-cool-', series: 'cool_', data: j.cooling, refOut: '85\u00A0°F', none: 'cooling', short: 'cooling',
      temps: [['q_at_82', 'At 82 °F', 'action'], ['q_at_95', 'At 95 °F', 'warm']], mild: 'below 80\u00A0°F',
    },
  });
  const hasData = d => d.recovery.length > 0 || d.capacity.length > 0 || !!(d.cycle_health && d.cycle_health.cycles);

  function recovery(j, s) {
    const box = document.getElementById(s.id + 'recovery'), data = s.data.recovery, key = s.series + 'recovery';
    box.replaceChildren();
    if (!data.length) { waiting(box, j.refusals[key] || 'no weekly recovery index yet'); return; }
    const rows = data, at = d => (rows.find(r => r.week === d) || {}).index;
    chart(box, {
      animation: false, tooltip: { trigger: 'axis' }, grid: { left: 52, right: 16, top: 16, bottom: 28 },
      xAxis: { type: 'time' }, yAxis: { type: 'value', scale: true, name: '°F/h' },
      series: [
        { name: 'low', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false }, data: rows.map(r => [r.week, r.lo]) },
        { name: '90% range', type: 'line', stack: 'band', symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { valueFormatter: (v, i) => rangeText(rows[i].lo, rows[i].hi) }, areaStyle: { opacity: 0.15, color: C.action }, data: rows.map(r => [r.week, r.lo != null && r.hi != null ? r.hi - r.lo : null]) },
        { name: 'Recovery at ' + s.refOut, type: 'line', data: rows.map(r => [r.week, r.index]), itemStyle: { color: C.action }, lineStyle: { color: C.action },
          markLine: markLines(j.markers), markPoint: { symbol: 'pin', itemStyle: { color: C.problem }, data: alarmPoints(j.alarms, key, at) } },
      ],
    }, 'Weekly ' + s.short + ' recovery speed after setbacks, °F per hour at ' + s.refOut);
    if (j.refusals[key + '_trend']) box.append(h('p', { class: 'details' }, 'Change detection: ' + j.refusals[key + '_trend'] + '.'));
  }

  function capacity(j, s) {
    const box = document.getElementById(s.id + 'capacity'), key = s.series + 'capacity';
    box.replaceChildren();
    if (!s.data.capacity.length) { waiting(box, j.refusals[key] || 'the thermal model has no fitted window yet'); return; }
    const [[a, aName, aColor], [b, bName, bColor]] = s.temps;
    const rows = s.data.capacity, band = (k, color, label) => [
      { name: k + ' low', type: 'line', stack: k, symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { show: false }, data: rows.map(r => [r.t, r[k + '_lo']]) },
      { name: label + ', 90% range', type: 'line', stack: k, symbol: 'none', lineStyle: { opacity: 0 }, tooltip: { valueFormatter: (v, i) => rangeText(rows[i][k + '_lo'], rows[i][k + '_hi']) }, areaStyle: { opacity: 0.12, color }, data: rows.map(r => [r.t, r[k + '_lo'] != null && r[k + '_hi'] != null ? r[k + '_hi'] - r[k + '_lo'] : null]) },
    ];
    chart(box, {
      animation: false, tooltip: { trigger: 'axis' }, legend: { data: [aName, bName], top: 0 }, grid: { left: 52, right: 16, top: 30, bottom: 28 },
      xAxis: { type: 'time' }, yAxis: { type: 'value', scale: true, name: '°F/h' },
      series: [...band(a, C[aColor], aName), ...band(b, C[bColor], bName),
        { name: aName, type: 'line', data: rows.map(r => [r.t, r[a]]), itemStyle: { color: C[aColor] }, lineStyle: { color: C[aColor] } },
        { name: bName, type: 'line', data: rows.map(r => [r.t, r[b]]), itemStyle: { color: C[bColor] }, lineStyle: { color: C[bColor] }, markLine: markLines(j.markers) }],
    }, 'Heat-pump ' + s.short + ' output ' + aName.toLowerCase() + ' and ' + bName.toLowerCase() + ' per thermal-model window');
    if (rows.some(r => r.anchored)) {
      const last = rows[rows.length - 1];
      box.append(h('p', { class: 'details' }, 'Tied to the rated capacities, the newest window gives about ' + num(last.btuh_at_17, 0) + ' BTU/h at 17\u00A0°F and ' + num(last.btuh_at_47, 0) + ' BTU/h at 47\u00A0°F. That scaling assumes the heat pump meets its rating in long cold runs, so it cannot show a loss by itself.'));
    }
    if (j.refusals[key + '_trend']) box.append(h('p', { class: 'details' }, 'Change detection: ' + j.refusals[key + '_trend'] + '.'));
  }

  function cycles(j, s) {
    const box = document.getElementById(s.id + 'cycles'), c = s.data.cycle_health;
    box.replaceChildren();
    if (!c || !c.cycles) { waiting(box, j.refusals[s.series + 'cycles'] || 'no complete ' + s.none + ' cycles yet'); return; }
    box.append(h('p', { class: 'answer' }, span('num', num(c.short_per_day, 1)), ' short cycles a day (under ' + num(c.short_threshold_min, 0) + ' minutes): '
      + c.short_cycles + ' of ' + c.cycles + ' ' + s.short + ' cycles on ' + c.days + ' days. ' + c.long_mild_runs + ' ran over 2 hours with the outdoor temperature ' + s.mild + '.'));
    const extras = [];
    if (ok(c.cycles_per_hour)) extras.push(num(c.cycles_per_hour, 2) + ' cycles per run-hour');
    if (ok(c.share_under_10min)) extras.push(num(c.share_under_10min * 100, 0) + '% under 10\u00A0min');
    if (ok(c.short_off_count)) extras.push(c.short_off_count + ' short off-times (< 5\u00A0min)');
    if (ok(c.run_length_p10_min) && ok(c.run_length_p50_min) && ok(c.run_length_p90_min)) {
      extras.push('typical run length p10 ' + num(c.run_length_p10_min, 0) + ' / median ' + num(c.run_length_p50_min, 0) + ' / p90 ' + num(c.run_length_p90_min, 0) + '\u00A0min');
    }
    if (extras.length) box.append(h('p', { class: 'details' }, extras.join(' · ') + '.'));
    const days = Object.entries(c.short_by_day);
    if (days.length > 1 && days.some(([, n]) => n > 0)) {
      chart(box, {
        animation: false, tooltip: { trigger: 'axis' }, grid: { left: 40, right: 16, top: 16, bottom: 28 },
        xAxis: { type: 'time' }, yAxis: { type: 'value', name: 'short cycles', minInterval: 1 },
        series: [{ name: 'Short cycles a day', type: 'bar', data: days, itemStyle: { color: C.ink2 }, markLine: markLines(j.markers) }],
      }, 'Short ' + s.short + ' cycles per day');
    }
    box.append(h('div', { class: 'table-scroll details' }, h('table', { class: 'table' },
      h('caption', {}, 'Cycle length by outdoor temperature, minutes'),
      h('thead', {}, h('tr', {}, ['Outdoor °F', 'Cycles', 'Mean', 'Median', '10th pct', '90th pct'].map(x => h('th', { scope: 'col' }, x)))),
      h('tbody', {}, c.length_by_band.map(b => h('tr', {}, h('th', { scope: 'row' }, b.band), h('td', {}, b.n), h('td', {}, num(b.mean_min, 0)), h('td', {}, num(b.median_min, 0)), h('td', {}, num(b.p10_min, 0)), h('td', {}, num(b.p90_min, 0))))))));
  }

  function defrost(j) {
    const box = document.getElementById('eq-defrost'), d = j.defrost;
    box.replaceChildren();
    if (!d || !d.heating_cycles) { waiting(box, j.refusals.cycles || 'no complete heating cycles yet'); return; }
    const label = d.defrost_possible ? ' possibly show defrosting (low confidence): ' : ' look like defrosting: ';
    box.append(h('p', { class: 'answer' }, span('num', num(d.share_pct, 1)), span('unit', '%'), ' of heating cycles' + label + d.cycles + ' of ' + d.heating_cycles + '.'),
      h('p', { class: 'details' }, d.note || 'Detected from a mid-run indoor dip and recovery while estimated outdoor coil temperature is below 32\u00A0°F and the dew point. Informational only, not a fault.'));
  }

  function renderFilter(j) {
    const box = document.getElementById('eq-filter'), f = j.filter_status;
    if (!box || !f) return;
    box.replaceChildren();
    const btn = h('button', { type: 'button', class: 'btn small' }, 'Log filter change today');
    const msg = h('span', { class: 'more', role: 'status' });
    btn.addEventListener('click', async () => {
      btn.disabled = true;
      msg.textContent = 'Saving…';
      try {
        const today = todayInTz();
        const res = await fetch('/api/log', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ date: today, category: 'filter_change', title: 'Air filter replaced', details: 'Logged from Equipment tracker.' }),
        });
        if (res.status === 401) return redirectLogin();
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error((body && body.detail) || ('HTTP ' + res.status));
        }
        toast('Filter change logged for ' + today + '.', 'ok');
        await main();
      } catch (err) {
        msg.textContent = 'Could not save: ' + err.message;
        toast('Could not save filter change: ' + err.message, 'error');
        btn.disabled = false;
      }
    });
    if (!f.tracked) {
      box.append(
        h('p', { class: 'details' }, 'No filter change logged yet. Log your latest change to track runtime hours (reminder at ' + num(f.interval_hours, 0) + '\u00A0h or ' + num(f.interval_days, 0) + ' days).'),
        h('p', { class: 'form-actions' }, btn, msg),
      );
      return;
    }
    const pct = Math.max(f.pct_hours || 0, f.pct_days || 0);
    const cls = f.due ? 'status-problem' : pct >= 80 ? 'status-caution' : 'status-ok';
    const verdict = f.due ? 'Filter change due.' : pct >= 80 ? 'Coming up soon.' : 'On track.';
    box.append(
      h('p', { class: 'answer' }, span(cls, verdict), ' ', span('num', num(f.run_hours, 0)), span('unit', 'h'),
        ' run over ' + num(f.days, 0) + ' days since last change (target ' + num(f.interval_hours, 0) + '\u00A0h / ' + num(f.interval_days, 0) + '\u00A0d).'),
      h('div', { class: 'meter' }, h('div', { class: 'meter-bar' }, h('i', { style: 'width:' + Math.min(100, pct) + '%' }))),
      h('p', { class: 'form-actions' }, btn, msg),
    );
  }

  function renderThermostat(j) {
    const sec = document.getElementById('eq-thermo-sec'), box = document.getElementById('eq-thermo');
    const tc = j.thermostat_config;
    if (!sec || !box) return;
    if (!tc) { sec.hidden = true; return; }
    sec.hidden = false;
    box.replaceChildren();
    for (const tip of (tc.tips || [])) {
      box.append(h('div', { class: 'advisor advisor-caution' }, h('p', { class: 'advisor-head' }, 'Tuning tip'), h('p', { class: 'more' }, tip)));
    }
    if ((tc.items || []).length) {
      box.append(h('div', { class: 'pairs' }, tc.items.map(it => h('div', {},
        h('span', { class: 'label' }, it.label),
        h('span', { class: 'value' }, it.value)))));
    }
    if ((tc.presets || []).length) {
      const txt = tc.presets.map(p => p.name + ' (heat ' + (p.heat_sp || '–') + '° / cool ' + (p.cool_sp || '–') + '°)').join(' · ');
      box.append(h('p', { class: 'details' }, 'Thermostat presets: ' + txt + '.'));
    }
  }

  function renderAll(j) {
    lastData = j;
    C = palette();
    disposeCharts();
    for (const id of ['eq-alarms', 'eq-recovery', 'eq-capacity', 'eq-cycles', 'eq-defrost', 'eq-cool-recovery', 'eq-cool-capacity', 'eq-cool-cycles']) {
      const node = document.getElementById(id);
      if (node) node.replaceChildren();
    }
    document.getElementById('eq-status').replaceChildren(...status(j));
    alarms(j);
    renderFilter(j);
    renderThermostat(j);
    const { heat, cool } = seasons(j);
    const cooling = hasData(cool.data), heating = hasData(j) || !cooling;
    // sections are un-hidden before drawing: a chart needs a visible box to take its size from
    document.getElementById('eq-heating').hidden = !heating;
    document.getElementById('eq-cooling').hidden = !cooling;
    document.getElementById('eq-no-cooling').hidden = cooling;
    if (heating) { recovery(j, heat); capacity(j, heat); cycles(j, heat); defrost(j); }
    if (cooling) { recovery(j, cool); capacity(j, cool); cycles(j, cool); }
  }

  window.addEventListener('hvac:themechange', () => {
    if (lastData) renderAll(lastData);
  });

  async function main() {
    const r = await fetch('/api/equipment');
    if (r.status === 401) return redirectLogin();
    if (!r.ok) throw new Error('the equipment checks could not be read (HTTP ' + r.status + ')');
    const j = await r.json();
    renderAll(j);
  }
  main().catch(err => {
    document.getElementById('eq-status').replaceChildren(h('p', { class: 'status-problem' }, 'This page could not load: ' + err.message + '. Reload the page to try again.'));
  });
})();
