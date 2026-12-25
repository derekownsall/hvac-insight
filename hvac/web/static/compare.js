/* Before/after page. Text goes in with textContent only. */
'use strict';
(function () {
  const Core = window.HVACCore || {};
  const JOB_KEY = 'hvac_compare_job';
  const JOB_MAX_AGE_MS = 30 * 60 * 1000;
  const EST_SECONDS = 180;
  const h = (tag, attrs, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v === true ? '' : v);
    for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : String(kid));
    return e;
  };
  const $ = id => document.getElementById(id);
  const toast = (msg, kind) => { if (Core.toast) Core.toast(msg, kind); };
  const ok = v => typeof v === 'number' && isFinite(v);
  const MINUS = '−';
  const num = (v, d) => ok(v) ? v.toFixed(d).replace('-', MINUS) : '–';
  const signed = (v, d) => ok(v) ? (v > 0 ? '+' : '') + num(v, d) : '–';
  const sig = v => !ok(v) ? '–' : num(v, Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 1 ? 2 : 4);
  const span = (cls, text) => h('span', { class: cls }, text);
  const cap = s => s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  const dayFmt = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const day = iso => { try { return dayFmt.format(new Date(iso + 'T00:00:00Z')); } catch (e) { return iso; } };
  const span2 = p => p ? day(p[0]) + ' to ' + day(p[1]) : '';
  const seasonOf = j => j.season || (j.details && j.details.season) || 'heating';
  const CONF_LABEL = { A: 'high confidence', B: 'good confidence', C: 'rough estimate', D: 'low confidence', insufficient: 'low confidence' };
  const gradeOf = r => h('span', {
    class: 'grade grade-' + r.grade,
    title: 'How reliable this estimate is — not a grade of your house or heat pump (n = ' + r.n + ').',
  }, h('span', { class: 'g-plain' }, CONF_LABEL[r.grade] || 'rough estimate'), h('span', { class: 'g-tech' }, r.grade === 'insufficient' ? 'fit: insufficient' : 'fit grade ' + r.grade));
  const redirectLogin = () => { location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search)); return new Promise(() => {}); };

  const PLAIN_LABEL = {
    k_ua: 'Heat loss through walls and roof',
    k_inf: 'Air leakage per mph of wind',
    tau_h: 'Thermal mass (hours to drift)',
    q0: 'Heat-pump output',
    a_n: 'Sun through north windows',
    a_e: 'Sun through east windows',
    a_s: 'Sun through south windows',
    a_w: 'Sun through west windows',
    a_roof: 'Sun on the roof',
  };

  function paramCells(p, season) {
    const plain = (p === 'q0' && season === 'cooling') ? 'Heat the heat pump removes' : (PLAIN_LABEL[p] || p.replace(/_/g, ' '));
    return [
      h('span', { class: 'g-plain' }, plain),
      h('span', { class: 'g-tech' }, plain + ' (' + p + ')'),
    ];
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
    };
  }

  let chart = null;
  let resizeHooked = false;
  let entries = [];
  let lastChartRows = null;
  let lastChartSeason = 'heating';

  function saveJob(jobId, started) {
    try { sessionStorage.setItem(JOB_KEY, JSON.stringify({ job: jobId, started })); } catch (e) { /* storage disabled */ }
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

  function clear() {
    for (const id of ['cmp-answer', 'cmp-status', 'cmp-headline', 'cmp-notes', 'cmp-params', 'cmp-caveats']) $(id).replaceChildren();
    $('cmp-caveats').hidden = true;
    lastChartRows = null;
    if (chart && !(chart.isDisposed && chart.isDisposed())) chart.clear();
    $('cmp-chart').hidden = true;
    $('cmp-chart-empty').hidden = false;
  }

  // "after "Sealed the attic bypasses" on Mar 15, 2027" or "from Jan 4 … to Mar 16 …"
  function what(d) {
    if (d.log_id != null) {
      const e = entries.find(x => Number(x.id) === Number(d.log_id));
      return 'after ' + (e ? '“' + e.title + '”' : 'the house-log entry') + ' on ' + day(d.log_date || (e && e.date));
    }
    const p = d.periods;
    return p ? 'between ' + span2(p.before) + ' and ' + span2(p.after) : 'between the two periods';
  }

  // the headline: the saving, its range and what it means, in one sentence
  function answer(j, d) {
    const season = seasonOf(j);
    const s = j.values.savings_pct, iv = j.intervals.savings_pct;
    const model = d.method === 'thermal model';
    const fell = s >= 0;
    const mag = Math.abs(s);
    let range = '';
    if (iv) {
      const lo = fell ? iv[0] : -iv[1], hi = fell ? iv[1] : -iv[0];
      range = lo >= 0 ? ' (' + num(lo, 0) + '–' + num(hi, 0) + '%)'
        : ' (anywhere from a ' + num(-lo, 0) + '% ' + (fell ? 'rise' : 'fall') + ' to a ' + num(hi, 0) + '% ' + (fell ? 'fall' : 'rise') + ')';
    }
    const sure = iv && (iv[0] > 0 || iv[1] < 0);
    const p = h('p', { class: 'answer' },
      cap(season) + ' need ' + (fell ? 'fell' : 'rose') + ' about ', span('num', num(mag, 0)), span('unit', '%'), range + ' ' + what(d) + ' — ',
      model ? 'the thermal model accounts for sun, wind and the setpoints.'
        : 'from the statistical baseline, which accounts for outdoor temperature, wind and sun' + (d.model_note ? ' (the thermal model could not be used)' : '') + '.');
    const out = [p];
    if (!iv) out.push(h('p', { class: 'waiting' }, cap(d.interval_note || 'no range could be computed for this saving') + '.'));
    else if (!sure) out.push(h('p', { class: 'status-caution' }, 'The range includes no change at all, so this is not clearly different from zero.'));
    const key = 'normal_year_' + season + '_hours_change';
    const nyh = j.values[key];
    if (ok(nyh)) {
      const niv = j.intervals[key];
      let r = '';
      if (niv) {
        const a = [Math.abs(niv[0]), Math.abs(niv[1])].sort((x, y) => x - y);
        r = (niv[0] <= 0) === (niv[1] <= 0) ? ' (' + num(a[0], 0) + '–' + num(a[1], 0) + ')' : ' (anywhere from ' + num(-niv[0], 0) + ' fewer to ' + num(niv[1], 0) + ' more)';
      }
      out.push(h('p', { class: 'answer-more' }, 'In a typical weather year that is about ', span('num', num(Math.abs(nyh), 0)),
        (nyh <= 0 ? ' fewer ' : ' more ') + season + ' hours' + r + '.'));
      if (season === 'cooling') out.push(coolingCost(nyh, j.rate));
      else if (window.Costs) out.push(window.Costs.line(nyh));
    }
    return out;
  }

  // dollars beside a change in cooling hours; the server sends the rate only with a price and a power draw
  function coolingCost(hours, rate) {
    if (!rate) return null;
    const dollars = Math.round(Math.abs(hours) * rate.per_hour);
    return h('p', { class: 'more' }, 'At $' + rate.price.toFixed(3) + ' per kWh that is about $' + dollars.toLocaleString('en-US')
      + (hours <= 0 ? ' less' : ' more') + ' a year' + (rate.rough ? ' (a rough estimate: the power draw comes from the certified rating).' : '.'));
  }

  function refusalText(j, d) {
    const season = seasonOf(j);
    const out = [h('p', { class: 'waiting' }, cap(j.failed ? 'the comparison failed: ' + (j.message || 'no reason was given') : (j.message || 'the comparison was refused')) + '.')];
    const u = d.usable_days;
    if (u) {
      const need = 14;
      const bits = [];
      if (u.before < need) bits.push('the before period has ' + u.before);
      if (u.after < need) bits.push('the after period has ' + u.after);
      out.push(h('p', { class: 'waiting' }, bits.length
        ? 'Each side needs ' + need + ' usable ' + season + ' days; ' + bits.join(' and ') + '. Pick longer periods or wait for more ' + season + ' days.'
        : 'Usable ' + season + ' days: ' + u.before + ' before and ' + u.after + ' after.'));
    }
    if (d.config_changes && d.config_changes.length) {
      out.push(h('p', { class: 'waiting' }, 'Thermostat configuration changes inside the periods: ' + d.config_changes.map(c => day(c.date) + ' (' + c.field + ')').join(', ') + '. Pick periods that do not include them.'));
    }
    if (d.before_range_f) {
      out.push(h('p', { class: 'waiting' }, 'The before period ran from ' + num(d.before_range_f[0], 0) + ' to ' + num(d.before_range_f[1], 0) + '\u00A0°F outdoors'
        + (d.days_outside != null ? '; ' + d.days_outside + ' after day(s) fall outside that' : '') + '. Pick a before period with colder or milder days to match.'));
    }
    return out;
  }

  function crossCheck(j, d) {
    const season = seasonOf(j);
    const row = (label, v, iv) => h('tr', {}, h('th', { scope: 'row' }, label), h('td', {}, signed(v, 1) + '%'),
      h('td', {}, iv ? signed(iv[0], 1) + ' to ' + signed(iv[1], 1) + '%' : '–'));
    const rows = [];
    if (d.method === 'thermal model') rows.push(row('Thermal model (the headline)', j.values.savings_pct_model, j.intervals.savings_pct_model));
    rows.push(row('Statistical baseline (runtime against outdoor temperature, wind and sun)', j.values.savings_pct_statistical, j.intervals.savings_pct_statistical));
    const per = d.method === 'thermal model'
      ? ['Per day: ' + num(j.values.model_actual_min_per_day, 0) + '\u00A0min of ' + season + ' against ' + num(j.values.model_expected_min_per_day, 0)
        + '\u00A0min the old house would have needed, over ' + (d.model ? d.model.days : '–') + ' days.']
      : ['Per day: ' + num(j.values.actual_min_per_day, 0) + '\u00A0min of ' + season + ' against ' + num(j.values.predicted_min_per_day, 0)
        + '\u00A0min expected with the old house. Baseline ', gradeOf(j), ', ' + j.n + ' days before, ' + (d.usable_days ? d.usable_days.after_with_weather : '–') + ' after.'];
    const ny = d.normal_year || {};
    return [
      h('table', { class: 'table' }, h('caption', {}, 'Both estimates of the saving (positive is less ' + season + '; ranges are 90% intervals)'),
        h('thead', {}, h('tr', {}, ['Estimate', 'Saving', 'Range'].map(x => h('th', { scope: 'col' }, x)))), h('tbody', {}, rows)),
      h('p', {}, ...per),
      ok(j.values['normal_year_' + season + '_hours_change'])
        ? h('p', {}, 'The typical-year figure comes from ' + (ny.method === 'thermal model' ? 'both thermal models run through the typical weather year.' : 'the two periods’ statistical baselines.'))
        : h('p', { class: 'waiting' }, 'No typical-year figure: ' + (d.normal_year_note || 'not available') + '.'),
    ];
  }

  function weatherLine(w) {
    if (!w || !w.out_mean) return null;
    const f = (k, dg, u) => w[k] ? num(w[k].before, dg) + '\u00A0' + u + ' before and ' + num(w[k].after, dg) + '\u00A0' + u + ' after' : '–';
    return h('p', {}, 'Mean weather: outdoors ' + f('out_mean', 1, '°F') + '; sun ' + f('sun_kwh', 1, 'kWh/m² a day') + '; wind ' + f('wind_mean', 1, 'mph')
      + (w.dew_point && ok(w.dew_point.before) && ok(w.dew_point.after) ? '; dew point (how muggy) ' + f('dew_point', 0, '°F') : '') + '.');
  }

  // a response holds one season's comparison, and a second one in j.other when the periods have both
  function render(j) {
    clear();
    const both = [j, j.other].filter(Boolean);
    const ans = $('cmp-answer');
    for (const r of both) {
      if (both.length > 1 && !r.ok) ans.append(h('p', { class: 'waiting' }, cap(seasonOf(r)) + ':'));
      ans.append(...(r.ok ? answer(r, r.details || {}) : refusalText(r, r.details || {})));
    }
    if (both.length > 1 && both.some(r => r.ok)) {
      const buttons = both.filter(r => r.ok).map(r => h('button', { type: 'button', class: 'btn', 'data-season': seasonOf(r) }, cap(seasonOf(r))));
      const press = season => { for (const b of buttons) b.setAttribute('aria-pressed', b.dataset.season === season ? 'true' : 'false'); };
      for (const b of buttons) {
        b.addEventListener('click', () => { press(b.dataset.season); show(both.find(r => seasonOf(r) === b.dataset.season)); });
      }
      if (buttons.length > 1) ans.append(h('p', {}, 'Chart and details below for: ', buttons.flatMap(b => [b, ' '])));
      press(seasonOf(j));
    }
    if (j.ok) show(j);
  }

  // the chart, caveats and details of one season
  function show(j) {
    for (const id of ['cmp-status', 'cmp-headline', 'cmp-notes', 'cmp-params', 'cmp-caveats']) $(id).replaceChildren();
    const d = j.details || {};
    const season = seasonOf(j);
    const status = $('cmp-status'), head = $('cmp-headline'), notes = $('cmp-notes'), params = $('cmp-params');
    $('cmp-chart-unit').textContent = cap(season) + ' minutes';
    const cav = $('cmp-caveats');
    for (const c of d.caveats || []) cav.append(h('li', {}, cap(c) + '.'));
    cav.hidden = !cav.children.length;
    status.append(...crossCheck(j, d));
    const wl = weatherLine(d.weather);
    if (wl) notes.append(wl);
    if (d.headline) head.append('Thermal model: ' + d.headline + '.');
    const pc = d.param_changes || {};
    const names = Object.keys(pc);
    if (names.length) {
      params.append(h('table', { class: 'table' }, h('caption', {}, 'Thermal-model parameters before and after'),
        h('thead', {}, h('tr', {}, ['Parameter', 'Before', 'After', 'Change', 'Range'].map(x => h('th', { scope: 'col' }, x)))),
        h('tbody', {}, names.map(p => h('tr', {}, h('th', { scope: 'row' }, ...paramCells(p, season)), h('td', {}, sig(pc[p].before)), h('td', {}, sig(pc[p].after)),
          h('td', {}, signed(pc[p].change_pct, 0) + '%'), h('td', {}, pc[p].interval ? signed(pc[p].interval[0], 0) + ' to ' + signed(pc[p].interval[1], 0) + '%' : '–'))))));
      const w = d.physical_windows;
      if (w) params.append(h('p', {}, 'Fitted on ' + span2(w.before) + ' and ' + span2(w.after) + '.'));
    } else {
      params.append(h('p', { class: 'waiting' }, 'Thermal-model parameters not compared: ' + (d.physical_note || 'there are none to compare') + '.'));
    }
    if (d.interval_note && ok(j.intervals && j.intervals.savings_pct && j.intervals.savings_pct[0])) notes.append(h('p', {}, cap(d.interval_note) + '.'));
    drawChart(d.days || [], season);
  }

  function drawChart(rows, season) {
    const el = $('cmp-chart');
    if (!window.echarts || !rows.length) return;
    lastChartRows = rows;
    lastChartSeason = season;
    el.hidden = false;
    $('cmp-chart-empty').hidden = true;
    const c = palette();
    if (!chart || (chart.isDisposed && chart.isDisposed())) chart = echarts.init(el);
    const pick = (period, key) => rows.filter(r => r.period === period).map(r => [r.date, r[key]]);
    const series = [
      { name: 'Before: what happened', type: 'scatter', symbolSize: 6, color: c.ink2, data: pick('before', 'actual') },
      { name: 'Before: baseline fit', type: 'line', showSymbol: false, color: c.ink2, lineStyle: { type: 'dashed', width: 1 }, data: pick('before', 'predicted') },
      { name: 'After: what happened', type: 'scatter', symbolSize: 6, color: c.action, data: pick('after', 'actual') },
      { name: 'After: old house, statistical', type: 'line', showSymbol: false, color: c.ink2, lineStyle: { type: 'dashed', width: 1.5 }, data: pick('after', 'predicted') },
    ];
    if (rows.some(r => r.model != null)) {
      series.push({ name: 'After: old house, thermal model', type: 'line', showSymbol: false, color: c.ink, lineStyle: { width: 2 }, data: pick('after', 'model') });
    }
    chart.setOption({
      animation: false,
      tooltip: { trigger: 'axis', confine: true },
      legend: { bottom: 0, type: 'plain', itemGap: 10, textStyle: { color: c.ink } },
      grid: { left: 48, right: 16, top: 32, bottom: 72 },
      xAxis: { type: 'time', axisLine: { lineStyle: { color: c.rule } }, axisLabel: { color: c.ink2 }, splitLine: { show: false } },
      yAxis: { type: 'value', name: season + ' min a day', nameTextStyle: { color: c.ink2, align: 'left' }, axisLabel: { color: c.ink2 }, splitLine: { lineStyle: { color: c.rule } } },
      series,
    }, true);
    chart.resize();
    if (!resizeHooked) {
      let rt = null;
      window.addEventListener('resize', () => {
        clearTimeout(rt);
        rt = setTimeout(() => { if (chart && !(chart.isDisposed && chart.isDisposed())) chart.resize(); }, 100);
      });
      resizeHooked = true;
    }
  }

  window.addEventListener('hvac:themechange', () => {
    if (lastChartRows && lastChartRows.length) drawChart(lastChartRows, lastChartSeason);
  });

  // ---- background job: POST, then poll until done; persists job ID in sessionStorage with cancel & progress
  let seq = 0;
  let activeTick = null;
  let isRunning = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  function ensureBusyControls() {
    const busy = $('cmp-busy');
    if (!busy) return {};
    let bar = $('cmp-busy-bar');
    let fill = $('cmp-busy-fill');
    let cancelBtn = $('cmp-busy-cancel');
    if (!cancelBtn) {
      cancelBtn = h('button', { type: 'button', id: 'cmp-busy-cancel', class: 'btn small' }, 'Cancel');
      cancelBtn.style.marginLeft = '10px';
      cancelBtn.addEventListener('click', () => {
        seq += 1;
        clearInterval(activeTick);
        activeTick = null;
        clearJob();
        setRunning(false);
        toast('Comparison cancelled.', 'info');
      });
      busy.append(' ', cancelBtn);
    }
    if (!bar) {
      fill = h('i', { id: 'cmp-busy-fill' });
      bar = h('div', { id: 'cmp-busy-bar', class: 'meter-bar', role: 'progressbar', 'aria-label': 'Comparison progress', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '4' }, fill);
      bar.style.marginTop = '8px';
      busy.append(bar);
    }
    return { bar, fill, cancelBtn };
  }

  function updateProgress(started) {
    const s = Math.max(0, Math.round((Date.now() - started) / 1000));
    const busyElapsed = $('cmp-busy-elapsed');
    if (busyElapsed) {
      busyElapsed.textContent = s >= 2 ? ' (' + (s < 60 ? s + '\u00A0s' : Math.floor(s / 60) + '\u00A0min ' + (s % 60) + '\u00A0s') + ' so far)' : '';
    }
    const pct = Math.min(94, Math.max(4, Math.round((1 - Math.exp(-s / EST_SECONDS)) * 96)));
    const bar = $('cmp-busy-bar');
    const fill = $('cmp-busy-fill');
    if (bar) bar.setAttribute('aria-valuenow', String(pct));
    if (fill) fill.style.width = pct + '%';
  }

  function setRunning(on) {
    isRunning = on;
    for (const b of document.querySelectorAll('#cmp-log button, #cmp-dates button')) b.disabled = on;
    if (!on && !entries.length) $('cmp-log').querySelector('button').disabled = true;
    const { bar, cancelBtn } = ensureBusyControls();
    if (bar) bar.hidden = !on;
    if (cancelBtn) cancelBtn.hidden = !on;
    $('cmp-busy').hidden = !on;
    if (!on && $('cmp-busy-elapsed')) $('cmp-busy-elapsed').textContent = '';
    const tools = document.querySelector('.tools');
    if (tools) tools.setAttribute('aria-busy', on ? 'true' : 'false');
  }

  async function pollJob(jobId, mine) {
    let r = { status: 202 };
    let j = { job: jobId };
    while (r.status === 202) {
      await sleep(3000);
      if (mine !== seq) return null;
      r = await fetch('/api/compare/jobs/' + encodeURIComponent(j.job));
      if (r.status === 401) return redirectLogin();
      j = await r.json().catch(() => ({}));
      if (r.status === 404) {
        clearJob();
        throw new Error(typeof j.detail === 'string' ? j.detail : 'this comparison is no longer available; run it again');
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
    if (isRunning) return;
    const mine = ++seq;
    const started = saved.started || Date.now();
    setRunning(true);
    const busySay = $('cmp-busy-say') || $('cmp-busy');
    busySay.textContent = 'Resuming comparison… this takes about 3 minutes for each season.';
    updateProgress(started);
    clearInterval(activeTick);
    activeTick = setInterval(() => updateProgress(started), 1000);
    try {
      const j = await pollJob(saved.job, mine);
      if (!j || mine !== seq) return;
      render(j);
      toast('Comparison finished.', 'ok');
    } catch (err) {
      if (mine !== seq) return;
      clear();
      $('cmp-answer').append(h('p', { class: 'status-problem' }, 'The previous comparison could not be resumed: ' + err.message + '.'));
    } finally {
      if (mine === seq) {
        clearInterval(activeTick);
        activeTick = null;
        setRunning(false);
      }
    }
  }

  async function run(body) {
    const mine = ++seq;
    setRunning(true);
    const started = Date.now();
    const busySay = $('cmp-busy-say') || $('cmp-busy');
    busySay.textContent = 'Comparing… this takes about 3 minutes for each season. You can switch tabs and return.';
    updateProgress(started);
    clearInterval(activeTick);
    activeTick = setInterval(() => updateProgress(started), 1000);
    try {
      let r = await fetch('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      if (r.status === 401) return redirectLogin();
      let j = await r.json();
      if (r.status !== 200 && r.status !== 202) throw new Error(typeof j.detail === 'string' ? j.detail : 'the server answered HTTP ' + r.status);
      if (r.status === 202 && j.job) {
        saveJob(j.job, started);
        j = await pollJob(j.job, mine);
        if (!j) return;
      }
      if (mine !== seq) return;
      render(j);
      toast('Comparison finished.', 'ok');
    } catch (err) {
      clearJob();
      if (mine !== seq) return;
      clear();
      $('cmp-answer').append(h('p', { class: 'status-problem' }, 'The comparison could not run: ' + err.message + '. Check the dates and try again.'));
    } finally {
      if (mine === seq) {
        clearInterval(activeTick);
        activeTick = null;
        setRunning(false);
      }
    }
  }

  async function main() {
    const r = await fetch('/api/log');
    if (r.status === 401) return redirectLogin();
    if (!r.ok) throw new Error('the house log could not be read (HTTP ' + r.status + ')');
    entries = (await r.json()).entries;
    const sel = $('cmp-entry');
    if (!entries.length) {
      sel.append(h('option', { value: '' }, 'No house-log entries yet'));
      sel.disabled = true;
      $('cmp-log-hint').hidden = false;
      $('cmp-log').querySelector('button').disabled = true;
    }
    for (const e of entries) sel.append(h('option', { value: e.id }, day(e.date) + ': ' + e.title + (e.category ? ' (' + e.category.replace(/_/g, ' ') + ')' : '')));
    $('cmp-log').addEventListener('submit', ev => {
      ev.preventDefault();
      if (isRunning) return;
      if (sel.value) run({ log_id: Number(sel.value), days_each_side: Number($('cmp-each').value) || 60, season: $('cmp-season').value });
    });
    $('cmp-dates').addEventListener('submit', ev => {
      ev.preventDefault();
      if (isRunning) return;
      run({ before_start: $('cmp-b0').value, before_end: $('cmp-b1').value, after_start: $('cmp-a0').value, after_end: $('cmp-a1').value, season: $('cmp-season').value });
    });
    const saved = loadJob();
    if (saved) resumeSavedJob(saved);
  }
  main().catch(err => {
    $('cmp-answer').replaceChildren(h('p', { class: 'status-problem' }, 'This page could not load: ' + err.message + '. Reload the page to try again.'));
  });
})();
