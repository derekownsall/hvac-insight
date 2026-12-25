/* One ECharts theme for every chart on every page: ink axes and labels, rule-colored gridlines, the action
   blue and ink-2 for ordinary series (no default rainbow). Temperature-colored series use window.Thermal
   (rail.js). echarts.init uses this theme unless a caller names another. Loaded after core.js and
   echarts.min.js and before the page scripts. Updates live when the user toggles Auto/Light/Dark or
   when the OS switches dark/light mode in Auto mode. */
'use strict';
(function () {
  const THEME_KEY = 'hvac_theme';
  const VALID = ['auto', 'dark', 'light'];
  const changeListeners = new Set();

  // Chart pop-ups print raw floats otherwise (37.668218337839015). A chart that sets its own format keeps it.
  function shown(v) {
    if (Array.isArray(v)) return v.map(shown).join(', ');
    if (v === null || v === undefined || Number.isNaN(v)) return '-';
    if (typeof v !== 'number' || Number.isInteger(v)) return String(v);
    const size = Math.abs(v);
    return String(size >= 10 ? Number(v.toFixed(1)) : size >= 1 ? Number(v.toFixed(2)) : Number(v.toPrecision(3)));
  }
  // A shaded band is two stacked series: an invisible "low" one and, on top of it, the band's width. In a pop-up the
  // first is left out (tooltip: { show: false }) and the second says both real ends, with this.
  window.rangeText = (lo, hi) => lo == null || hi == null ? '-' : shown(lo) + ' to ' + shown(hi);

  function isDark() {
    const explicit = document.documentElement.dataset.theme;
    if (explicit === 'dark') return true;
    if (explicit === 'light') return false;
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  function readTokens() {
    const dark = isDark();
    const css = getComputedStyle(document.documentElement);
    const v = (name, lightFb, darkFb) => (css.getPropertyValue(name) || '').trim() || (dark ? darkFb : lightFb);
    return {
      dark,
      ink: v('--ink', '#0B1220', '#E3E8EE'),
      ink2: v('--ink-2', '#556274', '#98A4B3'),
      rule: v('--rule', 'rgba(15,23,42,.08)', 'rgba(255,255,255,.12)'),
      action: v('--action', '#0071E3', '#60A5FA'),
      surface: v('--raise', '#FFFFFF', '#111927'),
      font: v('--font', '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif', '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif'),
    };
  }

  // Fallback theme button wiring when core.js is not loaded on a standalone page
  function wireFallbackThemeButton() {
    if (window.HVACCore) return;
    const btn = document.getElementById('theme-btn');
    if (!btn || btn.dataset.themeWired) return;
    btn.dataset.themeWired = '1';
    const readPref = () => {
      try {
        const s = localStorage.getItem(THEME_KEY);
        return VALID.includes(s) ? s : 'auto';
      } catch (e) { return 'auto'; }
    };
    const apply = mode => {
      if (mode === 'dark' || mode === 'light') document.documentElement.dataset.theme = mode;
      else delete document.documentElement.dataset.theme;
      btn.dataset.themeMode = mode;
      try { localStorage.setItem(THEME_KEY, mode); } catch (e) { /* storage disabled */ }
      window.dispatchEvent(new CustomEvent('hvac:themechange', { detail: { preference: mode, effective: isDark() ? 'dark' : 'light' } }));
      updateLiveCharts();
    };
    btn.addEventListener('click', () => {
      const cur = readPref();
      apply(VALID[(VALID.indexOf(cur) + 1) % VALID.length]);
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wireFallbackThemeButton);
  else wireFallbackThemeButton();

  const instances = new Set();
  let prevTokens = null;

  function normColor(c) {
    return typeof c === 'string' ? c.replace(/\s+/g, '').toLowerCase() : '';
  }

  function remapColor(val, prev, next) {
    if (!prev || typeof val !== 'string') return val;
    const n = normColor(val);
    if (!n) return val;
    if (n === normColor(prev.ink)) return next.ink;
    if (n === normColor(prev.ink2)) return next.ink2;
    if (n === normColor(prev.rule)) return next.rule;
    if (n === normColor(prev.action)) return next.action;
    if (n === normColor(prev.surface)) return next.surface;
    return val;
  }

  function registerHvacTheme() {
    const tokens = readTokens();
    if (!window.echarts) return tokens;
    const { ink, ink2, rule, action, surface, font, dark } = tokens;
    const axis = {
      axisLine: { show: true, lineStyle: { color: rule } },
      axisTick: { show: false },
      axisLabel: { color: ink2, fontFamily: font, fontSize: 12 },
      nameTextStyle: { color: ink2, fontFamily: font, fontSize: 12, fontWeight: 600 },
      splitLine: { show: true, lineStyle: { color: rule, width: 1, type: 'dashed' } },
      splitArea: { show: false },
    };
    const zoomFill = dark ? 'rgba(96,165,250,0.16)' : 'rgba(0,113,227,0.12)';
    const zoomSel = dark ? 'rgba(96,165,250,0.28)' : 'rgba(0,113,227,0.20)';
    window.echarts.registerTheme('hvac', {
      color: [action, ink2, '#D9412B', '#7A1F7E', '#F6A21E'],
      backgroundColor: 'transparent',
      textStyle: { color: ink, fontFamily: font },
      title: { textStyle: { color: ink, fontFamily: font }, subtextStyle: { color: ink2 } },
      legend: { textStyle: { color: ink, fontFamily: font, fontSize: 13 }, icon: 'roundRect', itemWidth: 14, itemHeight: 4 },
      tooltip: {
        confine: true,
        backgroundColor: surface,
        borderColor: rule,
        borderWidth: 1,
        padding: [10, 14],
        extraCssText: 'border-radius:12px;box-shadow:0 12px 32px -12px rgba(0,0,0,.35);backdrop-filter:blur(12px);',
        textStyle: { color: ink, fontFamily: font, fontSize: 13 },
        axisPointer: { lineStyle: { color: action, width: 1, type: 'dashed' }, crossStyle: { color: action } },
        valueFormatter: shown,
      },
      categoryAxis: Object.assign({}, axis, { splitLine: { show: false } }),
      valueAxis: Object.assign({}, axis, { axisLine: { show: false }, axisTick: { show: false } }),
      timeAxis: Object.assign({}, axis, { splitLine: { show: false } }),
      logAxis: axis,
      line: { symbol: 'circle', symbolSize: 4, lineStyle: { width: 2 } },
      bar: { itemStyle: { borderRadius: 0 } },
      scatter: { symbolSize: 6 },
      dataZoom: {
        borderColor: rule,
        fillerColor: zoomFill,
        backgroundColor: 'transparent',
        handleStyle: { color: surface, borderColor: action },
        moveHandleStyle: { color: rule },
        textStyle: { color: ink2, fontFamily: font },
        dataBackground: { lineStyle: { color: ink2 }, areaStyle: { color: rule } },
        selectedDataBackground: { lineStyle: { color: action }, areaStyle: { color: zoomSel } },
      },
      markArea: { label: { color: ink } },
      markLine: { lineStyle: { color: ink2 }, label: { color: ink2 } },
      graph: { color: [action, ink2] },
    });
    return tokens;
  }

  prevTokens = registerHvacTheme();

  if (window.echarts) {
    const init = window.echarts.init;
    window.echarts.init = function (dom, theme, opts) {
      const c = init.call(this, dom, theme || 'hvac', opts);
      if (c) instances.add(c);
      return c;
    };
  }

  function patchSeriesItem(s, prev, next) {
    const out = {};
    let changed = false;
    if (s.color) {
      const nc = remapColor(s.color, prev, next);
      if (nc !== s.color) { out.color = nc; changed = true; }
    }
    if (s.lineStyle && s.lineStyle.color) {
      const nc = remapColor(s.lineStyle.color, prev, next);
      if (nc !== s.lineStyle.color) { out.lineStyle = { color: nc }; changed = true; }
    }
    if (s.itemStyle) {
      const isPatch = {};
      if (s.itemStyle.color) {
        const nc = remapColor(s.itemStyle.color, prev, next);
        if (nc !== s.itemStyle.color) isPatch.color = nc;
      }
      if (s.itemStyle.borderColor) {
        const nb = remapColor(s.itemStyle.borderColor, prev, next);
        if (nb !== s.itemStyle.borderColor) isPatch.borderColor = nb;
      }
      if (Object.keys(isPatch).length) { out.itemStyle = isPatch; changed = true; }
    }
    if (s.markLine) {
      const ml = {};
      if (s.markLine.lineStyle && s.markLine.lineStyle.color) {
        ml.lineStyle = { color: remapColor(s.markLine.lineStyle.color, prev, next) };
      }
      if (s.markLine.label && s.markLine.label.color) {
        ml.label = { color: remapColor(s.markLine.label.color, prev, next) };
      }
      if (Array.isArray(s.markLine.data) && s.markLine.data.length) {
        ml.data = s.markLine.data.map(d => {
          if (!d || typeof d !== 'object') return d;
          const nd = Object.assign({}, d);
          if (d.lineStyle && d.lineStyle.color) nd.lineStyle = Object.assign({}, d.lineStyle, { color: remapColor(d.lineStyle.color, prev, next) });
          if (d.label && d.label.color) nd.label = Object.assign({}, d.label, { color: remapColor(d.label.color, prev, next) });
          return nd;
        });
      }
      if (Object.keys(ml).length) { out.markLine = ml; changed = true; }
    }
    if (s.markArea) {
      out.markArea = { label: { color: next.ink } };
      changed = true;
    }
    if (s.type === 'custom') {
      out.type = 'custom';
      changed = true;
    }
    return changed ? out : {};
  }

  function updateLiveCharts() {
    const old = prevTokens;
    const next = registerHvacTheme();
    prevTokens = next;
    const { ink, ink2, rule, action, surface, dark } = next;
    const zoomFill = dark ? 'rgba(96,165,250,0.16)' : 'rgba(0,113,227,0.12)';
    const zoomSel = dark ? 'rgba(96,165,250,0.28)' : 'rgba(0,113,227,0.20)';

    for (const c of Array.from(instances)) {
      if (!c || (typeof c.isDisposed === 'function' && c.isDisposed())) {
        instances.delete(c);
        continue;
      }
      const cur = typeof c.getOption === 'function' ? c.getOption() : null;
      if (!cur) continue;
      const patch = {
        color: [action, ink2, '#D9412B', '#7A1F7E', '#F6A21E'],
        textStyle: { color: ink },
        tooltip: {
          backgroundColor: surface,
          borderColor: rule,
          textStyle: { color: ink },
          axisPointer: { lineStyle: { color: action }, crossStyle: { color: action } },
        },
      };
      if (Array.isArray(cur.legend) && cur.legend.length) {
        patch.legend = cur.legend.map(() => ({ textStyle: { color: ink } }));
      }
      if (Array.isArray(cur.xAxis) && cur.xAxis.length) {
        patch.xAxis = cur.xAxis.map(() => ({
          axisLabel: { color: ink2 },
          nameTextStyle: { color: ink2 },
          axisLine: { lineStyle: { color: rule } },
          splitLine: { lineStyle: { color: rule } },
        }));
      }
      if (Array.isArray(cur.yAxis) && cur.yAxis.length) {
        patch.yAxis = cur.yAxis.map(() => ({
          axisLabel: { color: ink2 },
          nameTextStyle: { color: ink2 },
          axisLine: { lineStyle: { color: rule } },
          splitLine: { lineStyle: { color: rule } },
        }));
      }
      if (Array.isArray(cur.dataZoom) && cur.dataZoom.length) {
        patch.dataZoom = cur.dataZoom.map(dz => dz && dz.type === 'inside' ? {} : ({
          borderColor: rule,
          fillerColor: zoomFill,
          handleStyle: { color: surface, borderColor: action },
          moveHandleStyle: { color: rule },
          textStyle: { color: ink2 },
          dataBackground: { lineStyle: { color: ink2 }, areaStyle: { color: rule } },
          selectedDataBackground: { lineStyle: { color: action }, areaStyle: { color: zoomSel } },
        }));
      }
      if (Array.isArray(cur.series) && cur.series.length) {
        const sPatches = cur.series.map(s => patchSeriesItem(s || {}, old, next));
        if (sPatches.some(p => Object.keys(p).length > 0)) patch.series = sPatches;
      }
      try { c.setOption(patch); } catch (e) { /* chart not ready yet */ }
    }

    for (const fn of Array.from(changeListeners)) {
      try { fn(next); } catch (e) { /* listener error isolated */ }
    }
  }

  window.refreshHvacTheme = updateLiveCharts;
  window.HVACTheme = {
    isDark,
    tokens: readTokens,
    refresh: updateLiveCharts,
    onChange(fn) {
      if (typeof fn === 'function') changeListeners.add(fn);
      return () => changeListeners.delete(fn);
    },
    offChange(fn) {
      changeListeners.delete(fn);
    },
  };

  window.addEventListener('hvac:themechange', updateLiveCharts);
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onOs = () => {
      if (!document.documentElement.dataset.theme) updateLiveCharts();
    };
    if (typeof mq.addEventListener === 'function') mq.addEventListener('change', onOs);
  }
})();
