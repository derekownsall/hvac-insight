/* One ECharts theme for every chart on every page: ink axes and labels, rule-coloured gridlines, the action
   blue and ink-2 for ordinary series (no default rainbow), Bahnschrift text. Temperature-coloured series use
   window.Thermal (rail.js). echarts.init uses this theme unless a caller names another. Loaded after
   echarts.min.js and before the page scripts. Updates live when the OS switches dark/light mode. */
'use strict';
(function () {
  if (!window.echarts) return;
  const instances = new Set();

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

  function readTokens() {
    const css = getComputedStyle(document.documentElement);
    const v = (name, fallback) => (css.getPropertyValue(name) || '').trim() || fallback;
    return {
      ink: v('--ink', '#0B1220'),
      ink2: v('--ink-2', '#556274'),
      rule: v('--rule', 'rgba(15,23,42,.08)'),
      action: v('--action', '#0071E3'),
      surface: v('--raise', '#FFFFFF'),
      font: v('--font', '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif'),
    };
  }

  function registerHvacTheme() {
    const { ink, ink2, rule, action, surface, font } = readTokens();
    const axis = {
      axisLine: { show: true, lineStyle: { color: rule } },
      axisTick: { show: false },
      axisLabel: { color: ink2, fontFamily: font, fontSize: 12 },
      nameTextStyle: { color: ink2, fontFamily: font, fontSize: 12, fontWeight: 600 },
      splitLine: { show: true, lineStyle: { color: rule, width: 1, type: 'dashed' } },
      splitArea: { show: false },
    };
    window.echarts.registerTheme('hvac', {
      color: [action, ink2, '#D9412B', '#7A1F7E', '#F6A21E'],
      backgroundColor: 'transparent',
      textStyle: { color: ink, fontFamily: font },
      title: { textStyle: { color: ink, fontFamily: font }, subtextStyle: { color: ink2 } },
      legend: { textStyle: { color: ink, fontFamily: font, fontSize: 13 }, icon: 'roundRect', itemWidth: 14, itemHeight: 4 },
      tooltip: {
        confine: true,
        backgroundColor: surface, borderColor: rule, borderWidth: 1,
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
        borderColor: rule, fillerColor: 'rgba(47,111,166,0.12)', backgroundColor: 'transparent',
        handleStyle: { color: surface, borderColor: action }, moveHandleStyle: { color: rule },
        textStyle: { color: ink2, fontFamily: font }, dataBackground: { lineStyle: { color: ink2 }, areaStyle: { color: rule } },
        selectedDataBackground: { lineStyle: { color: action }, areaStyle: { color: 'rgba(47,111,166,0.2)' } },
      },
      markArea: { label: { color: ink } },
      graph: { color: [action, ink2] },
    });
    return { ink, ink2, rule, action, surface };
  }

  registerHvacTheme();
  const init = window.echarts.init;
  window.echarts.init = function (dom, theme, opts) {
    const c = init.call(this, dom, theme || 'hvac', opts);
    if (c) instances.add(c);
    return c;
  };

  function updateLiveCharts() {
    const { ink, ink2, rule, action, surface } = registerHvacTheme();
    for (const c of Array.from(instances)) {
      if (!c || (typeof c.isDisposed === 'function' && c.isDisposed())) {
        instances.delete(c);
        continue;
      }
      const cur = typeof c.getOption === 'function' ? c.getOption() : null;
      if (!cur) continue;
      const patch = {
        textStyle: { color: ink },
        tooltip: { backgroundColor: surface, borderColor: rule, textStyle: { color: ink }, axisPointer: { lineStyle: { color: action }, crossStyle: { color: action } } },
      };
      if (Array.isArray(cur.legend) && cur.legend.length) {
        patch.legend = cur.legend.map(() => ({ textStyle: { color: ink } }));
      }
      if (Array.isArray(cur.xAxis) && cur.xAxis.length) {
        patch.xAxis = cur.xAxis.map(() => ({ axisLabel: { color: ink2 }, nameTextStyle: { color: ink2 }, axisLine: { lineStyle: { color: rule } }, splitLine: { lineStyle: { color: rule } } }));
      }
      if (Array.isArray(cur.yAxis) && cur.yAxis.length) {
        patch.yAxis = cur.yAxis.map(() => ({ axisLabel: { color: ink2 }, nameTextStyle: { color: ink2 }, axisLine: { lineStyle: { color: rule } }, splitLine: { lineStyle: { color: rule } } }));
      }
      try { c.setOption(patch); } catch (e) { /* chart not ready yet */ }
    }
  }
  window.refreshHvacTheme = updateLiveCharts;

  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    if (typeof mq.addEventListener === 'function') mq.addEventListener('change', updateLiveCharts);
  }
})();
