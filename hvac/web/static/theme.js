/* One ECharts theme for every chart on every page: ink axes and labels, rule-coloured gridlines, the action
   blue and ink-2 for ordinary series (no default rainbow), Bahnschrift text. Temperature-coloured series use
   window.Thermal (rail.js). echarts.init uses this theme unless a caller names another. Loaded after
   echarts.min.js and before the page scripts. */
'use strict';
(function () {
  if (!window.echarts) return;
  const css = getComputedStyle(document.documentElement);
  const v = (name, fallback) => (css.getPropertyValue(name) || '').trim() || fallback;
  const ink = v('--ink', '#1E2A36'), ink2 = v('--ink-2', '#5B6878'), rule = v('--rule', '#CBD3DC');
  const action = v('--action', '#2F6FA6'), surface = v('--surface', '#FFFFFF');
  const font = v('--font', 'Bahnschrift, system-ui, sans-serif');
  const axis = {
    axisLine: { show: true, lineStyle: { color: ink2 } },
    axisTick: { show: true, lineStyle: { color: ink2 } },
    axisLabel: { color: ink, fontFamily: font, fontSize: 13 },
    nameTextStyle: { color: ink2, fontFamily: font, fontSize: 13 },
    splitLine: { show: true, lineStyle: { color: rule, width: 1 } },
    splitArea: { show: false },
  };
  window.echarts.registerTheme('hvac', {
    color: [action, ink2, '#D9412B', '#7A1F7E', '#F6A21E'],
    backgroundColor: 'transparent',
    textStyle: { color: ink, fontFamily: font },
    title: { textStyle: { color: ink, fontFamily: font }, subtextStyle: { color: ink2 } },
    legend: { textStyle: { color: ink, fontFamily: font, fontSize: 13 }, icon: 'roundRect', itemWidth: 14, itemHeight: 4 },
    tooltip: {
      backgroundColor: surface, borderColor: rule, borderWidth: 1,
      textStyle: { color: ink, fontFamily: font, fontSize: 13 },
      axisPointer: { lineStyle: { color: ink2 }, crossStyle: { color: ink2 } },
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
  const init = window.echarts.init;
  window.echarts.init = function (dom, theme, opts) { return init.call(this, dom, theme || 'hvac', opts); };
})();
