'use strict';
try {
  if (localStorage.getItem('hvac-explain-mode') === 'tech') document.documentElement.dataset.explain = 'tech';
  const savedTheme = localStorage.getItem('hvac_theme');
  if (savedTheme === 'dark' || savedTheme === 'light') document.documentElement.dataset.theme = savedTheme;
} catch (e) {}
(function () {
  function applyMode(mode) {
    const tech = mode === 'tech';
    if (tech) document.documentElement.dataset.explain = 'tech';
    else delete document.documentElement.dataset.explain;
    document.querySelectorAll('[data-explain-set]').forEach(b => {
      b.setAttribute('aria-pressed', String(b.dataset.explainSet === (tech ? 'tech' : 'plain')));
    });
  }
  function start() {
    let saved = 'plain';
    try { if (localStorage.getItem('hvac-explain-mode') === 'tech') saved = 'tech'; } catch (e) {}
    applyMode(saved);
    document.addEventListener('click', ev => {
      const btn = ev.target.closest('[data-explain-set]');
      if (!btn) return;
      const mode = btn.dataset.explainSet === 'tech' ? 'tech' : 'plain';
      try { localStorage.setItem('hvac-explain-mode', mode); } catch (e) {}
      applyMode(mode);
    });
    const printBtn = document.getElementById('report-print');
    if (printBtn) printBtn.addEventListener('click', () => window.print());
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
