(() => {
  const btn = document.getElementById('report-print');
  if (btn) btn.addEventListener('click', () => window.print());
})();
