// Data health: when the weather was last fetched.
(async function () {
  const out = document.getElementById('h-weather');
  if (!out) return;
  try {
    const w = (await (await fetch('/api/health')).json()).weather;
    const notes = [w.last_success == null ? 'No weather has been fetched yet.'
      : 'Last fetched ' + new Date(w.last_success).toLocaleString() + '.'];
    if (w.problem) notes.push('Problem: ' + w.problem + '.');
    if (w.last_error) notes.push('Last error: ' + w.last_error + '.');
    out.textContent = notes.join(' ');
  } catch (e) {
    out.textContent = 'The weather status could not be read.';
  }
})();
