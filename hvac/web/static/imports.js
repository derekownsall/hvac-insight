'use strict';
/* Setup page: taking imported readings back out. */
(function () {
  const button = document.getElementById('su-remove');
  const message = document.getElementById('su-remove-msg');
  button.addEventListener('click', async () => {
    if (!window.confirm('Remove every reading imported from files? Readings recorded live stay.')) return;
    button.disabled = true;
    message.textContent = 'Removing. This can take a minute.';
    try {
      const r = await fetch('/api/systems/1/remove-imported', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ confirm: true }),
      });
      if (r.status === 401) {
        location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
        return;
      }
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'request failed (' + r.status + ')');
      message.textContent = j.message;
    } catch (e) {
      message.textContent = 'Not removed: ' + e.message + '.';
    }
    button.disabled = false;
  });
})();
