'use strict';
/* Setup page: taking imported readings back out for the currently picked system. */
(function () {
  const button = document.getElementById('su-remove');
  const message = document.getElementById('su-remove-msg');
  if (!button || !message) return;

  function pickedSystem() {
    if (window.HVACCore && typeof window.HVACCore.pickedSystem === 'function') {
      return window.HVACCore.pickedSystem();
    }
    const q = new URLSearchParams(location.search).get('system');
    if (q && /^\d+$/.test(q)) return q;
    const sel = document.getElementById('system-pick');
    if (sel && /^\d+$/.test(sel.value)) return sel.value;
    const m = /(?:^|;\s*)system=(\d+)/.exec(document.cookie || '');
    return m ? m[1] : '1';
  }

  async function confirmRemove() {
    const title = 'Remove imported readings?';
    const body = 'Remove every reading imported from files for this heat pump? Readings recorded live stay.';
    if (window.HVACCore && typeof window.HVACCore.confirmDialog === 'function') {
      return window.HVACCore.confirmDialog(title, body, 'Remove imported');
    }
    return window.confirm(body);
  }

  function notify(msg, kind) {
    if (window.HVACCore && typeof window.HVACCore.toast === 'function') {
      window.HVACCore.toast(msg, kind);
    }
  }

  button.addEventListener('click', async () => {
    const ok = await confirmRemove();
    if (!ok) return;
    button.disabled = true;
    message.textContent = 'Removing. This can take a minute.';
    try {
      const sysId = pickedSystem();
      const r = await fetch('/api/systems/' + encodeURIComponent(sysId) + '/remove-imported', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirm: true }),
      });
      if (r.status === 401) {
        location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
        return;
      }
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'request failed (' + r.status + ')');
      message.textContent = j.message;
      notify(j.message || 'Imported readings removed.', 'ok');
    } catch (e) {
      message.textContent = 'Not removed: ' + e.message + '.';
      notify('Could not remove imported readings: ' + e.message, 'error');
    }
    button.disabled = false;
  });
})();
