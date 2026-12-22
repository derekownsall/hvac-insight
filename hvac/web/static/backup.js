'use strict';
// The Setup page's backup button: ask for the zip, then hand it to the browser to save.
(() => {
  const button = document.getElementById('backup-download');
  const message = document.getElementById('backup-msg');
  if (!button) return;
  button.addEventListener('click', async () => {
    button.disabled = true;
    message.textContent = 'Making the backup. A long history can take a minute.';
    try {
      const response = await fetch('/api/setup/backup', { method: 'POST' });
      if (response.status === 401) {
        location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
        return;
      }
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(body.detail || 'error ' + response.status);
      }
      const named = /filename="?([^";]+)/.exec(response.headers.get('content-disposition') || '');
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await response.blob());
      link.download = named ? named[1] : 'hvac-backup.zip';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      message.textContent = 'Saved ' + link.download + ' to your downloads.';
    } catch (error) {
      message.textContent = 'Could not make the backup: ' + error.message + '.';
    } finally {
      button.disabled = false;
    }
  });
})();
