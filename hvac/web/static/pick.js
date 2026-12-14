'use strict';
/* The heat pump picker in the header. */
(function () {
  const pick = document.getElementById('system-pick');
  if (!pick) return;
  pick.addEventListener('change', () => {
    document.cookie = 'system=' + encodeURIComponent(pick.value) + '; path=/; max-age=31536000; SameSite=Lax';
    location.reload();
  });
})();
