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
/* On a phone the page tabs scroll sideways: bring the open one into view. */
(function () {
  const current = document.querySelector('.subnav a[aria-current]');
  if (current) current.parentElement.scrollLeft = current.offsetLeft - current.parentElement.clientWidth / 2 + current.offsetWidth / 2;
})();
