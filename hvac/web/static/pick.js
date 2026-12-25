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
/* On a phone the page tabs scroll sideways: center the active tab and maintain edge fade state. */
(function () {
  const subnav = document.querySelector('.subnav');
  if (!subnav) return;
  const active = subnav.querySelector('a.active, a[aria-current]');
  const updateFade = () => {
    subnav.classList.toggle('is-end', subnav.scrollWidth - subnav.clientWidth - subnav.scrollLeft <= 6);
  };
  if (active) {
    subnav.scrollLeft = Math.max(0, active.offsetLeft - subnav.clientWidth / 2 + active.offsetWidth / 2);
  }
  updateFade();
  subnav.addEventListener('scroll', updateFade, { passive: true });
  window.addEventListener('resize', updateFade);
})();
