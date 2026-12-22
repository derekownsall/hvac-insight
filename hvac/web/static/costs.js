/* Dollars beside a change in heating or cooling hours (What-if, Before/after). The line stays hidden unless there is both
   a price per kWh and a power draw for the heat pump in that mode (GET /api/bills/rate). */
'use strict';
window.Costs = {
  line(hoursChange, mode) {
    const p = document.createElement('p');
    p.className = 'more';
    p.hidden = true;
    if (typeof hoursChange !== 'number' || !isFinite(hoursChange)) return p;
    fetch('/api/bills/rate').then(r => {
      if (r.status === 401) { location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search)); return null; }
      return r.ok ? r.json() : null;
    }).then(j => {
      const rate = j && (mode === 'cool' ? j.cooling_rate : j.rate);
      if (!rate) return;
      const dollars = Math.round(Math.abs(hoursChange) * rate.per_hour);
      p.textContent = 'At ' + '$' + rate.price.toFixed(3) + ' per kWh that is about $' + dollars.toLocaleString('en-US') +
        (hoursChange <= 0 ? ' less' : ' more') + ' a year' + (mode === 'cool' ? ' for cooling' : '') + (rate.rough ? ' (a rough estimate: the power draw comes from the certified rating).' : '.');
      p.hidden = false;
    }).catch(() => { /* the hours above stand on their own */ });
    return p;
  },
};
