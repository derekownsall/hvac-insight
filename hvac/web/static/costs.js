/* Dollars beside a change in heating hours (What-if, Before/after). The line stays hidden unless there is both a price
   per kWh and a power draw for the heat pump (GET /api/bills/rate). */
'use strict';
window.Costs = {
  line(hoursChange) {
    const p = document.createElement('p');
    p.className = 'more';
    p.hidden = true;
    if (typeof hoursChange !== 'number' || !isFinite(hoursChange)) return p;
    fetch('/api/bills/rate').then(r => r.ok ? r.json() : null).then(j => {
      const rate = j && j.rate;
      if (!rate) return;
      const dollars = Math.round(Math.abs(hoursChange) * rate.per_hour);
      p.textContent = 'At ' + '$' + rate.price.toFixed(3) + ' per kWh that is about $' + dollars.toLocaleString('en-US') +
        (hoursChange <= 0 ? ' less' : ' more') + ' a year' + (rate.rough ? ' (a rough estimate: the power draw comes from the certified rating).' : '.');
      p.hidden = false;
    }).catch(() => { /* the hours above stand on their own */ });
    return p;
  },
};
