'use strict';
/* The Heat pumps page. */
(function () {
  const Core = window.HVACCore || {};
  const $ = id => document.getElementById(id);
  const el = (tag, attrs, ...kids) => { const e = document.createElement(tag); Object.assign(e, attrs); e.append(...kids); return e; };
  const add = $('sy-add');
  const toast = (msg, kind) => { if (Core.toast) Core.toast(msg, kind); };
  const confirmAction = (title, body, okLabel) => Core.confirmDialog
    ? Core.confirmDialog(title, body, okLabel)
    : Promise.resolve(window.confirm(body));

  async function call(path, body) {
    const options = body === undefined ? {} : { method: 'POST', body: body instanceof FormData ? body : JSON.stringify(body) };
    if (body !== undefined && !(body instanceof FormData)) options.headers = { 'Content-Type': 'application/json' };
    const r = await fetch(path, options);
    if (r.status === 401) {
      location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
      return new Promise(() => {});
    }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'request failed (' + r.status + ')');
    return j;
  }

  const unit = basis => basis === 'power' ? 'kWh' : 'run minutes';
  const sentence = t => t.charAt(0).toUpperCase() + t.slice(1);
  const loss = (f, basis) => f.heat_loss == null ? sentence(f.why || 'Not known yet.')
    : f.heat_loss.toFixed(1) + ' ' + unit(basis) + ' for each degree-day; heating starts below ' + f.balance_point.toFixed(0) + '\u00A0°F outdoors.';
  const gain = (f, basis) => f.heat_gain == null ? sentence(f.why || 'Not known yet.')
    : f.heat_gain.toFixed(1) + ' ' + unit(basis) + ' for each degree-day; cooling starts above ' + f.balance_point.toFixed(0) + '\u00A0°F outdoors.';
  const field = (label, input) => el('label', {}, label, input);
  const choice = (value, options) => {
    const s = el('select', {}, ...options.map(([v, t]) => el('option', { value: v, textContent: t })));
    s.value = value;
    return s;
  };

  function card(s) {
    const name = el('input', { type: 'text', value: s.name, maxLength: 40 });
    const tons = el('input', { type: 'number', value: s.tons == null ? '' : s.tons, min: 0.5, max: 20, step: 0.5 });
    const units = el('input', { type: 'number', value: s.units, min: 1, max: 4 });
    const backup = choice(s.backup, [['none', 'None'], ['strips', 'Electric strips'], ['furnace', 'A furnace']]);
    const note = el('span', { className: 'more' });
    const save = el('button', { type: 'button', className: 'small', textContent: 'Save' });
    const fields = [field('Name', name), field('Size in tons', tons), field('Units running together', units), field('Backup heat', backup)];
    let entities = null;
    if (s.id !== 1 && s.source === 'home_assistant') {
      entities = el('input', { type: 'text', value: s.entities, spellcheck: false });
      fields.push(field('Thermostats (commas between zones)', entities));
    }
    save.addEventListener('click', async () => {
      const body = { id: s.id, name: name.value, tons: tons.value, units: units.value, backup: backup.value };
      if (entities) body.entities = entities.value;
      try {
        await call('/api/systems/update', body);
        toast('Saved "' + name.value + '".', 'ok');
        load();
      } catch (e) { note.textContent = 'Not saved: ' + e.message + '.'; toast('Not saved: ' + e.message, 'error'); }
    });
    const parts = [
      el('span', { className: 'label', textContent: s.name }),
      el('p', { className: 'more', textContent: s.run_hours_week == null ? 'No full day of readings yet.' : s.run_hours_week + '\u00A0h running in the last 7 days.' + (s.share == null ? '' : ' About ' + Math.round(s.share * 100) + '% of the total; this share can swing a lot when two units warm the same air.') }),
      el('p', { className: 'more', textContent: 'On its own: ' + loss(s.fit) }),
      ...(s.cool_fit ? [el('p', { className: 'more', textContent: 'On its own in summer: ' + gain(s.cool_fit) })] : []),
      el('details', {}, el('summary', { textContent: 'Settings' }), ...fields, save, note,
        ...(s.id === 1 ? [el('p', { className: 'more' }, 'Its thermostat is chosen on the ', el('a', { href: '/setup', textContent: 'Setup' }), ' page.')] : [])),
    ];
    if (s.id !== 1) {
      const preset = choice('auto', [['auto', 'Detect'], ['ecobee', 'ecobee monthly report'], ['generic', 'Generic columns']]);
      const order = choice('auto', [['auto', 'Work it out from the file'], ['mdy', 'Month/day/year'], ['dmy', 'Day/month/year']]);
      const celsius = el('input', { type: 'checkbox' });
      const replace = el('input', { type: 'checkbox' });
      const mapping = el('textarea', { rows: 2, spellcheck: false, placeholder: 'indoor_temp=Room temperature' });
      const file = el('input', { type: 'file', accept: '.csv,text/csv' });
      file.addEventListener('change', async () => {
        if (!file.files || !file.files[0]) return;
        const form = new FormData();
        form.append('file', file.files[0]);
        form.append('preset', preset.value);
        form.append('date_order', order.value);
        form.append('celsius', celsius.checked);
        form.append('replace', replace.checked);
        form.append('mapping', mapping.value);
        file.value = '';   // so the same file can be chosen again with other settings
        note.textContent = 'Reading the file.';
        try {
          const res = await call('/api/systems/' + s.id + '/import', form);
          note.textContent = res.message;
          toast(res.message || 'Imported readings.', 'ok');
          load();
        } catch (e) { note.textContent = 'Not uploaded: ' + e.message + '.'; toast('Upload failed: ' + e.message, 'error'); }
      });
      const undo = el('button', { type: 'button', className: 'small', textContent: 'Remove imported readings' });
      undo.addEventListener('click', async () => {
        const ok = await confirmAction('Remove imported readings?', 'Remove every reading imported from files for "' + s.name + '"? Readings recorded live stay.', 'Remove imported');
        if (!ok) return;
        try {
          const res = await call('/api/systems/' + s.id + '/remove-imported', { confirm: true });
          note.textContent = res.message;
          toast(res.message || 'Removed imported readings.', 'ok');
          load();
        } catch (e) { note.textContent = 'Not removed: ' + e.message + '.'; toast('Not removed: ' + e.message, 'error'); }
      });
      const remove = el('button', { type: 'button', className: 'small', textContent: 'Remove' });
      remove.addEventListener('click', async () => {
        const ok = await confirmAction('Remove heat pump?', 'Remove "' + s.name + '"? Its readings are kept in its file.', 'Remove');
        if (!ok) return;
        try {
          await call('/api/systems/remove', { id: s.id });
          document.cookie = 'system=1; path=/; max-age=31536000; SameSite=Lax';
          location.reload();
        } catch (e) { note.textContent = 'Not removed: ' + e.message + '.'; toast('Not removed: ' + e.message, 'error'); }
      });
      parts[parts.length - 1].append(field('File layout', preset), field('Date order', order),
        field('Temperatures are in °C (generic files)', celsius), field('Replace readings imported for the same times', replace),
        field('Column names, if not recognized (field=Column name)', mapping),
        field('Upload past readings (CSV)', file), undo, remove);   // the Settings box
    }
    return el('div', {}, ...parts);
  }

  async function load() {
    const j = await call('/api/systems');
    $('sy-home').textContent = loss(j.home, j.home.basis);
    $('sy-home-note').textContent = j.systems.length < 2 ? 'With one heat pump this is the same as the Performance page.'
      : j.home.heat_loss == null ? ''
      : j.home.basis === 'power' ? 'Added up from each heat pump\'s power monitor, so it is an electricity figure.'
      : j.home.equal_weights ? 'Run times added with every unit counted as the same size. Enter each size in tons to improve this.'
      : 'Run times added, weighted by size. Treat it as rough for variable-speed units.';
    $('sy-summer').hidden = !j.home_cooling;
    if (j.home_cooling) $('sy-home-cool').textContent = gain(j.home_cooling, j.home_cooling.basis);
    $('sy-list').replaceChildren(...j.systems.map(card));
    const taken = j.systems.map(s => s.device_mac);
    const free = j.thermostats.filter(t => !taken.includes(t.mac));
    add.elements.device_mac.replaceChildren(...free.map(t => el('option', { value: t.mac, textContent: t.name })));
    $('sy-mac-note').textContent = free.length ? '' : 'Your MRCOOL sign-in shows no other thermostat.';
    $('sy-unseen').elements.text.value = j.unseen_heat;
  }

  function source() {
    const s = add.elements.source.value;
    $('sy-mac').hidden = s !== 'smarthvac';
    $('sy-entities').hidden = $('sy-power').hidden = s !== 'home_assistant';
  }
  add.elements.source.addEventListener('change', source);

  add.addEventListener('submit', async ev => {
    ev.preventDefault();
    try {
      const s = await call('/api/systems/add', Object.fromEntries(new FormData(add)));
      $('sy-add-note').textContent = 'Added ' + s.name + '. Readings start within a minute or two.';
      toast('Added "' + s.name + '".', 'ok');
      add.elements.name.value = '';
      load();
    } catch (e) { $('sy-add-note').textContent = 'Not added: ' + e.message + '.'; toast('Not added: ' + e.message, 'error'); }
  });

  $('sy-unseen').addEventListener('submit', async ev => {
    ev.preventDefault();
    try {
      await call('/api/systems/unseen', { text: ev.target.elements.text.value });
      $('sy-unseen-note').textContent = 'Saved.';
      toast('Saved unseen heat source.', 'ok');
      load();
    } catch (e) { $('sy-unseen-note').textContent = 'Not saved: ' + e.message + '.'; toast('Not saved: ' + e.message, 'error'); }
  });

  source();
  load().catch(e => { $('sy-home').textContent = 'Could not load: ' + e.message + '.'; });
})();
