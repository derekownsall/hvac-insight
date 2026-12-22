/* The Setup page. Self-contained (the shared app.js is not touched); text goes in with textContent only. */
'use strict';
(function () {
  const $ = id => document.getElementById(id);
  const form = $('su-form');
  const TEXT_FIELDS = ['ha_url', 'shelly_host', 'shelly_heat_pump_channel', 'shelly_air_handler_channel'];
  const SELECTS = { ha_climate_entity: 'climate', ha_power_heat_pump: 'power', ha_power_air_handler: 'power', ha_power_whole_home: 'power' };
  const RADIOS = ['thermostat_source', 'power_source'];

  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (r.status === 401) {
      location.assign('/login?next=' + encodeURIComponent(location.pathname + location.search));
      return new Promise(() => {});
    }
    let body = null;
    try { body = await r.json(); } catch (e) { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.detail) || ('HTTP ' + r.status));
    return body;
  }
  const post = (path, data) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });

  function say(id, text, problem) {
    const e = $(id);
    e.className = problem ? 'status-problem' : '';
    e.textContent = text;
  }

  function option(value, label) {
    const o = document.createElement('option');
    o.value = value;
    o.textContent = label;
    return o;
  }

  /* Fill one select, keeping the chosen (or saved) entity even when it is not in the list. */
  function fill(name, items, chosen) {
    const select = form.elements[name];
    const several = name === 'ha_climate_entity';
    const picked = several ? (chosen || '').split(',').filter(Boolean) : [chosen];
    const options = several ? [] : [option('', 'Not measured')];
    for (const item of items) {
      const watts = typeof item.watts === 'number' ? ', now ' + Math.round(item.watts) + ' W' : '';
      options.push(option(item.entity_id, item.name + ' (' + item.entity_id + watts + ')'));
    }
    for (const id of picked) if (id && !items.some(i => i.entity_id === id)) options.push(option(id, id));
    select.replaceChildren(...options);
    if (several) for (const o of select.options) o.selected = picked.includes(o.value);
    else select.value = chosen || '';
  }

  const valueOf = name => name === 'ha_climate_entity'
    ? [...form.elements[name].selectedOptions].map(o => o.value).join(',') : form.elements[name].value;

  function visible() {
    const thermostat = form.elements.thermostat_source.value, power = form.elements.power_source.value;
    $('su-smarthvac').hidden = thermostat !== 'smarthvac';
    $('su-ha').hidden = thermostat !== 'home_assistant' && power !== 'home_assistant';
    $('su-shelly').hidden = power !== 'shelly';
    for (const e of form.querySelectorAll('.su-need-thermostat')) e.hidden = thermostat !== 'home_assistant';
    for (const e of form.querySelectorAll('.su-need-power')) e.hidden = power !== 'home_assistant';
  }

  function renderChecklist(cl) {
    const sec = $('su-checklist-sec'), list = $('su-checklist');
    if (!sec || !list || !cl) return;
    const item = (done, label, detail, action) => {
      const li = document.createElement('li');
      li.className = done ? 'cl-item cl-done' : 'cl-item';
      const badge = document.createElement('span');
      badge.className = 'cl-mark';
      badge.setAttribute('aria-hidden', 'true');
      badge.textContent = done ? '✓' : '○';
      const textWrap = document.createElement('span');
      textWrap.className = 'cl-text';
      const strong = document.createElement('strong');
      strong.textContent = label;
      textWrap.append(strong);
      if (detail) {
        const sub = document.createElement('span');
        sub.className = 'cl-detail';
        sub.textContent = detail;
        textWrap.append(sub);
      }
      li.append(badge, textWrap);
      if (action) li.append(action);
      return li;
    };
    const link = (href, label) => {
      const a = document.createElement('a');
      a.className = 'btn small';
      a.href = href;
      a.textContent = label;
      return a;
    };
    let ntfyAction;
    if (cl.ntfy_set) {
      ntfyAction = document.createElement('button');
      ntfyAction.type = 'button';
      ntfyAction.className = 'btn small';
      ntfyAction.textContent = 'Send test alert';
      ntfyAction.addEventListener('click', async () => {
        ntfyAction.disabled = true;
        say('su-ntfy-msg', 'Sending test alert…');
        try {
          const r = await post('/api/alerts/test', {});
          say('su-ntfy-msg', r.message || (r.sent ? 'Test alert sent.' : 'Could not send test alert.'), !r.sent);
        } catch (err) {
          say('su-ntfy-msg', err.message + '.', true);
        }
        ntfyAction.disabled = false;
      });
    } else {
      ntfyAction = link('/settings', 'Set up');
    }
    list.replaceChildren(
      item(cl.thermostat_ok, 'Thermostat', cl.thermostat_ok ? 'Connected' : 'Not configured'),
      item(cl.ntfy_set, 'Phone alerts (ntfy)', cl.ntfy_set ? 'Configured' : 'Optional', ntfyAction),
      item(cl.power_configured, 'Power monitor', cl.power_configured ? 'Configured' : 'Optional'),
      item(cl.bills_count > 0, 'Electric bills', cl.bills_count > 0 ? cl.bills_count + ' imported' : 'Optional', link('/bills', cl.bills_count > 0 ? 'Manage' : 'Upload')),
      item(cl.rooms_count > 0, 'Room sensors', cl.rooms_count > 0 ? cl.rooms_count + ' added' : 'Optional', link('/rooms', cl.rooms_count > 0 ? 'Manage' : 'Add')),
    );
    sec.hidden = false;
  }

  function show(view) {
    renderChecklist(view.checklist);
    $('su-answer').textContent = view.answer;
    $('su-restart').hidden = !view.restart_needed;
    $('su-signed').textContent = view.smarthvac_signed_in ? 'A sign-in is saved.' : 'No sign-in is saved yet.';
    $('su-token-hint').textContent = view.token_saved ? 'A token is saved. Leave this empty to keep it.'
      : 'In Home Assistant: your profile, Security, Long-lived access tokens. It is stored on this computer only.';
    $('su-power').replaceChildren(...(view.power_status || []).map(p => {
      const li = document.createElement('li');
      li.className = p.ok ? '' : 'su-bad';
      li.textContent = p.label + ' power (' + p.entity + '): ' + p.message + '.';
      return li;
    }));
    for (const name of RADIOS) form.elements[name].value = view.saved[name];
    for (const name of TEXT_FIELDS) form.elements[name].value = view.saved[name];
    for (const name of Object.keys(SELECTS)) fill(name, [], view.saved[name]);
    form.elements.ha_token.value = '';
    visible();
  }

  function values() {
    const body = {};
    for (const name of [...RADIOS, ...TEXT_FIELDS, ...Object.keys(SELECTS)]) body[name] = valueOf(name);
    if (form.elements.ha_token.value) body.ha_token = form.elements.ha_token.value;
    return body;
  }

  async function busy(button, message, work) {
    button.disabled = true;
    $('su-results').replaceChildren();
    say('su-msg', message);
    try { await work(); } catch (err) { say('su-msg', err.message + '.', true); }
    button.disabled = false;
  }

  $('su-find').addEventListener('click', ev => busy(ev.target, 'Asking Home Assistant…', async () => {
    const body = { ha_url: form.elements.ha_url.value };
    if (form.elements.ha_token.value) body.ha_token = form.elements.ha_token.value;
    const found = await post('/api/setup/find', body);
    for (const [name, kind] of Object.entries(SELECTS)) {
      let chosen = valueOf(name);
      if (!chosen && name === 'ha_climate_entity' && found.climate.length === 1) chosen = found.climate[0].entity_id;
      fill(name, found[kind], chosen);
    }
    say('su-msg', 'Found ' + found.climate.length + ' thermostat(s) and ' + found.power.length + ' power sensor(s). Choose them below, then Test and Save.');
  }));

  $('su-test').addEventListener('click', ev => busy(ev.target, 'Testing…', async () => {
    const result = await post('/api/setup/test', values());
    $('su-results').replaceChildren(...result.lines.map(line => {
      const li = document.createElement('li');
      li.className = line.ok ? '' : 'su-bad';
      li.textContent = (line.ok ? '' : 'Problem: ') + line.text;
      return li;
    }));
    say('su-msg', result.ok ? 'The test worked. Nothing has been saved yet.' : 'The test found a problem. Nothing has been saved.', !result.ok);
  }));

  form.addEventListener('submit', ev => {
    ev.preventDefault();
    busy(form.querySelector('[type=submit]'), 'Saving…', async () => {
      const view = await post('/api/setup/save', values());
      show(view);
      say('su-msg', view.restart_needed ? 'Saved. Restart HVAC Insight for the change to take effect.' : 'Saved.');
    });
  });
  form.addEventListener('change', visible);

  $('su-csv').addEventListener('submit', async ev => {
    ev.preventDefault();
    const button = ev.target.querySelector('[type=submit]');
    button.disabled = true;
    say('su-csv-msg', 'Importing… a year of readings can take a minute or two.');
    try {
      const result = await api('/api/setup/import-csv', { method: 'POST', body: new FormData(ev.target) });
      say('su-csv-msg', result.message);
    } catch (err) {
      say('su-csv-msg', 'Nothing imported: ' + err.message + '.', true);
    }
    button.disabled = false;
  });

  api('/api/setup').then(show).catch(err => say('su-answer', 'Could not load the setup: ' + err.message + '.', true));
})();
