/* Your house page. Nothing here talks to another site: every lookup is a POST to this app, which asks
   OpenStreetMap or PVGIS only when a button is pressed. Drawn with plain SVG (no map tiles). */
(function () {
  "use strict";
  var SVG = "http://www.w3.org/2000/svg";
  var COMPASS = ["north", "north-northeast", "northeast", "east-northeast", "east", "east-southeast", "southeast",
    "south-southeast", "south", "south-southwest", "southwest", "west-southwest", "west", "west-northwest",
    "northwest", "north-northwest"];
  var state = { house: null, candidate: null, area: null, building: null, front: null, busy: false, zoom: 1 };

  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function svg(tag, attrs, text) {
    var node = document.createElementNS(SVG, tag);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }
  function say(id, text, kind) {
    var node = clear($(id));
    if (text) node.appendChild(el("p", { "class": kind ? "status-" + kind : "" }, text));
  }
  function faces(b) { return COMPASS[Math.floor((((b % 360) + 360) % 360 + 11.25) / 22.5) % 16]; }
  function deg(b) { return Math.round(b) + "°"; }
  function hours(h) {
    var m = Math.round(h * 60);
    if (m < 60) return m + " minute" + (m === 1 ? "" : "s");
    var hh = Math.floor(m / 60), mm = m % 60;
    return hh + " hour" + (hh === 1 ? "" : "s") + (mm ? " " + mm + " minute" + (mm === 1 ? "" : "s") : "");
  }
  function answer(id, parts) {
    // parts: strings, or {num, unit} for the key number
    var p = el("p");
    parts.forEach(function (part) {
      if (typeof part === "string") { p.appendChild(document.createTextNode(part)); return; }
      p.appendChild(el("span", { "class": "num" }, part.num));
      if (part.unit) p.appendChild(el("span", { "class": "unit" }, part.unit));
    });
    clear($(id)).appendChild(p);
  }
  function waiting(id, text) { clear($(id)).appendChild(el("p", { "class": "waiting" }, text)); }

  function redirectLogin() {
    location.assign("/login?next=" + encodeURIComponent(location.pathname + location.search));
    return new Promise(function () {});
  }

  function post(url, body) {
    return fetch(url, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {})
    }).then(function (r) {
      if (r.status === 401) return redirectLogin();
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error(j.detail || "The request failed (HTTP " + r.status + ").");
        return j;
      });
    }, function () { throw new Error("Could not reach HVAC Insight. Is it still running?"); });
  }
  function busy(on, label) {
    state.busy = on;
    document.querySelectorAll("main button").forEach(function (b) { b.disabled = on; });
    if (!on && state.house) $("house-horizon-btn").disabled = !state.house.located;
    if (label) say("house-locate-msg", label);
  }

  // ---------------------------------------------------------------- step 1: where
  function showWhere(h) {
    if (!h.located) {
      waiting("house-where", "Not found yet. Until it is, the sun is worked out for the middle of town" +
        (h.location_name ? " (" + h.location_name + ")" : "") + ", with walls facing straight north, east, south and west.");
      return;
    }
    answer("house-where", ["The house is at ", { num: h.lat.toFixed(5) + ", " + h.lon.toFixed(5) },
      h.area_ft2 ? ", a footprint of about " + Math.round(h.area_ft2).toLocaleString() + " sq ft." : "."]);
  }

  function find(ev) {
    ev.preventDefault();
    var query = $("house-query").value.trim();
    if (!query) { say("house-locate-msg", "Type a street address, paste a map link, or enter coordinates.", "problem"); return; }
    busy(true, "Looking it up.");
    post("/api/house/locate", { query: query }).then(function (j) {
      busy(false);
      say("house-locate-msg", j.message || "", j.message ? "caution" : null);
      showCandidates(j.candidates || []);
      if (j.candidates && j.candidates.length) choose(j.candidates[0]);
    }).catch(function (e) { busy(false); say("house-locate-msg", e.message, "problem"); });
  }

  function showCandidates(list) {
    var ul = clear($("house-candidates"));
    ul.hidden = list.length < 2;
    list.forEach(function (c, i) {
      var li = el("li");
      var b = el("button", { type: "button", "class": "btn small", "data-i": String(i) }, "Use this one");
      b.addEventListener("click", function () { choose(c); });
      li.appendChild(el("span", {}, c.label + " "));
      li.appendChild(b);
      ul.appendChild(li);
    });
  }

  function choose(c) {
    state.candidate = c;
    say("house-locate-msg", "Found: " + c.label + ". Looking for building outlines nearby.");
    busy(true);
    post("/api/house/buildings", { lat: c.lat, lon: c.lon }).then(function (area) {
      busy(false);
      say("house-locate-msg", "Found: " + c.label + ".");
      state.area = area;
      $("house-pick-actions").hidden = false;
      if (!area.buildings.length) {
        state.building = null;
        $("house-plan").hidden = true;
        if ($("house-plan-zoom")) $("house-plan-zoom").hidden = true;
        $("house-fronts").hidden = true;
        $("house-save").hidden = true;
        say("house-pick-msg", area.message, "caution");
        return;
      }
      state.zoom = 1;
      $("house-save").hidden = false;
      say("house-pick-msg", "Tap or click your house on the plan. North is up.");
      var first = area.buildings.filter(function (b) { return b.id === area.suggested; })[0] || area.buildings[0];
      pick(first);
    }).catch(function (e) {
      busy(false);
      $("house-pick-actions").hidden = false;
      $("house-save").hidden = true;
      say("house-pick-msg", e.message + " You can still enter the front direction by hand below.", "problem");
    });
  }

  // ---------------------------------------------------------------- step 2: the plan
  function pick(b) {
    state.building = b;
    state.front = b.front !== null ? b.front : b.walls[0];
    drawPlan();
    drawFronts();
  }

  function drawPlan() {
    var area = state.area, box = $("house-plan"), zoomBar = $("house-plan-zoom");
    box.hidden = false;
    if (zoomBar) zoomBar.hidden = false;
    var R = 70;
    var z = Math.max(1, Math.min(5, state.zoom || 1));
    var half = R / z;
    var focus = state.building ? centre(state.building) : [0, 0];
    var cx = z > 1 ? Math.max(-R + half, Math.min(R - half, focus[0])) : 0;
    var cy = z > 1 ? Math.max(-R + half, Math.min(R - half, -focus[1])) : 0;
    var vbX = (cx - half).toFixed(2), vbY = (cy - half).toFixed(2), vbW = (2 * half).toFixed(2);
    var root = svg("svg", { viewBox: vbX + " " + vbY + " " + vbW + " " + vbW, role: "img",
      "aria-label": "Plan of the buildings and streets around the house, north up" });
    root.appendChild(svg("rect", { x: -R, y: -R, width: 2 * R, height: 2 * R, "class": "plan-ground" }));
    area.streets.forEach(function (s) {
      var pts = s.line.map(function (p) { return p[0].toFixed(2) + "," + (-p[1]).toFixed(2); }).join(" ");
      var named = s.name && ["footway", "path", "service", "cycleway", "steps"].indexOf(s.highway) < 0;
      root.appendChild(svg("polyline", { points: pts, "class": named ? "plan-street" : "plan-way" }));
    });
    area.streets.forEach(function (s) {
      if (!s.name || ["footway", "path", "service", "cycleway", "steps"].indexOf(s.highway) >= 0) return;
      var mid = s.line[Math.floor(s.line.length / 2)];
      var x = Math.max(-R + 8, Math.min(R - 30, mid[0])), y = Math.max(-R + 6, Math.min(R - 4, -mid[1]));
      root.appendChild(svg("text", { x: x, y: y, "class": "plan-street-name" }, s.name));
    });
    area.buildings.forEach(function (b) {
      var pts = b.outline.map(function (p) { return p[0].toFixed(2) + "," + (-p[1]).toFixed(2); }).join(" ");
      var poly = svg("polygon", { points: pts, tabindex: "0", role: "button",
        "class": "plan-building" + (state.building && b.id === state.building.id ? " picked" : ""),
        "aria-label": b.label + ", about " + b.area_ft2 + " sq ft" + (b.id === area.suggested ? " (best match)" : "") });
      poly.appendChild(svg("title", {}, b.label + ", about " + b.area_ft2 + " sq ft"));
      poly.addEventListener("click", function () { pick(b); });
      poly.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(b); } });
      root.appendChild(poly);
    });
    if (state.building) {
      var c = centre(state.building), a = state.front * Math.PI / 180, L = 14;
      var x2 = c[0] + L * Math.sin(a), y2 = -(c[1] + L * Math.cos(a));
      root.appendChild(svg("line", { x1: c[0], y1: -c[1], x2: x2, y2: y2, "class": "plan-front" }));
      root.appendChild(svg("circle", { cx: x2, cy: y2, r: 1.8, "class": "plan-front-tip" }));
      root.appendChild(svg("text", { x: x2 + 5 * Math.sin(a), y: y2 - 5 * Math.cos(a) + 1.2, "class": "plan-label",
        "text-anchor": "middle" }, "front"));
    }
    // north arrow and a 50 ft scale bar
    root.appendChild(svg("path", { d: "M " + (R - 9) + " " + (-R + 16) + " L " + (R - 9) + " " + (-R + 5) + " M " + (R - 12) + " " + (-R + 9) + " L " + (R - 9) + " " + (-R + 5) + " L " + (R - 6) + " " + (-R + 9), "class": "plan-north" }));
    root.appendChild(svg("text", { x: R - 11, y: -R + 22, "class": "plan-label" }, "N"));
    var ft50 = 15.24;
    root.appendChild(svg("line", { x1: -R + 5, y1: R - 6, x2: -R + 5 + ft50, y2: R - 6, "class": "plan-scale" }));
    root.appendChild(svg("text", { x: -R + 5, y: R - 9, "class": "plan-label" }, "50 ft"));
    clear(box).appendChild(root);
  }

  function centre(b) {
    var sx = 0, sy = 0;
    b.outline.forEach(function (p) { sx += p[0]; sy += p[1]; });
    return [sx / b.outline.length, sy / b.outline.length];
  }

  function frontButtons(walls, current, onPick, streetBearing) {
    var box = clear($("house-fronts"));
    box.hidden = false;
    box.appendChild(el("p", { "class": "details" }, "Which wall is the front?"));
    var row = el("div", { "class": "house-row", role: "group", "aria-label": "Front of the house" });
    walls.forEach(function (w) {
      var text = "Faces " + faces(w) + " (" + deg(w) + ")";
      var b = el("button", { type: "button", "class": "btn", "aria-pressed": String(Math.abs(w - current) < 0.05) }, text);
      b.addEventListener("click", function () { onPick(w); });
      row.appendChild(b);
    });
    box.appendChild(row);
  }

  function drawFronts() {
    var b = state.building;
    frontButtons(b.walls, state.front, function (w) { state.front = w; drawPlan(); drawFronts(); });
    var street = b.street;
    var parts = ["This one: ", b.label + ", about ", { num: Math.round(b.area_ft2).toLocaleString(), unit: " sq ft" },
      ". Its front faces " + faces(state.front) + " (" + deg(state.front) + ")"];
    if (street && street.name && b.front !== null && Math.abs(b.front - state.front) < 0.05) {
      parts.push(", toward " + street.name + ".");
    } else parts.push(".");
    answer("house-walls-answer", parts);
  }

  function saved(j, what) {
    state.house = j.house;
    state.building = null;          // the stored house is shown from now on
    $("house-plan").hidden = true;
    if ($("house-plan-zoom")) $("house-plan-zoom").hidden = true;
    $("house-pick-actions").hidden = true;
    var r = j.result || {};
    var note = what;
    if (r.recomputed) note += " The sun on each wall was worked out again for " + (r.sun_rows || 0).toLocaleString() +
      " weather rows; the thermal model refits at the next nightly run.";
    render();
    return note;
  }

  function saveHouse() {
    var b = state.building;
    if (!b) return;
    busy(true);
    post("/api/house/save", { lat: b.lat, lon: b.lon, walls: b.walls, front: state.front, area_ft2: b.area_ft2 })
      .then(function (j) { busy(false); say("house-pick-msg", saved(j, "Saved."), "ok"); })
      .catch(function (e) { busy(false); say("house-pick-msg", e.message, "problem"); });
  }

  function saveLocation() {
    var c = state.candidate;
    if (!c) return;
    busy(true);
    post("/api/house/location", { lat: c.lat, lon: c.lon })
      .then(function (j) { busy(false); say("house-pick-msg", saved(j, "Location saved."), "ok"); })
      .catch(function (e) { busy(false); say("house-pick-msg", e.message, "problem"); });
  }

  function manual(ev) {
    ev.preventDefault();
    var v = parseFloat($("house-bearing").value);
    if (!isFinite(v) || v < 0 || v > 360) {
      say("house-pick-msg", "Enter the direction the front faces as a number from 0 to 360.", "problem");
      return;
    }
    var body = { front: v };
    if (state.candidate) { body.lat = state.candidate.lat; body.lon = state.candidate.lon; }
    busy(true);
    post("/api/house/save", body)
      .then(function (j) { busy(false); say("house-pick-msg", saved(j, "Saved: the front faces " + faces(v) + "."), "ok"); })
      .catch(function (e) { busy(false); say("house-pick-msg", e.message, "problem"); });
  }

  function setFront(w) {
    busy(true);
    post("/api/house/front", { front: w })
      .then(function (j) { busy(false); say("house-pick-msg", saved(j, "The front now faces " + faces(w) + "."), "ok"); })
      .catch(function (e) { busy(false); say("house-pick-msg", e.message, "problem"); });
  }

  function clearWhat(what, msgId, text) {
    busy(true);
    post("/api/house/clear", { what: what })
      .then(function (j) { busy(false); say(msgId, saved(j, text), "ok"); })
      .catch(function (e) { busy(false); say(msgId, e.message, "problem"); });
  }

  function showWalls(h) {
    $("house-compass").hidden = !h.walls_from_house;
    if (state.building) return; // picking in progress: the plan and its answer stay
    if (!h.walls_from_house) {
      $("house-fronts").hidden = true;
      waiting("house-walls-answer", h.front !== null
        ? "No building picked. The walls are taken to face straight north, east, south and west, and the front " + faces(h.front) + "."
        : "No building picked yet. Find the house above, then click it on the plan; the walls are taken to face straight north, east, south and west until then.");
      return;
    }
    var walls = h.walls.map(function (w) { return w.azimuth; });
    answer("house-walls-answer", ["The front faces " + (h.front_faces || "?") + " (", { num: deg(h.front) },
      "); the other walls face " + h.walls.filter(function (w) { return !w.front; }).map(function (w) { return w.faces; }).join(", ") + "."]);
    frontButtons(walls, h.front, setFront);
  }

  // ---------------------------------------------------------------- step 3: the horizon
  function showHorizon(h) {
    $("house-horizon-btn").disabled = !h.located || state.busy;
    $("house-horizon-clear").hidden = !h.horizon;
    if (!h.located) {
      $("house-sky").hidden = true;
      waiting("house-horizon-answer", "Find the house first; the hills are read at its location.");
      return;
    }
    drawSky(h);
    var w = h.sun.winter;
    if (!h.horizon) {
      waiting("house-horizon-answer", "The horizon is not read yet, so the land is taken to be flat: on Dec 21 the sun is up for " +
        hours(w.daylight_h) + ".");
    } else if (w.blocked_h < 0.05) {
      answer("house-horizon-answer", ["On Dec 21 the hills block ", { num: "no" }, " direct sun: it shines from " +
        w.first_direct + " to " + w.last_direct + "."]);
    } else {
      answer("house-horizon-answer", ["On Dec 21 the hills block about ", { num: hours(w.blocked_h) }, " of direct sun, out of " +
        hours(w.daylight_h) + " the sun is up" + (w.first_direct ? "; it reaches the house from " + w.first_direct + " to " + w.last_direct + "." : ".")]);
    }
  }

  function drawSky(h) {
    var box = $("house-sky");
    box.hidden = false;
    var W = 720, H = 250, top = 18, bottom = 32, left = 42, right = 14, maxEl = 80;
    function x(az) { return left + (az / 360) * (W - left - right); }
    function y(e) { return top + (1 - Math.max(e, 0) / maxEl) * (H - top - bottom); }
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
      "aria-label": "The sun's path on Dec 21, Mar 20 and Jun 21 against the hills around the house" });
    [0, 20, 40, 60, 80].forEach(function (e) {
      root.appendChild(svg("line", { x1: left, x2: W - right, y1: y(e), y2: y(e), "class": "sky-grid" }));
      root.appendChild(svg("text", { x: left - 6, y: y(e) + 4, "class": "sky-tick", "text-anchor": "end" }, e + "°"));
    });
    ["N", "NE", "E", "SE", "S", "SW", "W", "NW", "N"].forEach(function (t, i) {
      root.appendChild(svg("text", { x: x(i * 45), y: H - 8, "class": "sky-tick", "text-anchor": "middle" }, t));
    });
    var names = { winter: "Dec 21", equinox: "Mar 20", summer: "Jun 21" };
    ["summer", "equinox", "winter"].forEach(function (k) {
      var path = (h.sun.paths[k] || []).filter(function (p) { return p[1] > -1; });
      if (!path.length) return;
      var pts = path.map(function (p) { return x(p[0]).toFixed(1) + "," + y(p[1]).toFixed(1); }).join(" ");
      root.appendChild(svg("polyline", { points: pts, "class": "sky-sun sky-" + k }));
      var peak = path.reduce(function (a, b) { return b[1] > a[1] ? b : a; });
      root.appendChild(svg("text", { x: x(peak[0]), y: y(peak[1]) - 6, "class": "sky-label", "text-anchor": "middle" }, names[k]));
    });
    var prof = h.horizon || [[0, 0], [360, 0]];
    var line = prof.slice();
    if (line[0][0] > 0) line.unshift([0, line[line.length - 1][1]]);
    if (line[line.length - 1][0] < 360) line.push([360, line[0][1]]);
    var d = "M " + x(0) + " " + y(0) + " " + line.map(function (p) { return "L " + x(p[0]).toFixed(1) + " " + y(p[1]).toFixed(1); }).join(" ") +
      " L " + x(360) + " " + y(0) + " Z";
    root.appendChild(svg("path", { d: d, "class": "sky-hills" }));
    root.appendChild(svg("line", { x1: left, x2: W - right, y1: y(0), y2: y(0), "class": "sky-flat" }));
    clear(box).appendChild(root);
  }

  // ---------------------------------------------------------------- wiring
  function render() {
    var h = state.house;
    showWhere(h);
    showWalls(h);
    showHorizon(h);
  }

  function load() {
    fetch("/api/house").then(function (r) {
      if (r.status === 401) return redirectLogin();
      return r.json();
    }).then(function (h) {
      if (!h) return;
      state.house = h;
      render();
    }).catch(function () { waiting("house-where", "Could not load the house details. Reload the page to try again."); });
  }

  function setZoom(next) {
    if (!state.area) return;
    state.zoom = Math.max(1, Math.min(5, next));
    drawPlan();
  }
  if ($("house-zoom-in")) $("house-zoom-in").addEventListener("click", function () { setZoom((state.zoom || 1) * 1.5); });
  if ($("house-zoom-out")) $("house-zoom-out").addEventListener("click", function () { setZoom((state.zoom || 1) / 1.5); });
  if ($("house-zoom-reset")) $("house-zoom-reset").addEventListener("click", function () { setZoom(1); });

  $("house-find").addEventListener("submit", find);
  $("house-manual").addEventListener("submit", manual);
  $("house-save").addEventListener("click", saveHouse);
  $("house-save-location").addEventListener("click", saveLocation);
  $("house-compass").addEventListener("click", function () {
    state.building = null;
    $("house-plan").hidden = true;
    if ($("house-plan-zoom")) $("house-plan-zoom").hidden = true;
    clearWhat("walls", "house-pick-msg", "The walls face straight north, east, south and west again.");
  });
  $("house-horizon-clear").addEventListener("click", function () {
    clearWhat("horizon", "house-horizon-msg", "The land is taken to be flat again.");
  });
  $("house-horizon-btn").addEventListener("click", function () {
    busy(true);
    say("house-horizon-msg", "Reading the horizon.");
    post("/api/house/horizon").then(function (j) {
      busy(false);
      say("house-horizon-msg", saved(j, "Horizon saved."), "ok");
    }).catch(function (e) {
      busy(false);
      render();
      say("house-horizon-msg", e.message + " You can skip this: the land is then taken to be flat.", "problem");
    });
  });
  load();
})();
