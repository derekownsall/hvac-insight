# HVAC Insight — design

*2026-12-19. Status: implemented (see [README.md](../README.md) for current setup and feature status). Revision 4 (adds optional password login, multi-vendor sources, multi-system support, electric bills, backup/restore, and mobile dashboard).*

## 1. Intent

Build a measured, long-running record of how the house and its heat pump perform at every
outdoor condition, so the house's thermal performance (insulation, air tightness, windows, sun
exposure) has a defensible baseline. After any improvement the app shows the real,
weather-adjusted change with honest uncertainty, and in between it watches for problems: a heat
pump that can't keep up, a failing connection, slowly declining equipment. Control of the
thermostat is not needed.

## 2. Goals, non-goals, anti-goals

**Goals**
- Record thermostat state continuously, above all **when the heat pump runs** (to the second),
  plus indoor temperature and humidity, mode, setpoints, presets, fan and backup-heat state.
- Record outdoor weather in detail, including sun on each wall of the house, snow, and forecasts.
- Fit a **physical model of the house** and statistical baselines, and report house-performance
  numbers that stay comparable across seasons and years (section 6).
- An **improvements log** with attachments and **day tags**; before/after comparisons adjusted
  for weather, sun and settings.
- **Phone alerts** for the few things that need action.
- **What-if planning**: estimate the effect of an improvement before paying for it.

**Non-goals (for now)**
- Controlling the thermostat. The app is strictly **read-only** and never sends commands.
- Several independent houses in one instance, a native mobile app, or direct exposure on the public internet.

**Anti-goals**
- Numbers presented as fact that rest on patchy data, wrong settings, unusual days or a poorly
  fitting model. Every result carries its data basis, uncertainty and model-quality grade, and
  the app refuses to answer rather than guess.
- Silent data loss: gaps are detected, explained, alerted on, and excluded.
- Anything that changes the thermostat or the heat pump's behaviour.
- Alert fatigue: alerts only for conditions that need a human, with cooldowns.

## 3. Initial hardware findings (prototype spike)

- Equipment: 2-ton, 18.1 SEER2 variable-speed (inverter) heat pump,
  **no backup heat strips**. Thermostat: SmartHVAC thermostat (cloud type
  `THERMOSTAT-ECO`), configured as 1-stage heat pump with O/B valve, `auxHeatStages` 0. The
  thermostat switches the heat pump on and off; speed modulation inside the unit is invisible.
- Data path: unofficial SmartHVAC / Cielo cloud (sign-in, device list, live websocket), proven in
  an initial standalone prototype script.
  - Live push (`StateUpdate`, snake_case `action` block) arrives within seconds of any change:
    `equipment_status` (1 = running), `equipment_power`, `equipment_stage`,
    `equipment_status_timestamp` (Unix s, UTC), `fan_running`, `fan_running_timestamp`,
    `aux_power`, `mode`, `manual_settings.heat_set_point` / `cool_set_point`,
    `active_preset_id`, `hold_settings_active`, `action_source`,
    `lat_env_var.temperature` / `humidity`.
  - Device record (`GET /web/devices`): same under `preferences` (camelCase), plus `latEnv`,
    `equipmentSettings`, `presets` (Home 63 / Away 62 / Sleep 67 °F heat), `thresholdSettings`
    (thermostat's own compressor minimum on/off times), `deviceWeatherLocation` (ZIP 40000),
    `tempCalibrationOffset`, `humCalibrationOffset`.
  - Indoor temperature arrives in **whole °F**, humidity in whole %.
  - The thermostat can be read from an account it has been shared with.
  history no). If the share ends, data stops; the app must say so.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Own app: collector + SQLite + analysis engine + web dashboard | Analysis is custom anyway; few moving parts; reuses spike code. |
| B | Home Assistant + InfluxDB + Grafana | Generic charts for free, but HA does not support this thermostat and the analysis does not fit Grafana; three systems to run. |
| C | Official Cielo Connect API | Supported, but 2-minute polling (loses exact cycle times), key may need the primary account, no documented running-state field. Kept as fallback. |

*My call: A.*

## 5. Architecture

One Python 3.13 code base, four processes/jobs sharing one SQLite database (WAL mode):

1. **Collector** (always on). Live connection with reconnect and exponential back-off, token
   renewal, device-record fetch every 5 minutes as a backstop. Every raw message is written to
   an append-only table *before* parsing, so parsing bugs can be fixed and replayed.
   Detects gaps (no message and no successful record fetch for > 10 minutes) and records cause.
2. **Weather fetcher.** Hybrid **NOAA/NWS airport station + Open-Meteo** (both free, no key). Location from the ZIP via
   Open-Meteo geocoding, overridable in settings.
   - **Airport station (`source="station"`):** nearest NWS station discovered automatically (overridable via `nws_station`,
     or `"off"`). Polled every 15 min via NOAA Aviation Weather Center (`aviationweather.gov` METAR JSON, with
     `api.weather.gov` fallback), plus one-time historical backfill from IEM ASOS. Supplies measured **`temp`, `dew_point`,
     and recomputed `rh` only** (over water via `psychro`); station wind/gust/direction are intentionally left `NULL`
     because small AWOS airports report winds below 3 kt as 0 and disagree with reanalysis wind.
   - **Open-Meteo (`archive` / `obs` / `forecast`):** polled every 15 min (15-min and hourly obs + **7-day forecast**) and
     daily for settled archive rows. Supplies wind speed, gusts, direction, surface pressure, cloud cover, precipitation,
     snowfall, snow depth, shortwave (global), direct, diffuse and direct-normal radiation, and sunshine duration.
   - Psychrometric merging treats `(temp, dew_point, rh)` as one atomic group per row, clipping `dew_point ≤ temp` and
     recomputing `rh` consistently via `psychro`. Pressure fallbacks use the barometric formula from `elevation_m`.
   - Once at setup, refreshed yearly: **1991–2020 hourly history** for the location, used to
     build a **typical year** (TMY-style: for each calendar month, pick the most typical month
     by Finkelstein–Schafer statistics on temperature, sun, humidity and wind) with month×hour
     station-vs-archive bias correction when ≥ 200 overlap hours exist.
   - Sun on each wall (vertical surfaces facing N/E/S/W) and sun elevation/azimuth are computed locally with pvlib
     at each interval's midpoint from direct-normal and diffuse radiation (Perez transposition, ground reflectance 0.2,
     0.6 with snow on the ground), so archive, observed and typical-year data are treated identically.
3. **Analysis engine.** Nightly rebuild of cycles, daily summaries and all model fits; rolling
   refits; change detection; alert evaluation every 5 minutes. Results cached in tables with
   their fit window, data basis and quality grade.
4. **Web app** (FastAPI): server pages with interactive charts (Apache ECharts), JSON API, CSV
   export, file uploads for log attachments. Optional password login (scrypt + signed session cookie);
   intended for the home network and Tailscale (not the open internet).

**Notifications:** ntfy (phone push app). Initially the public ntfy.sh service with a long
random topic name kept in settings; move to a self-hosted ntfy container on the home server
when that exists. Messages contain only temperatures and states, nothing identifying.
*My call.*

**Where it runs:** target the home server as a Docker container (Tailscale only). Until then on
this PC as a background task started at sign-in; moving it = copying the data folder. *My call.*

**Sign-in:** one-time `hvac login` in a terminal (password typed, never stored; tokens stored in
the data folder). If renewal fails: collector logs a gap, dashboard red banner, phone alert.

**Libraries (my call):** aiohttp, FastAPI, numpy, scipy, pandas, statsmodels, pvlib.

## 6. Analysis engine

### 6.0 Ground rules (apply to everything below)
- Separate **heating** and **cooling** seasons; shoulder days (both or neither) handled per model.
- **Data sufficiency:** a day counts only with ≥ 95% coverage; excluded days: tagged unusual
  (6.12), configuration changes (6.11), gaps. Each result states n (days/hours/events) used.
- **Model quality grade** per fit, using ASHRAE Guideline 14 metrics on held-out data:
  CV(RMSE) and NMBE. Grade A/B/C/insufficient shown next to every number; results with
  "insufficient" are hidden behind a "show anyway" toggle.
- **Uncertainty:** standard errors corrected for autocorrelation (Newey–West / HAC) for
  regressions; block bootstrap (by week) for derived quantities; Kalman-filter covariance for the
  physical model. Every headline number is shown as value ± 90% interval.
- **Units:** °F, hours/minutes of runtime, BTU/h where a heat rate is estimated.

### 6.1 Cycles and duty cycle
From `equipment_status` transitions timed by `equipment_status_timestamp`: start, end, length,
off-time before, mode, stage, aux, indoor temperature and setpoint at start and end, outdoor
conditions averaged over the cycle. **Duty cycle** = fraction of each hour (and day) the heat
pump runs. Cycle statistics: run-length percentiles (p10/p50/p90), cycles per run-hour,
short off-times (< 5 min), share under 10 min, and short cycles (< 10 min, or
`compressorMinimumOnTime + 1` when configured; compressor-wear push alerts remain at 5 min).
Long mild runs are informational for variable-speed inverter units.

### 6.2 Daily summary
Runtime (heat/cool), duty cycle, cycles, mean cycle length, mean indoor temperature and
setpoint, mean outdoor temperature, ΔT = indoor − outdoor (heating) / outdoor − indoor
(cooling), degree-days at the fitted balance point (variable-base), wind, sun (global, per wall,
sunshine hours), snow, indoor humidity and humidity ratio, outdoor humidity ratio, coverage,
tags.

### 6.3 Statistical baseline: change-point regression (daily)
ASHRAE Guideline 14 / IPMVP-style models of daily runtime:
- Heating 3-parameter change-point: runtime = β₁ · HDD(T_b) + β₀ using hourly degree-hours
  `HDD = Σ max(0, T_b − T_eff) / 24` when hourly weather is available (avoiding Jensen's-inequality
  bias near the balance point). Effective outdoor temperature `T_eff = T_out − (T_in − T_ref)`
  constrains the setpoint effect to `+HLI` (never double-counted with `house_temp.out_eff`).
  Extended with centered wind × HDD/24, centered south-wall irradiance (`wall_s_kwh`, falling back
  to `sun_kwh`), and snow cover. Optional terms with `VIF > 10` are dropped.
- Balance point T_b is found on a 0.5 °F grid requiring ≥ 3 days on both the load and flat sides;
  when no candidate qualifies, the fit falls back to a 2-parameter linear model (`model_form="2P"`).
  Uncertainty uses block-bootstrap draws (re-running the grid search) with outlier-guarded MAD SD
  and Newey-West HAC bandwidth `⌊4(n/100)^(2/9)⌋`; lag-1 ρ respects calendar gaps.
- Cooling mirror model; 5-parameter model across both seasons when data spans them.
- Heating/cooling day classification uses thermostat mode and absence of opposite runtime (not `runtime > 0`),
  excluding mode-off days.
- Outputs: **heat-loss index** (minutes per °F-day), **balance point**, wind and sun
  coefficients, model grade. Fitted on rolling 60-day windows for trends and on any chosen period.

### 6.4 Physical model: grey-box thermal network (the core of "advanced")
A 2-resistance / 2-capacitance (2R2C) state-space model fitted to 15-minute data:

- States: indoor air temperature *Ti*, building mass temperature *Tm*.
- Inputs: outdoor temperature, sun on each wall and on the roof (global), wind speed,
  heat-pump on/off, an internal-gains profile (time-of-week, learned).
- Parameters: *UA* (envelope conductance, BTU/h·°F) split into a fixed part and a
  wind-dependent infiltration part (*UA_inf* · wind), air and mass capacitances *Ca*, *Cm*,
  air–mass coupling *Rm*, **solar apertures** per wall (effective ft² of sun admitted),
  internal gains level, and heat-pump delivered heat while running *Q_hp(T_out)*.
- Measurement model: the thermostat reading is the true air temperature rounded to whole °F
  plus a constant calibration offset; quantisation is modelled as noise of variance 1/12 °F²,
  and the exact times of each 1 °F step from the live feed are used as extra information.
- Estimation: Kalman filter likelihood, maximised with scipy (bounded L-BFGS-B), multiple starts;
  parameter uncertainty from the Hessian, checked with a block bootstrap. Fitted on rolling
  30-day windows (heating and cooling separately) and on chosen periods.
- **Identifiability (stated plainly in the app):** without a power meter, heat input is not
  measured. Idle periods (heat pump off) identify the *ratios* — time constant τ = C/UA, sun and
  wind effects relative to UA — robustly. Absolute UA (BTU/h·°F) is anchored by assuming the
  heat pump delivers its **rated capacity at that outdoor temperature** during long continuous
  runs in cold weather (rated 47 °F / 17 °F / 5 °F capacities from the VersaPro 2-ton data
  sheet, entered in settings). Absolute values are therefore labelled "estimated" with wider
  intervals; ratio metrics are primary.
- Outputs: τ (hours), UA and UA_inf, solar aperture per wall, internal gains, *Q_hp* curve
  vs outdoor temperature, one-step and multi-step prediction accuracy (grade).
- Model selection: compare 1R1C, 2R2C and 2R2C+wind by held-out likelihood / BIC; use the
  simplest adequate one, reported in the app.

### 6.5 Sun (solar gain)
- **Solar coefficient** from 6.3 (runtime per kWh/m² of sun) and **solar apertures per wall**
  from 6.4. If the house's orientation is set (bearing of the front wall), walls are labelled
  front/back/left/right. Wall terms are reported only when their uncertainty is small enough
  (they are correlated); otherwise only the total.
- **Night-only heat-loss index:** 6.3 on hours with the sun below the horizon (plus a 2-hour
  lag after sunset for stored heat): the cleanest insulation/air-tightness number.
- **Sunny vs cloudy pairs:** days within 3 °F mean outdoor temperature, clear vs overcast:
  runtime difference, runtime by hour of day, afternoon **indoor overshoot** above the heating
  setpoint while idle.
- Reported per season (deciduous trees change winter vs summer sun).

### 6.6 Can it keep up? (cold limit)
Two independent estimates, both shown:
- **Empirical:** hourly duty cycle vs outdoor temperature (sun-free hours) reports two distinct
  metrics for variable-speed inverter heat pumps:
  - **`continuous_run_f`:** 90th-percentile quantile regression (fitted on hours with duty > 0.3 or
    `T_out < T_b − 15 °F`) reaching 100% — the temperature where the unit runs continuously, not
    necessarily falling behind.
  - **`cannot_hold_f`:** 50% crossing of a logistic model on hours with `run_frac ≥ 0.98` and indoor
    missing setpoint by ≥ 1 °F outside recovery (steady setpoint ≥ 3 h) — the true limit when enough
    cannot-hold hours exist. `limit_f` uses `cannot_hold_f` when available and tags `limit_kind`.
- **Physical:** from 6.4, the outdoor temperature where heat loss at the setpoint
  (UA · ΔT − internal gains, no sun) equals *Q_hp* at max.
- Plus **hold time**: if the heat pump stopped at the coldest forecast temperature, how many
  hours until the house falls 10 °F (from τ). Shown with the 30-year local design temperature
  (99% heating design temperature computed from the normals).

### 6.7 Expected vs actual and forecasting
- **Hourly expected runtime** from a time-of-week-and-temperature model (TOWT, LBNL) extended
  with sun and wind, cross-checked by the physical model's simulation.
- Daily expected vs actual with interval; days outside the 95% interval are **flagged**, and
  CUSUM on standardised residuals flags **sustained drifts** (a slow change, not one odd day).
- **Forecast:** runtime and indoor temperature for the next 7 days from the forecast weather,
  including "will it keep up tonight?" (6.6).

### 6.8 Normal-year rating
Simulate the fitted models over the typical year (5.2), capping all covariates to their fitted
ranges and reporting per-covariate extrapolation shares: **heating hours and cooling hours in a
typical year** for this location, with interval. Also expressed as **`runtime_share`** (share of
8,760 h running; deprecated alias `full_capacity_share`). Downgraded to grade C if the balance
point was unobserved.

### 6.9 Humidity: air leakage and moisture
- Psychrometrics: convert indoor and outdoor temperature/RH (with pressure) to humidity ratio W.
- **Winter leakage indicator:** in steady-state, W_in − W_out ≈ moisture generation / (air
  exchange). Fit W_in − W_out against time-of-week (generation) and wind/ΔT (stack and wind
  driven exchange) to estimate a relative **air-exchange index**; it should fall after air
  sealing. Cross-check with UA_inf from 6.4.
- **Summer moisture removal:** indoor W vs outdoor W and runtime; flags high indoor humidity and
  long-run/low-dehumidification patterns.
- Comfort view: indoor RH and dew point bands; mould-risk hours (indoor RH > 60%) and
  dry-air hours (< 25%).

### 6.10 Setbacks and presets
- Detects every setback/recovery event (setpoint drops ≥ 2 °F, e.g. Sleep/Away presets).
- **Measured:** runtime during and after each setback vs matched non-setback days (weather-
  adjusted via 6.3).
- **Simulated:** with the physical model, rerun the same days with a constant setpoint; the
  difference is the setback's net effect, including recovery runtime and a terminal stored-energy
  correction `ΔE/C_a = (T_i,hold − T_i,set) + r_m(T_m,hold − T_m,set)` converted to runtime via
  `q(T_out,end)`. Reported explicitly as `runtime_min` (energy savings can differ when morning
  recovery occurs at lower outdoor temperatures and COP) per preset and per outdoor-temperature band.

### 6.11 Equipment health
- **Capacity index:** *Q_hp* at fixed outdoor temperatures (from 6.4), and recovery rate
  (°F gained per hour of running after a setback, adjusted for outdoor temperature and sun),
  tracked monthly; Bayesian online change-point detection and CUSUM flag step drops or slow
  decline. Filter changes and service visits from the log are marked on the chart.
- **Defrost detection (low confidence, informational):** complete heating calls ≥ 20 min where
  strict in-run indoor readings dip ≥ 1 °F and recover during the call while estimated outdoor
  coil temperature (`T_out − 12 °F`) is below 32 °F and below the outdoor dew point (`T_out` in
  17–42 °F). Treated as a rough clue (`defrost_possible`), never a confirmed fault.
- **Short cycling** (< 10 min default, or `compressorMinimumOnTime + 1`) and run-length percentiles;
  long continuous runs in mild weather are informational for modulating inverter heat pumps.
- **Configuration changes:** changes in `equipmentSettings`, `thresholdSettings` or calibration
  offsets are detected automatically, logged, and start a new baseline (no comparisons across).

### 6.12 Day tags and data quality
- Tags: guests, away, windows/doors open, fireplace or space heater, power outage, cooking
  event, illness/other, plus free text. Tagged days are excluded from baselines (still shown).
- **Suggested tags:** the app proposes a tag for flagged days (e.g. indoor temperature drop with
  heat pump running → "window open?"; no heat call with indoor well above setpoint → "other
  heat source?"; long gap → "power outage?"). The user accepts or dismisses.

### 6.13 Before/after comparison
For any log entry (or two date ranges):
- **Statistical:** fit 6.3 on the before period, predict the after period from its actual weather,
  compare with actual: savings % with ASHRAE Guideline 14 **fractional savings uncertainty**
  (autocorrelation-corrected), at 90% confidence.
- **Physical:** compare 6.4 parameter sets (UA, UA_inf, τ, solar apertures, *Q_hp*) before vs
  after, with intervals; this tells *what* changed (e.g. "infiltration down 18 ± 7%, conduction
  unchanged" after air sealing).
- **Normal-year effect:** both models over the typical year (6.8): "≈ 140 ± 40 fewer heating
  hours in a typical year".
- Refusals: < 14 days per side, after-period weather outside the before-period's range, model
  grade C or worse, or a configuration change in between.

### 6.14 What-if planner
Using the current fitted physical model, change parameters to represent an improvement (e.g.
attic insulation: conduction −15%; air sealing: infiltration −25%; window film: south aperture
−30%) and simulate the typical year: change in annual heating/cooling hours, cold limit, hold
time, and summer peak runtime. Preset scenarios plus free sliders; clearly labelled as estimates.

### 6.15 Cooling
Every analysis above that is stated for heating has a cooling counterpart, kept apart by season and mode: baselines
(whole-day and night-time, heat-gain index), the thermal model (with outdoor moisture, since part of the work is drying
air), sunny vs cloudy pairs (only days that cooled; the sun adds runtime; overshoot is counted above the cool setpoint,
running or not), hot limit and hold time, the forecast, setbacks (the setpoint raised), equipment health, before/after,
normal year, cost, the whole home, tag suggestions and alerts. The honesty rules are the same. **Untested on real
summer data:** thresholds and behaviour come from simulated data only.

## 7. Alerts (ntfy push)

| Alert | Rule | Cooldown |
|---|---|---|
| **Falling behind** | Heating, heat pump running continuously, indoor ≥ 2 °F below setpoint for 45 min, and not recovering (slope ≤ 0) | 3 h |
| **Won't keep up tonight** | Forecast (6.7) predicts indoor > 2 °F below setpoint within 24 h | once per event |
| **Falling behind (cooling)** | Cooling, running continuously, indoor ≥ 2 °F above setpoint for 45 min, and not cooling down | 3 h |
| **Cooling may not keep up** | Forecast predicts indoor > 2 °F above the cool setpoint within 24 h | once per event |
| **Data connection down** | No data for 20 min, or sign-in renewal failed, or parsing errors | 1 h, plus "restored" |
| **Unusual day** | Yesterday outside the 95% expected interval and not tagged | daily, morning |
| **Equipment trend** | Capacity index change-point or CUSUM alarm (6.11) | weekly |
| **Humidity** | Indoor RH > 60% for 24 h or < 25% for 48 h | daily |

Each alert links to the relevant dashboard page. Alerts can be muted per type.

## 8. Screens

- **Now** — live status (running/idle and since when), indoor temperature and humidity,
  setpoint/preset, outdoor and sun now, today's runtime vs expected, cold limit vs tonight's low,
  connection health.
- **Timeline** — zoomable: indoor, setpoint, outdoor, humidity; running bands; sun and night
  shading; snow; tags and log markers; model prediction overlay.
- **Days** — table and chart with expected-vs-actual bands, flags, tags (inline tagging),
  CSV export.
- **House performance** — heat-loss index (all-day and night-only), balance point, τ, UA and
  infiltration, wind coefficient, normal-year rating; monthly trends; model grades.
- **Sun** — solar coefficient, apertures per wall, sunny-vs-cloudy pairs, hourly profiles,
  overshoot.
- **Cold weather** — cold limit (both methods), duty cycle vs temperature, hold time, design
  temperature, 7-day forecast.
- **Humidity** — air-exchange index trend, moisture, comfort/mould/dry hours.
- **Setbacks** — per-preset measured and simulated effect by temperature band.
- **Equipment** — capacity index, recovery rate, cycles, short cycling, defrost, change-points.
- **Compare** — before/after (6.13).
- **What-if** — planner (6.14).
- **Log** — improvements, maintenance (filter changes, service), notes, attachments (photos,
  invoices, audit reports), auto-logged configuration changes.
- **Data health** — coverage, gaps and causes, connection events, model grades, last raw
  message, replay status.
- **Settings** — location, house orientation and housing type (`site_built` / `manufactured_hud`), heat-pump rated capacities, alert channel, daily digest hour, dead-man's heartbeat URL, sensor push token, and mutes.
- **Additional screens shipped since Revision 1** — **Now** 7-day heating & cost forecast strip, Pre-Heat & Setback Advisor, and Standards Scorecard (ENERGY STAR / ACCA Manual S / IECC & HUD 24 CFR 3280); **Summary report** (`/report`, 1-page printable PDF view); **Setup** (`/setup`); **Your house** (`/house`); **Your heat pump** (`/heatpump`); **Heat pumps** (`/systems`); **Rooms** (`/rooms`); **Power and cost** (`/power`); **Electric bills & utility CSVs** (`/bills`); and global **Plain / Technical** explanation mode.

Text sketch of **Now**:

```
 HEAT PUMP  RUNNING since 6:42 pm (18 min)       Indoor 68°F · 47%   Set 68°F  Heat · Home
 Outside 24°F · wind 9 mph · cloudy               Today 7 h 40 m run (expected 7 h 10 m ± 35 m)
 Sun today 1.2 kWh/m² (clear day ≈ 3.4) · sun saved ≈ 25 min of heating
 Tonight low 12°F · keeps up to ≈ 8°F (± 4) ✓      Hold time if it stopped: ≈ 9 h to 58°F
 Heat-loss index 9.8 min/°F·day (night-only 10.6) · normal-year 1,480 ± 90 heating h  [A]
 ● live OK · last update 4 s ago · coverage today 100%
```

## 9. Data model (SQLite)

- `raw_event(id, received_at, source ['live'|'record'], payload_json)` — append-only.
- `sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, stage,
  fan_running, aux_power, preset_id, hold_active, action_source)` — one row per change.
- `cycle(id, start_ts, end_ts, mode, stage, aux, indoor_start, indoor_end, setpoint, off_before_s,
  out_temp, defrost_suspected)`.
- `weather(ts, resolution, source ['obs'|'archive'|'forecast'|'normal'], temp, rh, dew_point,
  pressure, wind, gust, wind_dir, cloud, precip, snowfall, snow_depth, ghi, direct, diffuse, dni,
  sunshine_s, wall_n, wall_e, wall_s, wall_w, sun_elevation, sun_azimuth)` — W/m².
- `typical_year(ts, …same weather columns…)`.
- `day(date, …summary columns…, coverage_pct, excluded_reason)`.
- `model_fit(id, kind, window_start, window_end, params_json, cov_json, metrics_json, grade,
  created_at)`.
- `alert(id, kind, ts, message, sent, muted)`.
- `log_entry(id, date, category, title, details, auto)`, `attachment(id, log_entry_id, filename,
  path, uploaded_at)`.
- `day_tag(date, tag, note, suggested, accepted)`.
- `gap(start_ts, end_ts, cause)`, `config_change(ts, field, old, new)`, `setting(key, value)`.
- Reserved for later: `room_sample(ts, sensor_id, temp, rh)`, `power(ts, circuit, watts)`.

All timestamps UTC; displayed America/New_York. Raw data never deleted; derived tables can be
rebuilt from raw at any time (`hvac rebuild`).

## 10. Constraints and risks

- **Unofficial connection** may break with an MRCOOL app update: gap + alert + banner; raw kept
  for replay; fallback to the official Cielo Connect API (approach C) at 2-minute resolution.
- **Shared device** depends on the owner keeping the share.
- **No measured heat input**: absolute heat-rate numbers depend on rated-capacity anchoring
  (6.4); ratio metrics and before/after comparisons don't.
- **Whole-degree indoor readings**: handled in the measurement model (6.4) and by requiring
  enough events.
- **Weather is modelled, not measured at the house**; local shading not captured.
- **Statistical power:** meaningful house metrics need roughly 3–4 weeks of heating-season data;
  the normal-year rating and before/after need a range of cold and mild days. The app shows
  progress toward each ("cold limit: need 6 more hours below 20 °F").
- Data volume small (< 100 MB/year plus attachments); data folder included in home-server
  backups.

## 11. Later (needs hardware or other work)

- **Room sensors** (e.g. Zigbee or Bluetooth temperature/humidity sensors): uneven rooms, duct
  problems, better mass-temperature estimate. Schema reserved; a simple HTTP push endpoint and
  CSV import are the intended entry points.
- **Power monitor** (e.g. Emporia Vue on the heat-pump breakers): measured energy, true COP,
  cost; makes absolute UA identifiable without anchoring.
- **Outdoor/solar sensor** at the house.
- Control via the official API.

## 12. Left to the builder

Project layout, test approach (synthetic houses with known parameters for model tests is
recommended), chart details, optimiser settings, exact thresholds not stated here, Docker
packaging, back-off timings. The VersaPro 2-ton rated capacities at 47/17/5 °F must be looked up
from the data sheet (or entered by the user).
