# HVAC Insight operations guide

HVAC Insight only reads. It listens to the thermostat's cloud feed, fetches weather, and never sends a command to the
thermostat. This guide covers running it day to day. Commands are run from the project folder  with
`.venv\Scripts\python -m hvac ...`.

## Start and stop

- Start by hand: `python -m hvac run` (collector, weather, nightly analyses, alerts and the dashboard at
  http://localhost:8765). Stop with Ctrl+C; it finishes what it is doing and exits.
- Collector and jobs without the dashboard: `python -m hvac run --no-web`.
- Only one copy can run per data folder (`hvac.lock`). A second start refuses and says so.
- Scheduled-task copy: `python -m hvac stop` signals a clean shutdown (or `schtasks /End /TN "HVAC Insight"`), and `schtasks /Run /TN "HVAC Insight"` starts it.

## Start at sign-in or boot

`python -m hvac install-startup` registers a Windows task "HVAC Insight" that runs the app (no console window) when you
sign in, with a 15-minute watchdog. Add `--at-boot` from an Administrator prompt to register boot-time `S4U` startup so
the collector resumes automatically after overnight Windows Update reboots before anyone signs in.
`python -m hvac install-startup --remove` removes it. Nothing is registered unless you run the command. The app
restarts a crashed job itself after 60 seconds; start-up errors go to `data/logs/hvac.log`.

## Signing in again

The password is typed by you at `python -m hvac login`; it is used once to get tokens and is never stored. The tokens are
in `session.json` in the data folder. If the Health page or an alert says the sign-in was refused (password changed,
session expired), run `python -m hvac login` again. The running app picks up the new tokens within a few minutes (no restart needed); until
then it stops asking the cloud with the rejected sign-in, apart from one more try every 6 hours.

## Wrong PC clock, offline thermostat, outages

- A thermostat the cloud reports as offline is recorded as a gap ("thermostat offline"), not as its last state.
- A PC clock set before 2025 is ignored; a clock put back makes no gap; a gap made by a clock that ran ahead is removed
  once the clock is right. `python -m hvac rebuild` (run with the clock right) also repairs gaps.
- A connection alert that could not reach ntfy is delivered afterwards. The Health page shows when the weather was last
  fetched; after an outage the missing archive days are fetched from the last stored day on.

## Where the data lives

Folder from the environment variable `HVAC_DATA` (default: `data` in the project folder; `/data` in Docker):

- `hvac.sqlite3` everything recorded (raw events are never changed or deleted) plus all derived tables
- `session.json` the thermostat sign-in tokens
- `attachments/` files uploaded to the house log
- `logs/hvac.log` rotating log, 5 files of 2 MB

`session.json` and `data/` are git-ignored; never commit them.

## Backup and restore

The easy way is `python -m hvac backup` (share-safe redacted backup, or `python -m hvac backup --full` for an unredacted
local disaster-recovery backup) or the Setup page's download button, and `python -m hvac restore` (see the
README). While running, HVAC Insight also saves rolling weekly local backups under `data/backups/`. To copy the files by hand instead:

With more than one heat pump there is also a `system-2.sqlite3` (and so on) beside it: back these up the same way.

Stop the app, then copy the whole data folder somewhere safe. To restore, stop the app, **first delete any
`hvac.sqlite3-wal` and `hvac.sqlite3-shm` (and `system-*.sqlite3-wal` / `-shm`) in the data folder**, then put the backup
back and start it. Those files belong to the database that was there before; left beside a restored file they can
damage it.
The database runs in WAL mode, so copy `hvac.sqlite3` together with any `hvac.sqlite3-wal` and `hvac.sqlite3-shm` files,
or make a consistent copy while running with `sqlite3 hvac.sqlite3 ".backup backup.sqlite3"`.

## Rebuilding derived data

Everything except the raw events, the weather and the house log can be recomputed.

- The commands that write (`collect`, `replay`, `rebuild`, `analyze`, `import-raw`) refuse to run while the app is running (they
  take the same lock); stop the app first. After upgrading from a version before the stored-fit markers, run
  `python -m hvac analyze --rebuild` once so the trend charts have their rolling windows.
- `python -m hvac analyze` runs the analyses now; `python -m hvac analyze --rebuild` first rebuilds every cycle and day
  from the first sample.
- `python -m hvac rebuild` replays the raw events into samples and configuration changes, rebuilds every derived table and
  re-runs the analyses, for every heat pump. Use it after a parser fix or if derived tables look wrong. It is safe to
  interrupt: the replay is all or nothing, and unfinished analyses are redone at the next start. Edits and files on
  automatic log entries are kept.
- The nightly run happens at 02:00 local time, and once at start-up if the last run is more than a day old.

## First-time setup of the house

Settings are on the Settings page or `python -m hvac settings set KEY VALUE` (`python -m hvac settings` lists them):

- `lat`, `lon` the house location (the first run learns it from the thermostat). Then run
  `python -m hvac weather normals` once to build the typical weather year (a long one-time download).
- `house_front_bearing` compass bearing of the front of the house in degrees (0 = north, 90 = east). The Sun page then
  names the walls front, back, left and right; without it they are shown as north, east, south and west. The Your house
  page (below) sets `lat`, `lon` and this for you, from the map.
- `rated_btuh_47`, `rated_btuh_17`, `rated_btuh_5` the heat pump's rated heating output (BTU/h) at 47, 17 and 5 F
  outdoors. Without them the thermal model shows only normalised values; with them it can express its results in BTU/h.
  The "Your heat pump" page fills them in from the certified record (below) instead of typing them.
- `tz` the time zone used for "day" boundaries (default America/New_York).
- `nws_station` ICAO/FAA airport station ID (e.g. `KORD`) for live temperature and dew point via NOAA
  `aviationweather.gov` / NWS (`api.weather.gov` fallback) and historical backfill via IEM ASOS. Leave blank to
  auto-detect the nearest airport; set to `off` to use Open-Meteo only. Run `python -m hvac weather station` to
  backfill or refresh station observations.
- `elevation_m` site elevation in metres (used for barometric pressure fallbacks in psychrometric calculations).
- `floor_area_sqft` conditioned floor area in square feet (unlocks envelope load-per-ft² benchmarking on the Scorecard and Printable Report).
- `housing_type` `site_built` (IECC envelope benchmarks, default) or `manufactured_hud` (HUD 24 CFR 3280 thermal standards and underbelly/crossover-duct guidance).

Spike recordings from earlier experiments can be loaded with `python -m hvac import-raw FILE.jsonl`.

## Your heat pump's ratings

The thermostat does not report the heat pump's make, model or size, so the ratings come from ENERGY STAR's public
certification records (data.energystar.gov, no account needed; only the model number is sent). On the "Your heat pump"
page type the model number from the outdoor unit's label (for example `MVP-24-HP-C-230A00-O`), press
"Look up certified ratings", pick the installed indoor unit (the air handler's label) and press "Use the chosen
pairing's ratings". From a command prompt:

```
python -m hvac specs lookup MVP-24-HP-C-230A00-O
python -m hvac specs apply MVP-24-HP-C-230A00-O --indoor MVP-24-HP-MUAH-230A00-O
python -m hvac specs show
```

`apply` needs `--ahri NUMBER` too when one indoor unit has several certificates. It stores `rated_btuh_47/17/5`,
`rated_cooling_btuh`, `seer2`, `eer2`, `hspf2`, `cop_5f`, `ahri_ref`, `outdoor_model`, `indoor_model`, `heat_pump_name`,
`refrigerant` and `specs_source` (which record and when). A value the record lacks is left as it was. When the heating
capacities change, the thermal model's stored past windows are recomputed on the next nightly run (or, with the app
stopped, at once with `python -m hvac analyze`); the equipment and cold-weather pages follow. If ENERGY STAR cannot be reached the page says
so and nothing is changed; the capacities can still be typed on the Settings page.

## Your house: location, walls and hills

The Your house page (`/house`) works out the sun data from public maps, in three steps. Nothing is looked up until you
press a button, and the lookups run on this computer's HVAC Insight, not in the browser.

1. **Find the house.** Type the street address, or paste a map link or coordinates, and press "Find my house". An address
   is sent to OpenStreetMap (Nominatim); coordinates and map links are read on this computer. Only the location found is
   kept, never the typed address.
2. **Pick the building.** The building outlines within about 60 m (OpenStreetMap, through the Overpass API) are drawn
   north up. Click the house. Its walls are taken from the outline (the main edge direction), and the front defaults to the
   wall facing the nearest street; choose another wall if that is wrong, then "Save this house". If no outline is mapped,
   enter which way the front faces in degrees instead, or save just the location.
3. **Read the horizon.** "Read the horizon" asks the EU's PVGIS service for the hills around the house (coordinates only).
   The page shows the sun's path on Dec 21, Mar 20 and Jun 21 against them and how long the hills hide the sun on Dec 21.
   "Use a flat horizon" forgets it.

Each request names the app with a generic User-Agent, carries no personal data, and at most one goes to each service per
second. The weather service only ever gets the location rounded to about 1 km.

What is stored: `lat`/`lon` (the house), `house_wall_azimuths` (the four wall directions), `house_front_bearing`,
`house_footprint_area_ft2` and `house_horizon`. The weather columns `wall_n`, `wall_e`, `wall_s`, `wall_w` then hold the sun
on the house's real wall nearest north, east, south and west, and no direct sun reaches a wall while the sun is behind
the hills. Saving a new location, walls or horizon recomputes the stored sun columns and the daily rows straight away,
and the thermal model refits at the next nightly run (02:00). Changing only which wall is the front renames the walls.

The same from the command line (the app may keep running):

- `python -m hvac house locate "ADDRESS, MAP LINK OR COORDINATES"` stores the location and lists the buildings around it
  with their OpenStreetMap numbers.
- `python -m hvac house pick NUMBER` uses that building (`--front DEGREES` to choose the front yourself).
- `python -m hvac house front DEGREES` makes another wall the front (with no building picked, it squares the walls to it).
- `python -m hvac house horizon` reads the hills; `python -m hvac house horizon --clear` forgets them.
- `python -m hvac house show` prints what is stored.
- `python -m hvac weather recompute-sun` recomputes the stored sun columns by hand (the page and the commands above do it
  themselves).

## Electric bills

On the Electric bills page (`/bills`) choose your utility's PDF bill. It is read on this computer with `pypdf`, sent
nowhere and never written to disk. The page fills in the billing period, kWh, total, usage charges, fixed charges and
price per kWh, shows the line each came from, and saves nothing until you have checked them and pressed "Save this bill".
Only those numbers are stored: no name, address or account number. Bills can also be typed in.

Utility layouts differ, so the reader does not guess: a number it cannot identify is left empty, and two different
candidates give none. Scans and photos (no text in the PDF) and password-protected files cannot be read. The limit is
10 MB and 20 pages. Check what is filled in against the bill, especially on a first bill from a utility.

Price per kWh is what one more kWh costs: (usage charges + their proportional share of taxes and franchise fees) / kWh.
Customer and other monthly charges are left out, as are demand (kW) charges, late fees, deposits and earlier balances.
If the lines found do not add up to the bill's total (more than 2% off), no price is filled in. The end date of a period
is the next period's start, so two bills that share a read date do not overlap.

The price in use is the saved bill covering today, else the latest saved bill, else the `electricity_price` setting.

Dollar figures (typical-year heating cost on the bills page; 7-day forecast strip; Printable Report; What-if and Before/after) need both a price and the heat
pump's power draw while heating. The draw comes from: (1) the dedicated heat-pump power monitor once it has enough running coverage,
else (2) whole-home utility CSV regression (`POST /api/bills/smarthub` or CSVs placed in `data/imports/`, supporting both hourly and daily SmartHub / utility kWh exports),
else (3) a rough estimate from the certified rating.
Backup heat strips are tracked separately.

The typical year's cooling cost on the bills page works the same way: the measured average draw once the monitor has an
hour of cooling, until then a rough estimate (rated cooling BTU/h / SEER2). Once there has been cooling, the table of
bills also shows each period's cooling hours beside its heating hours.

## Cooling

The cooling figures mirror the heating ones, with the setting read the other way round: the house "falls behind" when
it stays above the cool setting, and a summer setback is raising the setting. They refuse, saying what is missing,
until there are enough cooling days or hours, and the pages work with no cooling at all. **They have been tested only
on simulated data, not on a real summer.** Expect to check them against what the house actually does, and to adjust
alert thresholds, after the first warm season.

- Typical year: the heating and the cooling hours each need only their own baseline, so a first summer gets cooling
  hours and cost before there has been any heating (and the reverse).
- The cooling baseline leaves outdoor mugginess out when it moved with the temperature too closely to tell apart.
- Sun page: sunny against overcast days also for cooling days (only days the heat pump cooled; humidity is not matched).
- Day tags suggested on cooling days: "windows open" (indoors warmed quickly while cooling ran and it was warmer
  outside) and "other" when something besides the heat pump seems to be cooling the house. Suggestions only.
- With several heat pumps the Heat pumps page also gives the whole home's heat gain.

## Power monitor and cost

With a power monitor (chosen on the Setup page) readings land in the `power` table: `heat_pump` (outdoor unit),
`air_handler` and `whole_home`, in watts. Without one the "Power and cost" page says so and nothing else changes.

- A reading holds until the next one. A gap over 10 minutes is missing, not zero, and nothing is filled in, so every kWh
  figure is what was measured; the page shows how much of the time that was. Have the source report at least every
  10 minutes even when the draw does not change.
- Cost is each day's kWh times the price of that day: the confirmed bill covering it, else the latest confirmed bill,
  else the `electricity_price` setting. With none of these there is no cost.
- The analyses (nightly, as `power`): draw against outdoor temperature, compressor load relative to the unit's own
  highest draw, kWh per degree-day (needs 14 heating days the monitor covered for 95% or more), standby draw, and rising
  draw. Rising draw compares the latest 14 running days with earlier days at the same outdoor temperature (needs 44 days)
  and flags only a rise of 10% or more that is clear and lasting; check the filter and outdoor coil, and whether the
  thermostat schedule changed. A thermostat configuration change starts these comparisons over.
- Only the heat pump's own circuit gives the draw, load, baseline and rising-draw figures; a whole-home monitor gives
  energy and cost. No efficiency (COP) is shown, because heat delivered is not measured.

## Moving to the home server (Docker)

1. Copy the project and the data folder to the server (stop the app on the PC first so the copy is consistent).
2. `docker compose up -d` builds the image and starts it. `./data` on the host is mounted at `/data`.
3. If the sign-in is not in the copied data, sign in once:
   `docker compose run --rm hvac python -m hvac login`.
4. The dashboard must not be reachable from the internet, even with a password (it is not encrypted). `docker-compose.yml` publishes the port on
   `127.0.0.1` only. To reach it from your phone and other computers, use Tailscale: install Tailscale on the server and
   the devices, then publish the port on the server's Tailscale address only, for example
   `"100.x.y.z:8765:8765"` in the `ports:` entry (use the address `tailscale ip -4` prints). Do not publish it on
   `0.0.0.0` and do not forward the port on the router.
5. Set `dashboard_url` (Settings) to the address you use from the phone so alert links open the dashboard, for example
   `http://100.x.y.z:8765`.

## Phone alerts (ntfy)

1. Install the ntfy app on the phone (Android or iOS).
2. Pick a topic name nobody can guess (it acts as the password), for example `hvac-` followed by a random string.
3. In the ntfy app, subscribe to that topic on the server `https://ntfy.sh` (or your own ntfy server).
4. In Settings set `ntfy_topic` to the same name (and `ntfy_server` if not ntfy.sh), and `dashboard_url` as above.
5. Without a topic, alerts are only recorded in the alert history, not sent. `alerts_muted` takes a comma-separated list of
   alert kinds to silence (they are still recorded, marked muted).
6. `digest_hour` (default `7`, or empty/negative to disable) sends a short morning summary of yesterday's runtime, estimated cost, and tonight's forecast low.
7. `heartbeat_url` (optional, e.g. Healthchecks.io or Uptime Kuma) is pinged every 5 minutes whenever the thermostat connection and weather feed are healthy, providing an out-of-band dead-man's switch if the PC or home internet goes down.

## What each alert means

- **House is falling behind** (`falling_behind`): the heat has run for 45 minutes straight and the house is at least
  2 degrees below its setting and not warming. Check the thermostat, the outdoor unit and whether a door or window is open.
  Repeats at most every 3 hours.
- **House is falling behind**, cooling (`falling_behind_cool`): the cooling has run for 45 minutes straight and the
  house is at least 2 degrees above its setting and not cooling down. Repeats at most every 3 hours.
- **Thermostat data connection down** (`connection_down`): nothing has arrived for 20 minutes, the cloud refused the
  sign-in, or many messages could not be read. A "Data connection restored" note follows when it recovers. Repeats at most
  hourly. For a refused sign-in see "Signing in again".
- **Indoor air is too humid / too dry** (`humidity`): indoor humidity stayed above 60% for 24 hours or below 25% for 48
  hours. At most once a day.
- **Unusual day yesterday** (`unusual_day`): between 07:00 and 12:00 local, yesterday's heating or cooling runtime was
  outside what the weather explains and nobody has tagged the day. Tag the day (guests, open windows, away) on the Days
  page if you know why.
- **Heat pump trend** (`equipment_trend`): Mondays, a change in the heat pump's capacity or recovery speed was noticed in the
  last two weeks. Worth checking the filter, the outdoor coil and the maintenance log. Needs about a year of data to work.
- **Heat may not keep up** (`wont_keep_up`): the thermal model run over the next 24 hours of forecast says the house would
  end up more than 2 degrees below its setting. Repeats at most every 6 hours; it is also raised (as "cannot be checked")
  if the forecast cannot be read while an alert is open.
- **Cooling may not keep up** (`wont_keep_up_cool`): the same for hot weather: the house would end up more than 2
  degrees above its cool setting.
- **Backup heat in mild weather** (`backup_heat_mild`): backup heat ran 30 minutes or more while it was 40 F or warmer
  outside, on 3 of the last 7 days. Needs a thermostat that reports backup heat, or a power monitor on the air handler.
- **Heat pump is short cycling** (`short_cycling`): 6 or more runs under 5 minutes (longer if the thermostat's minimum on
  time says so), making up at least half of the day's runs, on 4 of the last 10 days.
- **Idle power has gone up** (`standby_rise`): on 5 of the last 7 days the outdoor unit or air handler idled at least 15 W
  and half as much again above what it drew on nearly all earlier days (the 90th percentile) at a similar outdoor temperature. Needs a power monitor and at least two
  weeks of earlier days at that temperature.

The last three are only raised between 09:00 and 20:00, at most once a week, and stay silent when data is missing. Their
thresholds are cautious starting points that have not been tried on real equipment; mute any that does not suit yours.

## Known limits

- Compare can mistake a sunnier season for an improvement; the page warns when the two periods differ in sun, and a fix is
  in progress.
- Compare takes about 3 minutes and What-if about 1 minute per run; the pages say so while they work.
- The equipment trend needs about a year of data before it says anything.
- The drift and unusual-day alerts were tuned on synthetic data; expect to tune thresholds after a season of real data.
- The sensor offset of the thermostat cannot be calibrated without an external thermometer; readings are used as reported.
