# Connecting a thermostat and a power monitor

HVAC Insight only reads. No connection below changes anything on a thermostat, a monitor or in Home Assistant.

Choose on the **Setup** page (http://localhost:8765/setup). Changes to the connections apply after a restart of HVAC
Insight. Also set the latitude, longitude and time zone on the Settings page: weather, sun position and the reading of
imported files need them (only the MRCOOL connection can work them out by itself).

| Connection | What it gives | What you need |
| --- | --- | --- |
| MRCOOL / SmartHVAC cloud | temperature, humidity, mode, setpoints, running state and stage, backup heat, configuration changes | a SmartHVAC account |
| Home Assistant thermostat | temperature, humidity, mode, setpoints, running state (if the thermostat reports it), fan, preset | Home Assistant with a `climate` entity |
| CSV import | whatever the file holds, for past dates | an export file |
| Home Assistant power | heat pump, air handler and whole-home watts | power sensors in Home Assistant |
| Shelly power | heat pump and air handler watts | a Shelly monitor on the same network |

## MRCOOL / SmartHVAC (the default)

**This connection is unofficial.** It uses the same cloud service as the SmartHVAC app, which the maker does not offer
to other programs. It may stop working at any time, without notice.

Sign in once on the computer that runs HVAC Insight:

    python -m hvac login

The password is typed there, used once and not stored. The web pages never ask for it. See
[operations.md](operations.md) for signing in again.

## Home Assistant

Works with most thermostats that Home Assistant supports.

1. In Home Assistant open your profile (bottom left), **Security**, **Long-lived access tokens**, create one and copy
   it. The token gives full access to your Home Assistant, so treat it like a password. HVAC Insight only sends `GET`
   requests with it.
2. On the Setup page choose **Home Assistant**, enter its address (such as `http://homeassistant.local:8123`) and paste
   the token.
3. Press **Find my devices**, choose the thermostat (and power sensors, if you use them), press **Test connection**,
   then **Save**, and restart HVAC Insight.

The token is written to the file `ha_token` in the data folder, never to the database or the repository, and no page
shows it again. It is sent only to the address it was saved with: if you change the address, enter the token again.
Redirects are not followed. Prefer an `https://` address if Home Assistant is not on your own network.

Readings are taken every 30 seconds; temperatures in °C are converted.

**Check that your thermostat reports whether it is running** (the `hvac_action` attribute). Many do; some only report
the mode and setpoint. Without it no runtime can be recorded, and most analyses have nothing to work with. **Test
connection** warns about this. Backup (aux) heat is recorded only if the thermostat's integration says so.

While the thermostat shows as unavailable in Home Assistant, or Home Assistant cannot be reached, nothing is recorded
and the time is marked as a gap (unknown, not idle).

## Shelly

A Shelly energy monitor or metering relay, Gen1 (`/status`) or Gen2 and later (`/rpc/...`), read directly over your
network. No cloud account is involved.

Give its IP address (a fixed one, set in your router, is best) and the channel that measures each part:

- `0`, `1`, `2` ...: the first, second, third clamp or relay
- `a`, `b`, `c`: the phases of a three-phase meter; `total`: their sum
- leave a channel blank if that part is not measured

Turn the device's authentication off (password-protected Shellys are not supported). Readings are taken every 30
seconds. A qualified electrician should install a monitor's clamps inside an electrical panel. A clamp on one leg of a
240 V circuit reads only that leg unless the monitor is set up for split phase, so check the figure against the unit's
rating.

## Room and outdoor thermometers (optional)

Add them on the **Rooms** page (under House). Nothing else depends on them. Their readings are shown beside the
thermostat's, on the Now page and the Rooms page.

- **Heat-loss figures**: indoor thermometers are averaged with the thermostat, so a day when the whole house ran warmer
  counts as a colder day. An outdoor one adds how your yard differed from the weather service from day to day. A day
  needs 12 hours of readings to count. The thermal-mass model and the cold-weather forecast still use the thermostat's
  own reading, because that is what turns the heat pump on.
- **Room ranking**: average, difference from the thermostat, daily swing, and how fast each room cools on winter nights
  while the heat pump is off.
- **Setting suggestions**: give thermometers a zone name and comfort temperatures (68 °F winter and 76 °F summer to
  begin with). Suggestions are only shown; nothing is sent to the thermostat.

- **Home Assistant**: connect it on the Setup page first, then pick a temperature sensor (and humidity, if wanted).
- **A program sends them**: `POST /api/sensors/reading` with `{"sensor": "den", "temperature": 66.5}` and, if wanted,
  `"unit": "C"`, `"humidity"`, `"time"` (with a zone). The app answers only the computer it runs on unless you have
  shared it, so think before you do. If you set a dashboard password, either pass `Authorization: Bearer <sensor_token>`
  (set `sensor_token` on the Settings page) or sign in first (see the README).
- **A CSV file**: a time column, a temperature column and optionally humidity.

Put an outdoor thermometer in full shade. Removing a thermometer keeps its readings.

## Utility usage CSVs (SmartHub / hourly or daily kWh)

On the **Electric bills** page (`/bills`), besides uploading PDF bills, you can upload an hourly or daily kWh usage CSV exported from your electric utility portal (or drop CSV files into `data/imports/`, where HVAC Insight ingests them automatically and moves processed files to `data/imports/done/`).

- **Hourly kWh CSVs** populate `whole_home` power history and regress hourly kWh against thermostat heating runtime to estimate your heat pump's effective kW draw.
- **Daily kWh CSVs** (`date,kwh`) regress complete heating days against thermostat runtime to replace rough nameplate kW guesses with your unit's real modulated heating draw in cost projections.

## CSV import

For history from before HVAC Insight, or for a thermostat with no live connection (choose **Imported files only**).
Import on the Setup page, or with the app stopped:

    python -m hvac import-csv FILE [--preset ecobee|generic] [--map indoor_temp=Temperature] [--celsius]

**ecobee**: a monthly report from the ecobee web portal (Home IQ, System Monitor, download data). Lines starting with
`#`, the `Date` and `Time` columns and the 5-minute runtime-seconds columns are understood.

**Generic**: one row per reading with a header line. A time column is required, and at least one of temperature, mode,
running or runtime.

| Field | Meaning | Column names recognised |
| --- | --- | --- |
| `timestamp` (or `date` and `time`) | when | timestamp, datetime, time, date |
| `indoor_temp` | °F, or °C with `--celsius` | indoor_temp, temperature, temp |
| `mode` | off, heat, cool, auto | mode, hvac_mode |
| `heat_setpoint`, `cool_setpoint` | degrees | heat_setpoint, cool_setpoint |
| `running` | yes/no, 1/0, on/off | running |
| `runtime` | seconds it ran during the row's interval | runtime, runtime_seconds |
| `humidity` | % | humidity |

Other column names are given with `--map field=Column` (on the Setup page, one per line).

- Times without a zone are read in the time zone from Settings.
- Importing the same file again adds nothing.
- Where a live connection already recorded, its readings are kept and the file's rows are left out.
- Holes in a file are marked as gaps.
- For outdoor weather over old days, run `python -m hvac weather backfill START END` (the import prints the dates).
  The analyses take the imported days in at the next nightly run.
