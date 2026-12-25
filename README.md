# HVAC Insight

**Find out how much heat your house loses in winter and lets in during summer, and whether the things you fix make a difference.**

HVAC Insight records your thermostat and the local weather on your own computer, then answers questions in plain
language: How much heating and cooling does the house need? Did the air sealing help? Will the heat pump keep up? What is
it costing? It monitors read-only by default, with optional Manual Control and physics-driven Thermal Autopilot
(running in Dry-Run shadow mode by default until you explicitly enable live control).

**[▶ Watch the 7-minute video](https://derekownsall.github.io/hvac-insight/)**

![The Now page, on example data](docs/screenshots/now.jpg)

<sub>All screenshots use simulated example data.</sub>

## Try it first

```powershell
python -m hvac demo
```

This opens the dashboard on a simulated home at <http://localhost:8766> (`--port` to change it), with a banner saying it is
example data. Nothing is recorded, nothing is contacted, your own data is not opened, and the example is deleted when you
press Ctrl+C.

## What it tells you

- **Heat loss & balance point**, adjusted for outdoor temperature, sun, wind and your setpoints, with honest confidence ranges
- **7-day heating & cost outlook + Pre-Heat Advisor**: predicted daily runtime, dollar cost, cold-snap warnings, and physics-based pre-heat vs. setback guidance
- **House & Heat-Pump Scorecard**: benchmarks your equipment and envelope against ENERGY STAR, ACCA Manual S, and IECC (site-built) or HUD 24 CFR 3280 (manufactured home) standards
- **1-page printable report (`/report`)**: clean summary sheet ready to print or save as PDF
- **Before and after**: whether an improvement changed anything, and by how much
- **Sun**: what the windows give you, using your house's real wall directions and the hills around it
- **Equipment**: how the heat pump is holding up, cycling rate, defrost detection, and the temperature where it stops keeping up
- **What-if**: what air sealing, insulation or a different schedule might save
- **Cooling**: the same kinds of answers in summer (see below)
- **Cost**: from your electric bill PDFs, hourly/daily utility CSV exports (e.g. SmartHub), or a dedicated power monitor
- **More than one heat pump**: one history each, and a heat loss for the whole home
- **Phone alerts & morning digest** (optional, through [ntfy](https://ntfy.sh)) plus optional dead-man's heartbeat monitoring
- **Plain / Technical toggle**: everyday language by default, full thermodynamic equations and model details one tap away
- **Mobile-first layout** with bottom navigation dock, sticky section bar, 44 px tap targets, and quick 24 h / 48 h / 7 d switching

Each answer states its confidence. Early estimates appear after 5 usable heating (or cooling) days; full results after 21.

![How much heat the house loses](docs/screenshots/performance.jpg)

## Heating and cooling

| In winter | In summer |
| --- | --- |
| How much heat the house loses | How much heat gets in, with humidity taken into account |
| How cold it can get before the heat pump falls behind | How hot it can get before it falls behind |
| What lowering the setting saves | What raising the setting saves |
| Did an improvement help | Did an improvement help |
| Equipment losing capacity or recovering slowly | The same, while cooling |

![How well the house cools, on simulated summers](docs/screenshots/cooling.jpg)

**None of the cooling side has been tried on real summer data yet.** It has only run on simulated houses, so treat its
figures and alert thresholds with that in mind, and please report what looks wrong.

## What you can connect

| | Options |
| --- | --- |
| Thermostat | MRCOOL / SmartHVAC cloud, **Home Assistant** (most brands), or CSV files (including ecobee reports) |
| Power monitor (optional) | Home Assistant power sensors, or a Shelly on your network |
| Electric bills & utility usage (optional) | upload PDF bills (parsed locally, sent nowhere) and/or hourly or daily utility kWh CSVs (`data/imports/`) |
| Room and outdoor thermometers (optional) | Home Assistant sensors, HTTP push (`POST /api/sensors/reading`), or CSV files |

Heat pumps certified by ENERGY STAR can be looked up by model number, which fills in their capacity and efficiency
ratings automatically.

![Choosing your connections](docs/screenshots/setup.jpg)

## Quick start

You need [Python 3.13 or newer](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).

**Windows (PowerShell)**

```powershell
git clone https://github.com/derekownsall/hvac-insight.git
cd hvac-insight
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\python -m hvac run
```

**macOS or Linux**

```sh
git clone https://github.com/derekownsall/hvac-insight.git
cd hvac-insight
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m hvac run
```

**Docker**: `docker compose up -d` (`./data` on the host is mounted at `/data`; sign in once with `docker compose run --rm hvac python -m hvac login`).

Then open <http://localhost:8765> and:

1. **Setup**: choose your thermostat. For MRCOOL / SmartHVAC, sign in once from a terminal with `python -m hvac login` (the password is never saved).
2. **Settings**: check your latitude, longitude, time zone, floor area (`floor_area_sqft`), and housing type (`site_built` or `manufactured_hud`).
3. **Your house** and **Your heat pump**: optional, takes a few minutes, and sharpens solar and equipment figures.
4. Run `python -m hvac weather normals` once to build the 30-year typical weather year.

Step-by-step connection guides are in [docs/connections.md](docs/connections.md).

### Start automatically on Windows

```powershell
.venv\Scripts\python -m hvac install-startup             # starts at Windows sign-in (with 15-min watchdog)
.venv\Scripts\python -m hvac install-startup --at-boot   # starts at boot before sign-in (run as Administrator)
.venv\Scripts\python -m hvac install-startup --remove    # removes the scheduled task
.venv\Scripts\python -m hvac stop                        # stops the running background instance cleanly
```

## Dashboard password (optional)

By default the dashboard listens on `127.0.0.1` only and has no password unless you set one. Before opening the dashboard on a shared network, you can set a password:

```powershell
.venv\Scripts\python -m hvac password        # set or change password (hidden prompt)
.venv\Scripts\python -m hvac password --off  # remove password
```

In Docker: `docker compose run --rm hvac python -m hvac password`. A browser session lasts 30 days. Stateless sensor pushes to `POST /api/sensors/reading` can authenticate via `Authorization: Bearer <sensor_token>`. Because the built-in server speaks plain HTTP, never expose it directly to the public internet—use Tailscale (including `tailscale serve` HTTPS) for remote phone access.

## Power and cost

With a power monitor (or utility CSV kWh regression + electric bills), you see the energy used, dollar cost per running hour, typical-year cost, and 7-day forecast cost.

![Measured electricity and cost](docs/screenshots/power.jpg)

## Backup and restore

```powershell
.venv\Scripts\python -m hvac backup                  # share-safe redacted backup zip
.venv\Scripts\python -m hvac backup --full           # full unredacted local disaster-recovery backup
.venv\Scripts\python -m hvac restore D:\hvac.zip     # stop the app first (--replace to overwrite)
```

While running, HVAC Insight also keeps rolling weekly local backups in `data/backups/`. The **Download a backup** button on Setup creates a redacted share-safe archive (stripping tokens, `web_auth.json`, Wi-Fi names, PINs, street addresses, and `ntfy_topic`).

## Privacy

Your data stays in the project's `data` folder on your computer. Automatically, the app contacts only:
- Your configured thermostat cloud or local Home Assistant / Shelly devices
- **Open-Meteo** for weather and 7-day forecasts (your coordinates rounded to ~1 km; free tier is for [non-commercial use](https://open-meteo.com/en/terms))
- **NOAA `aviationweather.gov` / NWS (`api.weather.gov`)** for official local airport METAR temperature and dew point, plus **IEM ASOS** (`mesonet.agron.iastate.edu`) for historical airport backfill (set `nws_station = off` in Settings to use Open-Meteo only)
- **ntfy** (if you configure `ntfy_topic`) and your optional `heartbeat_url`

Only when you explicitly click a lookup button does it query **OpenStreetMap / Nominatim / Overpass** (building outline), **EU PVGIS** (horizon shading), or **ENERGY STAR** (certified model lookup).

Host-header checking blocks DNS-rebinding attacks (`localhost`, LAN IPs, and Tailscale `*.ts.net` names are permitted automatically; add custom hostnames via `web_allowed_hosts` or `HVAC_ALLOWED_HOSTS`).

## What has and has not been tried

- **Tried on real equipment:** the MRCOOL / SmartHVAC connection (unofficial cloud API; may change without notice).
- **Tested on simulated data / automated tests:** Home Assistant, Shelly, CSV import, extra room sensors, dedicated circuit power monitors, multi-heat-pump aggregation, and summer cooling models. If something breaks, please [open an issue](https://github.com/derekownsall/hvac-insight/issues).
- This project is not affiliated with or endorsed by MRCOOL or any other company named here.

## Development & More

- Run the test suite: `python -m pytest` (offline, no hardware needed)
- [Operations guide](docs/operations.md): day-to-day commands, backups, Docker/Tailscale, alert reference
- [Connections guide](docs/connections.md): SmartHVAC, Home Assistant, Shelly, room sensors, CSVs
- [Design document](docs/design.md): physics, statistical models, and architecture

## License

MIT. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Provided as is, without warranty. Ask a qualified technician before acting on anything that involves your equipment or your electrical panel.
