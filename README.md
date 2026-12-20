# HVAC Insight

**Find out how much heat your house loses in winter and lets in during summer, and whether the things you fix make a difference.**

HVAC Insight records your thermostat and the local weather on your own computer, then answers questions in plain
language: How much heating and cooling does the house need? Did the air sealing help? Will the heat pump keep up? What is
it costing? It only reads. It never sends a command to your thermostat.

**[▶ Watch the 7-minute video](https://derekownsall.github.io/hvac-insight/)**

![The Now page, on example data](docs/screenshots/now.jpg)

<sub>All screenshots use simulated example data.</sub>

The first page shows the last 24 hours at a glance: outside and inside temperature, and each time the heat pump ran.

## What it tells you

- **Heat loss**, adjusted for outdoor temperature, sun, wind and your setpoints, with honest ranges
- **Before and after**: whether an improvement changed anything, and by how much
- **Sun**: what the windows give you, using your house's real wall directions and the hills around it
- **Equipment**: how the heat pump is holding up, and the temperature where it stops keeping up
- **What-if**: what air sealing, insulation or a different schedule might save
- **Cooling**: the same kinds of answers in summer (see below)
- **Cost**: from your electric bill or a power monitor
- **More than one heat pump**: one history each, and a heat loss for the whole home
- **Phone alerts** (optional, through [ntfy](https://ntfy.sh)) when something looks wrong
- **Plain / Technical toggle** in the top bar: everyday language by default, full thermodynamic equations and model details one tap away
- **Mobile-first layout** with sticky header, 44 px tap targets, and quick 24 h / 48 h / 7 d switching

Each answer says how sure it is. Early estimates appear after 5 usable heating (or cooling) days; full results after 21.

![How much heat the house loses](docs/screenshots/performance.jpg)

## Heating and cooling

| In winter | In summer |
| --- | --- |
| How much heat the house loses | How much heat gets in, with humidity taken into account |
| How cold it can get before the heat pump falls behind | How hot it can get before it falls behind |
| What lowering the setting saves | What raising the setting saves |
| Did an improvement help | Did an improvement help |
| Equipment losing capacity or recovering slowly | The same, while cooling |

Cooling also covers month-by-month trends, the sun's effect, cost, day tags, phone alerts and whole-home figures for
more than one heat pump.

![How well the house cools, on simulated summers](docs/screenshots/cooling.jpg)

**None of the cooling side has been tried on real summer data yet.** It has only run on simulated houses, so treat its
figures and alert thresholds with that in mind, and please report what looks wrong. What you need:

- Your thermostat in **cool** mode, not auto, for the hot-weather limit, setbacks and alerts.
- A few cooling days before the first estimates, and a second summer to compare one year with the next.
- Your heat pump's cooling capacity and SEER2 (on **Your heat pump**) for a cost figure without a power monitor.
- After updating, run `python -m hvac weather normals` once more so the hot design temperature appears.

## What you can connect

| | Options |
| --- | --- |
| Thermostat | MRCOOL / SmartHVAC cloud, **Home Assistant** (most brands), or CSV files (including ecobee reports) |
| Power monitor (optional) | Home Assistant power sensors, or a Shelly on your network |
| Electric bills (optional) | upload the PDF; it is read on your computer and sent nowhere |
| Room and outdoor thermometers (optional) | Home Assistant sensors, readings sent by your own program, or CSV files; they count in the heat-loss figures, rank your rooms and suggest a setting per zone |

Heat pumps certified by ENERGY STAR can be looked up by model number, which fills in their capacity and efficiency
ratings for you.

![Choosing your connections](docs/screenshots/setup.jpg)

## More than one heat pump

Optional, on the **Heat pumps** page. Each further heat pump with its own thermostat is added there and keeps its own
history, in its own file in the data folder; pick which one the pages show at the top. The whole-home heat loss is
worked out from all of them together. Two outdoor units that switch on together from one thermostat are one entry with
"units running together" set to 2, and several zone thermostats on one unit are one entry that lists them all.

This has only been tested with simulated data, not a real home with two heat pumps.

- A second MRCOOL thermostat is checked every two minutes, not streamed live.
- Phone alerts still watch the first heat pump only.
- Back up the whole data folder, not just `hvac.sqlite3`.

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

**macOS or Linux** (not yet tried; reports welcome)

```sh
git clone https://github.com/derekownsall/hvac-insight.git
cd hvac-insight
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m hvac run
```

**Docker** (not yet tried): `docker compose up -d`

Then open <http://localhost:8765> and:

1. **Setup**: choose your thermostat. For MRCOOL / SmartHVAC, first sign in once from a terminal with
   `python -m hvac login` (use the same `.venv` Python as above). The password is not saved.
2. **Settings**: enter your latitude, longitude and time zone. MRCOOL users get the location automatically; check the time zone.
3. **Your house** and **Your heat pump**: optional, a few minutes, and the answers get better.
4. Leave it running. For typical-year figures, run `python -m hvac weather normals` once.

Step-by-step help for each connection is in [docs/connections.md](docs/connections.md).

### Start automatically on Windows

```powershell
.venv\Scripts\python -m hvac install-startup
```

Add `--remove` to undo it.

## Power and cost

With a power monitor, you see the energy actually used, what it cost, and how hard a variable-speed compressor works.

![Measured electricity and cost](docs/screenshots/power.jpg)

## What has and has not been tried

- **Tried on real equipment:** the MRCOOL / SmartHVAC connection, with one MST04 thermostat.
- **Tested only against simulated data:** Home Assistant, Shelly, CSV import, the extra thermometers, the power analysis and
  the bill reader.
  If something breaks, please [open an issue](https://github.com/derekownsall/hvac-insight/issues).
- **Cooling has not been tried on real summer data**, and the MRCOOL connection has only been seen reporting heat mode.
- The **MRCOOL / SmartHVAC connection is unofficial** and may stop working at any time.
- This project is not affiliated with or endorsed by MRCOOL or any other company named here.

## Privacy

Your data stays in the project's `data` folder on your computer. The app contacts your thermostat or Home Assistant,
Open-Meteo for weather (your location rounded to about 1 km), NOAA `aviationweather.gov` / NWS (`api.weather.gov`) for
live airport temperature and dew point (plus IEM ASOS once for historical backfill; set `nws_station = off` to use
Open-Meteo only), and, only when you press the button for it,
OpenStreetMap (your address or location), the EU's PVGIS service (your location) and ENERGY STAR (a model number).
Phone alerts go through ntfy if you turn them on.

The dashboard has **no login**, so by default it only answers on the computer it runs on. Do not expose it to the
internet.

It also refuses requests sent to a name it does not recognise. This computer's name, IP addresses and Tailscale
`*.ts.net` names work as they are; if you reach it by another name and get "403", add the name with the
`HVAC_ALLOWED_HOSTS` environment variable.

## More

- [Running it day to day](docs/operations.md): backups, a home server, alerts, known limits
- [Design](docs/design.md): how the analyses work
- [Contributing](CONTRIBUTING.md): adding your thermostat brand, running the tests

## License

MIT. See [LICENSE](LICENSE). Provided as is, without warranty. Ask a qualified technician before acting on anything
that involves your equipment or your electrical panel.
