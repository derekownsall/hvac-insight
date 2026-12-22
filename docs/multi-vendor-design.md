# Other thermostats, power monitors, electric bills, and publishing

Agreed with the owner on 2026-12-14.

## Why
The app is going on GitHub as a public project, so other people must be able to use it with their
own equipment, and measured electricity (power monitor or bill) should feed the modelling.

## Approaches
- **A (chosen): Home Assistant plus a few direct connections.** One adapter reaches most
  thermostats and power monitors. Direct: MRCOOL/SmartHVAC (existing), Shelly (local), CSV import.
  Costs other users a Home Assistant install unless they use a direct one.
- **B: a direct adapter per brand.** Much more work, no hardware to test against, and some
  vendors accept no new developers (ecobee).

## Connections
- Every thermostat source produces the existing `Sample` record and stores a raw event first, so
  analyses, replay and alerts do not know which brand is in use.
- Power sources write `power(ts, circuit, watts)`.
- A setup page picks the thermostat connection and the power source; settings hold the choice.
- All sources are read-only. Nothing ever sends a command to a thermostat.
- Tokens are stored only in the data folder, never in the repository.

## Power in the modelling
With measured power: actual kWh and cost, power against outdoor temperature, compressor load
(the owner's unit is variable speed), rising-draw and defrost signs. Without it, pages say so and
keep using runtime. The owner has no monitor yet, so these paths are tested on synthetic data.

## Electric bill upload
- The PDF is read on this PC and sent nowhere. The file is not kept; only the numbers are.
- Extract billing period, kWh, total, energy charges and fixed charges, price per kWh.
- The owner checks and corrects the numbers before anything uses them.
- A scanned bill with no text layer, or an unrecognised layout, falls back to typing them in.
- Needs the `pypdf` library.

## Publishing
- MIT license. README states the MRCOOL connection is unofficial and may stop working.
- Remove device ID, MAC, city and ZIP from fixtures and docs.
- Publish a fresh history with a no-reply author email; the local history is untouched.
- Nothing is pushed until the owner has seen the cleaned copy and approved it.

## Not included
Control of thermostats; direct Nest, Honeywell, ecobee, Emporia or Sense adapters.
