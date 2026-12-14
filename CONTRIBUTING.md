# Contributing

Bug reports are welcome, especially from real Home Assistant, Shelly or ecobee setups and from electric bills the
reader gets wrong. **Before attaching logs, files or bills, remove names, addresses, account numbers, device IDs and
tokens.** Issues are public.

## Tests

    python -m venv .venv
    .venv/Scripts/pip install -e .[dev]      # macOS/Linux: .venv/bin/pip
    .venv/Scripts/python -m pytest           # several minutes; no network or equipment needed

A few thermal-model tests are sensitive to the simulated location in `tests/synth.py`.

## Adding a thermostat or power monitor

See `hvac/sources/base.py`. A thermostat source turns readings into `Sample` records and passes them to
`SourceBase.record`; a power source calls `write_power`. Sources only read: a change that sends commands to a
device will not be accepted.
