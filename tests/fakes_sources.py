"""Stand-ins for the network: a fake aiohttp session that answers GETs from a table and refuses anything else."""
from __future__ import annotations


class FakeResponse:
    def __init__(self, status, body):
        self.status = status
        self._body = body

    async def json(self, content_type=None):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeHTTP:
    """``routes``: full URL -> body, or (status, body), or an exception to raise. Only ``get`` exists, so a source
    that tried to POST (or anything else) would fail with AttributeError."""

    def __init__(self, routes):
        self.routes = routes
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        answer = self.routes.get(url, (404, {"message": "not found"}))
        if isinstance(answer, Exception):
            raise answer
        status, body = answer if isinstance(answer, tuple) else (200, answer)
        return FakeResponse(status, body)

    @property
    def urls(self):
        return [u for u, _ in self.calls]


HA = "http://ha.local:8123"
TOKEN = "test-long-lived-token"


def climate(state="heat", **attributes):
    base = {"current_temperature": 68.5, "current_humidity": 41, "temperature": 70, "hvac_action": "heating",
            "fan_mode": "auto", "friendly_name": "Hall thermostat"}
    base.update(attributes)
    return {"entity_id": "climate.hall", "state": state, "attributes": base,
            "last_changed": "2027-01-04T10:00:00+00:00", "last_updated": "2027-01-04T12:00:00+00:00"}


def power(entity, value, unit="W", name=None):
    return {"entity_id": entity, "state": str(value),
            "attributes": {"unit_of_measurement": unit, "device_class": "power", "friendly_name": name or entity}}


def ha_routes(climate_state=None, unit="°F", extra=()):
    states = [climate_state or climate(), power("sensor.hp_power", 1.5, "kW", "Heat pump"),
              power("sensor.ah_power", 120, "W", "Air handler"), power("sensor.house_power", "unavailable"),
              {"entity_id": "sensor.porch_temp", "state": "30", "attributes": {"unit_of_measurement": "°F"}},
              *extra]
    routes = {f"{HA}/api/config": {"unit_system": {"temperature": unit}}, f"{HA}/api/states": states}
    for s in states:
        routes[f"{HA}/api/states/{s['entity_id']}"] = s
    return routes
