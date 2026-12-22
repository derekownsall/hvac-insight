"""The Your house page: footprint walls, front toward the street, the horizon, and the sun model using them.

No test touches the network: the three services answer from recorded-style fixtures through an httpx MockTransport.
"""
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pvlib
import pytest

from hvac import cli, config, db
from hvac.house import geo, house, lookup
from hvac.weather import sun
from hvac.weather.recompute import recompute_sun
from hvac.weather.store import upsert_weather

FIX = Path(__file__).parent / "fixtures"
LAT, LON = 38.45, -84.95
TZ = "America/New_York"


def fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class Services:
    """A fake internet: records every request and answers from the fixtures."""

    def __init__(self, nominatim=None, overpass="overpass_buildings.json", pvgis="pvgis_horizon.json"):
        self.requests: list[httpx.Request] = []
        self.answers = {"nominatim": nominatim if nominatim is not None else fixture("nominatim_search.json"),
                        "overpass": fixture(overpass) if isinstance(overpass, str) else overpass,
                        "pvgis": fixture(pvgis) if isinstance(pvgis, str) else pvgis}
        self.fail: str | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if self.fail == "network":
            raise httpx.ConnectError("no route to host", request=request)
        if self.fail == "busy":
            return httpx.Response(429, text="Too Many Requests")
        if host == "nominatim.openstreetmap.org":
            return httpx.Response(200, json=self.answers["nominatim"])
        if host == "overpass-api.de":
            return httpx.Response(200, json=self.answers["overpass"])
        if host == "re.jrc.ec.europa.eu":
            if isinstance(self.answers["pvgis"], tuple):
                status, body = self.answers["pvgis"]
                return httpx.Response(status, json=body)
            return httpx.Response(200, json=self.answers["pvgis"])
        return httpx.Response(404)


@pytest.fixture
def services(monkeypatch):
    s = Services()
    monkeypatch.setattr(lookup, "TRANSPORT", httpx.MockTransport(s.handler))
    monkeypatch.setattr(lookup, "_sleep", lambda seconds: None)
    monkeypatch.setattr(lookup, "_last", {})
    return s


# ---------------------------------------------------------------------------------- the sun on the house's walls
def _noon_row(start="2026-01-15 18:15", dni=800.0, ghi=450.0, diffuse=100.0):
    idx = pd.date_range(start, periods=1, freq="1h", tz="UTC", name="ts")
    return pd.DataFrame({"ghi": [ghi], "dni": [dni], "diffuse": [diffuse], "snow_depth": [0.0]}, index=idx)


def _expected(df, surface_azimuth):
    mid = df.index - pd.Timedelta(minutes=30)
    pos = pvlib.solarposition.get_solarposition(mid, LAT, LON)
    poa = pvlib.irradiance.get_total_irradiance(
        90, surface_azimuth, pos["zenith"].to_numpy(), pos["azimuth"].to_numpy(), df["dni"].to_numpy(),
        df["ghi"].to_numpy(), df["diffuse"].to_numpy(), albedo=0.2, model="perez",
        dni_extra=np.asarray(pvlib.irradiance.get_extra_radiation(mid.day_of_year.to_numpy())),
        airmass=np.asarray(pvlib.atmosphere.get_relative_airmass(pos["zenith"].to_numpy())))
    return float(poa["poa_global"][0])


def test_a_rotated_house_gets_the_sun_of_its_real_walls():
    df = pd.concat([_noon_row(), _noon_row("2026-01-15 14:15"), _noon_row("2026-01-15 21:15", dni=500, ghi=250)])
    walls = [30.0, 120.0, 210.0, 300.0]
    out = sun.add_sun_columns(df, LAT, LON, 60, walls=walls)
    assert sun.wall_azimuths(walls) == {"wall_n": 30.0, "wall_e": 120.0, "wall_s": 210.0, "wall_w": 300.0}
    for i in range(len(df)):
        row = df.iloc[[i]]
        for column, az in zip(("wall_n", "wall_e", "wall_s", "wall_w"), walls):
            assert out[column].iloc[i] == pytest.approx(_expected(row, az), rel=1e-6, abs=1e-6)
    compass = sun.add_sun_columns(df, LAT, LON, 60)
    # noon in January: the wall turned 30 degrees west of south gets less than a due-south wall would, the
    # morning sun favours the wall facing 120 over a due-east one
    assert out["wall_s"].iloc[0] < compass["wall_s"].iloc[0]
    assert out["wall_e"].iloc[1] > compass["wall_e"].iloc[1]


def test_wall_columns_mean_the_wall_nearest_each_compass_point():
    assert sun.wall_azimuths([45, 135, 225, 315]) == {"wall_n": 315.0, "wall_e": 45.0, "wall_s": 135.0, "wall_w": 225.0}
    assert sun.wall_azimuths([350, 80, 170, 260])["wall_n"] == 350.0
    with pytest.raises(ValueError):
        sun.wall_azimuths([0, 10, 180, 270])
    assert sun.parse_walls("[30, 120, 210, 300]") == [30.0, 120.0, 210.0, 300.0]
    assert sun.parse_walls("") is None and sun.parse_walls("[1,2]") is None and sun.parse_walls("nonsense") is None


def test_the_hills_block_the_beam_of_a_low_sun_and_part_of_the_sky():
    # 13:15 UTC on Jan 15 at 38N is about an hour after sunrise: the sun is low in the southeast
    df = pd.concat([_noon_row("2026-01-15 14:15", dni=400, ghi=150, diffuse=60), _noon_row()])
    hills = np.array([[0, 15.0], [90, 15.0], [180, 15.0], [270, 15.0]])
    flat = sun.add_sun_columns(df, LAT, LON, 60)
    behind = sun.add_sun_columns(df, LAT, LON, 60, horizon=hills)
    assert 0 < flat["sun_elevation"].iloc[0] < 15 and flat["sun_elevation"].iloc[1] > 20
    for col in sun.WALL_COLUMNS:
        assert 0 < behind[col].iloc[0] < flat[col].iloc[0]   # ground reflection and part of the sky stay
        assert behind[col].iloc[1] < flat[col].iloc[1]       # a high sun clears the hills; they still hide some sky
    assert behind["wall_e"].iloc[0] < flat["wall_e"].iloc[0] - 50
    assert sun.horizon_height(np.array([[0, 2.0], [90, 4.0], [180, 6.0], [270, 4.0]]), [45, 315, 360]).tolist() == [3.0, 3.0, 2.0]


# ---------------------------------------------------------------------------------- footprints
def _area():
    return geo.parse_overpass(fixture("overpass_buildings.json"), LAT, LON)


def test_footprint_orientation_from_the_fixture_buildings():
    area = _area()
    by_id = {b["id"]: b for b in area["buildings"]}
    assert set(by_id) == {1001, 1002, 1003}
    assert by_id[1001]["orientation"] == pytest.approx(20.0, abs=0.2)
    assert by_id[1001]["walls"] == pytest.approx([20.0, 110.0, 200.0, 290.0], abs=0.2)
    assert by_id[1001]["area_ft2"] == pytest.approx(14 * 9 * geo.M2_TO_FT2, rel=0.01)
    lshape = by_id[1002]  # an L-shaped house: every edge votes for the same orientation
    assert lshape["orientation"] == pytest.approx(35.0, abs=0.2)
    assert lshape["walls"] == pytest.approx([35.0, 125.0, 215.0, 305.0], abs=0.2)
    assert lshape["area_ft2"] == pytest.approx((12 * 5 + 5 * 9) * geo.M2_TO_FT2, rel=0.01)
    assert by_id[1003]["label"] == "garage"
    assert by_id[1001]["label"] == "house, 123 Test Lane"


def test_orientation_ignores_short_odd_edges_and_wraps_at_90():
    # a 20 x 10 m box turned 88 degrees with one corner cut at 45 degrees
    pts = [(0, 0), (20, 0), (20, 8), (18, 10), (0, 10)]
    t = math.radians(88)
    xy = np.array([(x * math.cos(t) + y * math.sin(t), -x * math.sin(t) + y * math.cos(t)) for x, y in pts])
    assert geo.angle_between(geo.dominant_orientation(xy), 88.0) < 0.5
    assert geo.wall_normals(88.0) == [88.0, 178.0, 268.0, 358.0]


def test_the_front_faces_the_nearest_named_street_not_the_driveway_or_a_footpath():
    house_ = next(b for b in _area()["buildings"] if b["id"] == 1001)
    assert house_["street"]["name"] == "Test Lane"
    assert house_["street"]["bearing"] == pytest.approx(200.0, abs=3)
    assert house_["front"] == pytest.approx(200.0, abs=0.2)
    streets = [{"name": "Back Road", "highway": "tertiary", "xy": np.array([[-50.0, 30.0], [50.0, 30.0]])},
               {"name": None, "highway": "service", "xy": np.array([[0.0, 0.0], [0.0, -5.0]])}]
    assert geo.nearest_street((0, 0), streets)["bearing"] == pytest.approx(0.0)
    assert geo.front_toward([20.0, 110.0, 200.0, 290.0], 355.0) == 20.0


def test_the_suggested_building_is_the_one_at_the_address():
    area = _area()
    assert area["suggested"] == 1001 and area["buildings"][0]["contains_point"]
    assert {s["name"] for s in area["streets"]} == {"Test Lane", "Park Path", None}


# ---------------------------------------------------------------------------------- reading answers and input
def test_nominatim_answer():
    found = geo.parse_nominatim(fixture("nominatim_search.json"))
    assert len(found) == 2
    assert found[0]["label"].startswith("123, Test Lane") and found[0]["kind"] == "building"
    assert found[0]["lat"] == pytest.approx(38.45, abs=1e-4) and found[0]["lon"] == pytest.approx(-84.95, abs=1e-4)
    assert geo.parse_nominatim([]) == []
    with pytest.raises(ValueError):
        geo.parse_nominatim({"error": "bad"})


def test_pvgis_answer_is_turned_into_compass_azimuths():
    profile = geo.parse_pvgis_horizon(fixture("pvgis_horizon.json"))
    az = [a for a, _ in profile]
    assert az == sorted(az) and az[0] == 0.0 and len(profile) == 48   # -180 and 180 are both north
    raw = {p["A"]: p["H_hor"] for p in fixture("pvgis_horizon.json")["outputs"]["horizon_profile"]}
    lookup_ = dict((a, h) for a, h in profile)
    assert lookup_[180.0] == raw[0.0] and lookup_[90.0] == raw[-90.0] and lookup_[270.0] == raw[90.0]
    with pytest.raises(ValueError):
        geo.parse_pvgis_horizon({"message": "Location over the sea"})


@pytest.mark.parametrize("text, lat, lon", [
    ("38.4565, -84.9433", 38.4565, -84.9433),
    ("38.4565 -84.9433", 38.4565, -84.9433),
    ("38.4565° N, 84.9433° W", 38.4565, -84.9433),
    ("https://www.google.com/maps/place/Somewhere/@38.4500,-84.9600,17z/data=!3m1!4b1!4m6!3m5!8m2!3d38.4565!4d-84.9433", 38.4565, -84.9433),
    ("https://www.google.com/maps/@38.4565,-84.9433,19z", 38.4565, -84.9433),
    ("https://www.openstreetmap.org/?mlat=38.4565&mlon=-84.9433#map=19/38.4565/-84.9433", 38.4565, -84.9433),
    ("https://www.openstreetmap.org/#map=19/38.4565/-84.9433", 38.4565, -84.9433),
    ("https://maps.apple.com/?ll=38.4565,-84.9433&q=Dropped%20Pin", 38.4565, -84.9433),
    ("https://www.google.com/maps?q=38.4565%2C-84.9433", 38.4565, -84.9433),
])
def test_coordinates_and_map_links_are_read_here(text, lat, lon):
    found = geo.read_location(text)
    assert found["kind"] in ("coordinates", "link")
    assert (found["lat"], found["lon"]) == (pytest.approx(lat), pytest.approx(lon))


def test_addresses_and_unreadable_links():
    assert geo.read_location("123 Test Lane, Exampleville, KY") == {"kind": "address", "query": "123 Test Lane, Exampleville, KY"}
    for bad in ("", "   ", "https://maps.app.goo.gl/AbCdEf", "95, 200"):
        with pytest.raises(geo.LocationError):
            geo.read_location(bad)


# ---------------------------------------------------------------------------------- the lookups
def test_geocode_sends_only_the_address_with_a_generic_user_agent(services):
    found = lookup.geocode("123 Test Lane, Exampleville, KY")
    assert found[0]["label"].startswith("123, Test Lane")
    (req,) = services.requests
    assert req.url.host == "nominatim.openstreetmap.org" and req.method == "GET"
    assert req.url.params["q"] == "123 Test Lane, Exampleville, KY" and req.url.params["format"] == "jsonv2"
    assert req.headers["user-agent"] == "HVAC-Insight/1.0 (personal home analytics)"
    assert "@" not in req.headers["user-agent"]
    sent = {k.lower() for k in req.headers}
    assert not sent & {"from", "referer", "cookie", "authorization"}


def test_overpass_query_and_pvgis_request(services):
    area = lookup.buildings_near(LAT, LON)
    assert area["suggested"] == 1001
    req = services.requests[-1]
    assert req.method == "POST" and req.url.host == "overpass-api.de"
    body = httpx.QueryParams(req.content.decode())["data"]
    assert 'way["building"](around:60,38.4500000,-84.9500000)' in body
    assert 'way["highway"](around:80,38.4500000,-84.9500000)' in body and "out geom" in body
    profile = lookup.horizon(LAT, LON)
    req = services.requests[-1]
    assert req.url.host == "re.jrc.ec.europa.eu" and req.url.path == "/api/v5_2/printhorizon"
    assert req.url.params["outputformat"] == "json" and float(req.url.params["lat"]) == LAT
    assert len(profile) == 48


def test_building_by_id_is_centred_on_the_building(services, monkeypatch):
    services.answers["overpass"] = fixture("overpass_way.json")
    area = lookup.building_by_id(1001)
    assert [b["id"] for b in area["buildings"]] == [1001] and area["buildings"][0]["front"] == pytest.approx(200.0, abs=0.2)
    assert "way(1001)" in httpx.QueryParams(services.requests[-1].content.decode())["data"]
    with pytest.raises(lookup.LookupFailed):
        lookup.building_by_id(4242)


def test_at_most_one_request_a_second_to_each_service(services, monkeypatch):
    clock = [100.0]
    slept = []
    monkeypatch.setattr(lookup, "_clock", lambda: clock[0])
    monkeypatch.setattr(lookup, "_sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
    lookup.geocode("a")
    clock[0] += 0.3
    lookup.geocode("b")
    assert slept == [pytest.approx(0.7)]
    lookup.horizon(LAT, LON)   # another service: no wait
    assert len(slept) == 1


def test_network_failures_say_what_to_do(services):
    services.fail = "network"
    with pytest.raises(lookup.LookupFailed, match="Could not reach OpenStreetMap"):
        lookup.geocode("anything")
    services.fail = "busy"
    with pytest.raises(lookup.LookupFailed, match="busy"):
        lookup.buildings_near(LAT, LON)
    services.fail = None
    services.answers["pvgis"] = (400, {"message": "Location over the sea. Please, select another location", "status": 400})
    with pytest.raises(lookup.LookupFailed, match="over the sea"):
        lookup.horizon(LAT, LON)


# ---------------------------------------------------------------------------------- storing and recomputing
def _weather_rows(conn):
    idx = pd.date_range("2026-01-15 13:00", periods=8, freq="1h", tz="UTC", name="ts")
    df = pd.DataFrame({"ghi": 300.0, "dni": 600.0, "diffuse": 80.0, "snow_depth": 0.0, "temp": 30.0}, index=idx)
    upsert_weather(conn, sun.add_sun_columns(df, LAT, LON, 60), "1h", "archive")
    q = pd.date_range("2026-01-15 13:15", periods=8, freq="15min", tz="UTC", name="ts")
    dq = pd.DataFrame({"ghi": 300.0, "dni": 600.0, "diffuse": 80.0, "temp": 30.0}, index=q)
    upsert_weather(conn, sun.add_sun_columns(dq, LAT, LON, 15), "15m", "obs")
    return df, dq


def _stored(conn, resolution, column):
    return [r[0] for r in conn.execute(f"SELECT {column} FROM weather WHERE resolution = ? ORDER BY ts", (resolution,))]


def test_recompute_rewrites_the_stored_walls_for_the_house(conn):
    df, dq = _weather_rows(conn)
    config.set_setting(conn, "lat", str(LAT))
    config.set_setting(conn, "lon", str(LON))
    before = _stored(conn, "1h", "wall_s")
    config.set_setting(conn, sun.WALLS_KEY, "[30, 120, 210, 300]")
    profile = geo.parse_pvgis_horizon(fixture("pvgis_horizon.json"))
    config.set_setting(conn, sun.HORIZON_KEY, json.dumps(profile))
    counts = recompute_sun(conn)
    assert counts == {"weather_1h": 8, "weather_15m": 8, "typical_year": 0}
    want = sun.add_sun_columns(df, LAT, LON, 60, walls=[30, 120, 210, 300], horizon=sun.parse_horizon(json.dumps(profile)))
    assert _stored(conn, "1h", "wall_s") == pytest.approx(want["wall_s"].tolist())
    assert _stored(conn, "1h", "wall_s") != pytest.approx(before)
    want_q = sun.add_sun_columns(dq.assign(snow_depth=0.0), LAT, LON, 15, walls=[30, 120, 210, 300],
                                 horizon=sun.parse_horizon(json.dumps(profile)))
    assert _stored(conn, "15m", "wall_e") == pytest.approx(want_q["wall_e"].tolist())
    assert _stored(conn, "1h", "temp") == [30.0] * 8   # nothing else changes


def test_the_weather_service_gets_a_rounded_location():
    from hvac.weather.fetcher import weather_point

    assert weather_point(38.4565123, -84.9433987) == (38.46, -84.94)


def test_saving_the_house_stores_walls_and_marks_the_refit(conn):
    _weather_rows(conn)
    conn.execute(
        "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at) "
        "VALUES ('rc_heat', 0, 100, '{}', '{}', '{\"rolling\": true}', 'B', 1), "
        "('rc_heat', 0, 200, '{}', '{}', '{\"rolling\": false}', 'B', 1), "
        "('cp_heat', 0, 100, '{}', '{}', '{\"rolling\": true}', 'B', 1)"
    )
    conn.commit()
    result = house.save_house(conn, front=200.0, walls=[20, 110, 200, 290], lat=LAT, lon=LON, area_ft2=1356)
    assert result["recomputed"] and result["sun_rows"] == 16 and "rc_heat" in result["refit"]
    assert config.get_setting(conn, "house_wall_azimuths") == "[20.0, 110.0, 200.0, 290.0]"
    assert config.get_setting(conn, "house_front_bearing") == "200"
    assert config.get_setting(conn, "house_footprint_area_ft2") == "1356"
    kinds = conn.execute("SELECT kind, json_extract(metrics_json, '$.rolling') FROM model_fit ORDER BY kind").fetchall()
    assert [tuple(k) for k in kinds] == [("cp_heat", 1), ("rc_heat", 0)]   # the rc rolling window goes, the rest stays
    # flipping the front renames walls; nothing is recomputed
    assert house.set_front(conn, 110) == 110.0
    with pytest.raises(house.HouseError):
        house.set_front(conn, 150)
    # a bearing typed by hand squares the walls to it
    again = house.save_house(conn, front=95)
    assert again["walls"] == [5.0, 95.0, 185.0, 275.0] and again["front"] == 95.0
    with pytest.raises(house.HouseError):
        house.save_house(conn, front=10, walls=[0, 80, 180, 270])


def test_current_state_and_the_winter_shade(conn):
    config.set_setting(conn, "lat", str(LAT))
    config.set_setting(conn, "lon", str(LON))
    state = house.current(conn, date(2026, 12, 13), TZ)
    assert state["sun"]["winter"]["blocked_h"] == 0 and 9 < state["sun"]["winter"]["daylight_h"] < 10
    house.save_horizon(conn, geo.parse_pvgis_horizon(fixture("pvgis_horizon.json")))
    state = house.current(conn, date(2026, 12, 13), TZ)
    w = state["sun"]["winter"]
    assert 0.3 < w["blocked_h"] < 2.5 and w["direct_h"] == pytest.approx(w["daylight_h"] - w["blocked_h"], abs=0.02)
    assert w["first_direct"] > "07:50"
    assert state["sun"]["summer"]["daylight_h"] > 14
    assert len(state["horizon"]) == 48 and set(state["sun"]["paths"]) == {"winter", "equinox", "summer"}


# ---------------------------------------------------------------------------------- the page and its consent
@pytest.fixture
def client(tmp_path, services):
    from test_web_core import FakeCollector, make_client

    path = tmp_path / "hvac.sqlite3"
    conn = db.connect(path)
    try:
        _weather_rows(conn)
        config.set_setting(conn, "location_name", "Exampleville, KY")
    finally:
        conn.close()
    c = make_client(path, FakeCollector(), now=datetime(2026, 12, 13, 15, tzinfo=timezone.utc))
    c.db_path = path
    return c


def test_nothing_is_looked_up_until_the_owner_asks(client, services):
    page = client.get("/house")
    assert page.status_code == 200 and 'href="/house"' in page.text and "Your house" in page.text
    assert "only the address or coordinates are sent" in page.text and "Find my house" in page.text
    assert "/static/house.css" in page.text or "{% block head %}" not in page.text
    state = client.get("/api/house").json()
    assert state["located"] is False and state["sun"] is None
    assert client.get("/static/house.js").status_code == 200
    assert services.requests == []
    # coordinates are read here, not sent anywhere
    r = client.post("/api/house/locate", json={"query": "38.45, -84.95"})
    assert r.status_code == 200 and r.json()["fetched"] is False and services.requests == []
    # an address is looked up only on the POST
    r = client.post("/api/house/locate", json={"query": "123 Test Lane, Exampleville, KY"})
    assert r.status_code == 200 and r.json()["candidates"][0]["label"].startswith("123, Test Lane")
    assert [q.url.host for q in services.requests] == ["nominatim.openstreetmap.org"]


def test_the_page_flow_stores_the_house_but_never_the_address(client, services):
    typed = "123 Test Lane, Exampleville, KY"
    cand = client.post("/api/house/locate", json={"query": typed}).json()["candidates"][0]
    area = client.post("/api/house/buildings", json={"lat": cand["lat"], "lon": cand["lon"]}).json()
    assert area["suggested"] == 1001 and area["message"] is None
    b = next(x for x in area["buildings"] if x["id"] == 1001)
    r = client.post("/api/house/save", json={"lat": b["lat"], "lon": b["lon"], "walls": b["walls"], "front": b["front"], "area_ft2": b["area_ft2"]})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["result"]["recomputed"] and j["house"]["located"] and j["house"]["walls_from_house"]
    assert j["house"]["front"] == pytest.approx(200.0) and j["house"]["front_faces"] == "south-southwest"
    front_row = next(w for w in j["house"]["walls"] if w["front"])
    assert front_row["column"] == "wall_s" and front_row["name"] == "front"
    r = client.post("/api/house/horizon")
    assert r.status_code == 200 and r.json()["house"]["horizon"] and r.json()["house"]["sun"]["winter"]["blocked_h"] > 0
    r = client.post("/api/house/front", json={"front": 110})
    assert r.status_code == 200 and r.json()["house"]["front_faces"] == "east-southeast"
    conn = db.connect(client.db_path)
    try:
        stored = " ".join(str(v) for (v,) in conn.execute("SELECT value FROM setting"))
        assert "Test Lane" not in stored and "Exampleville, KY" in stored  # location_name was there before
        assert config.get_float(conn, "lat") == pytest.approx(b["lat"])
    finally:
        conn.close()
    r = client.post("/api/house/clear", json={"what": "horizon"})
    assert r.status_code == 200 and r.json()["house"]["horizon"] is None


def test_failures_and_fallbacks_on_the_page(client, services):
    services.answers["nominatim"] = []
    r = client.post("/api/house/locate", json={"query": "nowhere at all"})
    assert r.status_code == 200 and r.json()["candidates"] == [] and "no match" in r.json()["message"]
    services.fail = "network"
    r = client.post("/api/house/buildings", json={"lat": LAT, "lon": LON})
    assert r.status_code == 502 and "Could not reach" in r.json()["detail"]
    services.fail = None
    services.answers["overpass"] = {"version": 0.6, "elements": []}
    r = client.post("/api/house/buildings", json={"lat": LAT, "lon": LON})
    assert r.status_code == 200 and r.json()["buildings"] == [] and "front" in r.json()["message"]
    assert client.post("/api/house/horizon").status_code == 422     # no location yet
    # manual fallback: a bearing typed by hand, with the location
    r = client.post("/api/house/save", json={"front": 185, "lat": LAT, "lon": LON})
    assert r.status_code == 200 and r.json()["house"]["front"] == 185.0
    for bad in ({"front": 400}, {"front": "south"}, {"front": 10, "walls": [1, 2, 3, 4]}, {"front": 10, "lat": 95, "lon": 0}):
        assert client.post("/api/house/save", json=bad).status_code == 422
    assert client.post("/api/house/locate", json={"query": ""}).status_code == 422
    assert client.post("/api/house/clear", json={"what": "everything"}).status_code == 422


def test_the_page_script_makes_no_outside_calls():
    from hvac.web import app as webapp

    js = (Path(webapp.__file__).parent / "static" / "house.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js
    assert not __import__("re").search(r"https?://", js.replace("http://www.w3.org/2000/svg", ""))


# ---------------------------------------------------------------------------------- command line
def test_cli_locate_pick_horizon_and_recompute(tmp_path, monkeypatch, services, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    try:
        _weather_rows(conn)
    finally:
        conn.close()
    assert cli.main(["house", "locate", "123 Test Lane, Exampleville, KY"]) == 0
    out = capsys.readouterr().out
    assert "1001: house, 123 Test Lane" in out and "best match" in out and "Location stored" in out
    services.answers["overpass"] = fixture("overpass_way.json")
    assert cli.main(["house", "pick", "1001"]) == 0
    out = capsys.readouterr().out
    assert "front 200 (south-southwest)" in out and "refit" in out
    assert cli.main(["house", "horizon"]) == 0
    assert "Horizon stored: 48 points" in capsys.readouterr().out
    assert cli.main(["house", "show"]) == 0
    out = capsys.readouterr().out
    assert "walls: 20, 110, 200, 290" in out and "horizon: 48 points" in out
    assert cli.main(["weather", "recompute-sun"]) == 0
    assert "recomputed the sun and wall columns of 16 weather rows" in capsys.readouterr().out
    services.fail = "network"
    assert cli.main(["house", "locate", "somewhere else"]) == 1
    assert "Could not reach OpenStreetMap" in capsys.readouterr().out


def test_buildings_fall_back_to_a_backup_overpass_server_when_the_main_one_errors(services):
    """overpass-api.de often answers 502/504 under load; the lookup moves on to a backup copy of the service."""
    def handler(request):
        services.requests.append(request)
        if request.url.host == "overpass-api.de":
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, json=services.answers["overpass"])
    lookup.TRANSPORT = httpx.MockTransport(handler)
    area = lookup.buildings_near(LAT, LON)
    assert area["buildings"]
    hosts = [q.url.host for q in services.requests]
    assert hosts[0] == "overpass-api.de" and len(hosts) == 2 and hosts[1] != "overpass-api.de"


def test_buildings_say_busy_when_every_overpass_server_errors(services):
    def handler(request):
        services.requests.append(request)
        return httpx.Response(504, text="Gateway Timeout")
    lookup.TRANSPORT = httpx.MockTransport(handler)
    with pytest.raises(lookup.LookupFailed, match="busy"):
        lookup.buildings_near(LAT, LON)
    assert len(services.requests) == len(lookup.OVERPASS_URLS) + 1   # and the main OpenStreetMap API last


def test_buildings_move_on_when_an_overpass_server_sends_an_html_error_page(services):
    def handler(request):
        services.requests.append(request)
        if request.url.host == "overpass-api.de":
            return httpx.Response(200, text="<?xml version='1.0'?><html>runtime error: too busy</html>")
        return httpx.Response(200, json=services.answers["overpass"])
    lookup.TRANSPORT = httpx.MockTransport(handler)
    assert lookup.buildings_near(LAT, LON)["buildings"]
    assert len(services.requests) == 2


def _osm_map_answer():
    """A small /api/0.6/map.json answer: one square building around (LAT, LON) and a named street south of it."""
    d = 0.0001
    nodes = [(1, LAT - d, LON - d), (2, LAT - d, LON + d), (3, LAT + d, LON + d), (4, LAT + d, LON - d),
             (5, LAT - 3 * d, LON - 5 * d), (6, LAT - 3 * d, LON + 5 * d)]
    return {"elements": [{"type": "node", "id": i, "lat": la, "lon": lo} for i, la, lo in nodes] + [
        {"type": "way", "id": 900, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "house"}},
        {"type": "way", "id": 901, "nodes": [5, 6], "tags": {"highway": "residential", "name": "Test Lane"}},
        {"type": "way", "id": 902, "nodes": [1, 5], "tags": {"barrier": "fence"}},
    ]}


def _all_overpass_down(services, osm=None):
    def handler(request):
        services.requests.append(request)
        if request.url.host == "api.openstreetmap.org":
            if request.url.path == "/api/0.6/way/900/full.json":
                ans = _osm_map_answer()
                ans["elements"] = [e for e in ans["elements"] if e["id"] in (1, 2, 3, 4, 900)]
                return httpx.Response(200, json=ans)
            return httpx.Response(200, json=osm if osm is not None else _osm_map_answer())
        return httpx.Response(502, text="Bad Gateway")
    lookup.TRANSPORT = httpx.MockTransport(handler)


def test_buildings_come_from_the_main_openstreetmap_api_when_every_overpass_server_is_down(services):
    _all_overpass_down(services)
    area = lookup.buildings_near(LAT, LON)
    assert [b["id"] for b in area["buildings"]] == [900] and area["buildings"][0]["contains_point"]
    assert area["streets"][0]["name"] == "Test Lane"
    assert area["buildings"][0]["street"]["name"] == "Test Lane"
    osm = [q for q in services.requests if q.url.host == "api.openstreetmap.org"]
    assert len(osm) == 1 and osm[0].url.path == "/api/0.6/map.json" and osm[0].method == "GET"
    west, south, east, north = map(float, osm[0].url.params["bbox"].split(","))
    assert west < LON < east and south < LAT < north and (north - south) < 0.01


def test_a_picked_building_comes_from_the_main_openstreetmap_api_when_overpass_is_down(services):
    _all_overpass_down(services)
    area = lookup.building_by_id(900)
    assert area["buildings"][0]["id"] == 900
    assert [q.url.path for q in services.requests if q.url.host == "api.openstreetmap.org"] == [
        "/api/0.6/way/900/full.json", "/api/0.6/map.json"]


def test_p5_save_location_clears_auto_discovered_station_on_move(conn):
    house.save_location(conn, 38.45, -84.95)
    config.set_setting(conn, "nws_station", "KLEX")
    config.set_setting(conn, "nws_station_name", "Lexington Blue Grass Airport")
    # Small move (<= 0.02 deg) keeps station
    house.save_location(conn, 38.455, -84.955)
    assert config.get_setting(conn, "nws_station") == "KLEX"
    # Moving > 0.02 deg clears auto-discovered station so WeatherJobs re-discovers nearest airport
    house.save_location(conn, 39.10, -84.51)
    assert config.get_setting(conn, "nws_station") == ""
    assert config.get_setting(conn, "nws_station_name") == ""
    # Manual station (without auto-set nws_station_name) is preserved
    config.set_setting(conn, "nws_station", "KCVG")
    house.save_location(conn, 40.00, -83.00)
    assert config.get_setting(conn, "nws_station") == "KCVG"
