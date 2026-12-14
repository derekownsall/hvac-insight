from datetime import date

from hvac import config, db, tariff
from hvac.cloud.parse import Sample
from hvac.collector import replay
from hvac.sources import base


def sample(ts, temp, running=0):
    return Sample(ts=ts, indoor_temp=temp, indoor_rh=40.0, mode=1, heat_sp=68.0, cool_sp=None,
                  equipment_status=running, stage=1, fan_running=None, aux_power=None, preset_id=None,
                  hold_active=None, action_source=None, status_changed_ts=None)


def test_a_source_sample_is_stored_raw_and_survives_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    base.store_sample(conn, "csv", sample(1000, 68.0), 1000)
    base.store_sample(conn, "csv", sample(1060, 68.0), 1060)   # unchanged: no second row
    base.store_sample(conn, "csv", sample(1120, 68.0, 1), 1120)
    assert [r["ts"] for r in conn.execute("SELECT ts FROM sample ORDER BY ts")] == [1000, 1120]
    replay(conn)
    assert [r["ts"] for r in conn.execute("SELECT ts FROM sample ORDER BY ts")] == [1000, 1120]
    conn.close()


def test_price_comes_from_the_covering_bill_then_the_latest_then_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    conn = db.connect()
    assert tariff.price_per_kwh(conn, date(2026, 12, 1)) is None
    config.set_setting(conn, "electricity_price", "0.11")
    assert tariff.price_per_kwh(conn, date(2026, 12, 1)) == 0.11
    with conn:
        for start, end, price, ok in (("2026-10-01", "2026-10-31", 0.12, 1), ("2026-11-01", "2026-11-30", 0.13, 1),
                                      ("2026-12-01", "2026-12-31", 0.99, 0)):
            conn.execute("INSERT INTO bill(start_date, end_date, price_per_kwh, confirmed, added_at) "
                         "VALUES (?,?,?,?,0)", (start, end, price, ok))
    assert tariff.price_per_kwh(conn, date(2026, 10, 15)) == 0.12
    assert tariff.price_per_kwh(conn, date(2026, 12, 15)) == 0.13   # unconfirmed bill ignored
    conn.close()
