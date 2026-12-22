"""Tests for SmartHub hourly CSV importer, daily morning ntfy digest, and hardened autostart XML."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from hvac import alerts, autostart, config, db
from hvac.sources import smarthub


def test_autostart_xml_has_watchdog_and_999_retries():
    xml = autostart.build_task_xml("pythonw.exe", r"C:\HvacInsight", r"PC\User")
    assert "<Interval>PT15M</Interval>" in xml
    assert "<Count>999</Count>" in xml
    assert "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>" in xml


def test_smarthub_parse_and_import_hourly_csv(tmp_path):
    csv_text = (
        "Utility SmartHub Export\n"
        "Date/Time,Usage (kWh)\n"
        "12/19/2026 00:00,2.5\n"
        "12/19/2026 01:00,1.2\n"
        "12/19/2026 02:00,3.1\n"
    )
    conn = db.connect(":memory:")
    res = smarthub.import_hourly_csv(conn, csv_text, tz="America/New_York")
    assert res["hours"] == 3
    assert res["total_kwh"] == pytest.approx(6.8, abs=0.05)
    # 3 hours * 12 five-minute points = 36 rows stored as whole_home
    n_rows = conn.execute("SELECT count(*) FROM power WHERE circuit = 'whole_home'").fetchone()[0]
    assert n_rows == 36

    # Also test folder auto-import & archiving
    imp_dir = tmp_path / "imports"
    imp_dir.mkdir()
    (imp_dir / "smarthub.csv").write_text(csv_text, encoding="utf-8")
    done = smarthub.scan_import_folder(conn, imp_dir)
    assert len(done) == 1 and done[0]["hours"] == 3
    assert not (imp_dir / "smarthub.csv").exists()
    assert (imp_dir / "done" / "smarthub.csv").exists()


def test_smarthub_hourly_72h_estimates_and_saves_hp_kw():
    import pandas as pd

    from hvac.weather import store

    conn = db.connect(":memory:")
    config.set_setting(conn, "tz", "UTC")
    start = pd.Timestamp("2026-12-01T00:00:00Z")

    # Seed 73 weather points covering 72 hours [2026-12-01 00:00 .. 2026-12-04 00:00]
    wx_idx = pd.date_range(start, periods=73, freq="1h", tz="UTC")
    store.upsert_weather(conn, pd.DataFrame({"temp": [32.0] * 73}, index=wx_idx), "1h", "obs")

    # Seed thermostat samples: alternating run_frac across 72 hours, true baseload = 0.50 kW, true hp_kw = 2.00 kW
    csv_lines = ["Utility Hourly Export", "Date/Time,Usage (kWh)"]
    with conn:
        for h in range(72):
            t_start = int((start + pd.Timedelta(hours=h)).timestamp())
            frac = (h % 4) * 0.25  # 0.0, 0.25, 0.50, 0.75
            if frac == 0.0:
                conn.execute(
                    "INSERT INTO sample(ts, indoor_temp, mode, heat_sp, equipment_status, aux_power) VALUES (?,68,1,68,0,0)",
                    (t_start,),
                )
            else:
                on_s = int(round(frac * 3600))
                conn.execute(
                    "INSERT INTO sample(ts, indoor_temp, mode, heat_sp, equipment_status, aux_power) VALUES (?,68,1,68,1,0)",
                    (t_start,),
                )
                conn.execute(
                    "INSERT INTO sample(ts, indoor_temp, mode, heat_sp, equipment_status, aux_power) VALUES (?,68,1,68,0,0)",
                    (t_start + on_s,),
                )
            kwh = 0.50 + 2.00 * frac
            stamp = (start + pd.Timedelta(hours=h)).strftime("%Y-%m-%d %H:%M")
            csv_lines.append(f"{stamp},{kwh:.3f}")
        # Mark known_until past the 72nd hour
        conn.execute(
            "INSERT INTO raw_event(received_at, source, payload_json) VALUES (?, 'live', '{}')",
            (int((start + pd.Timedelta(hours=72, minutes=5)).timestamp()),),
        )

    res = smarthub.import_hourly_csv(conn, "\n".join(csv_lines), tz="UTC")
    assert res["hours"] == 72
    est = res["hp_estimate"]
    assert est is not None
    assert est["n_hours"] == 72
    assert est["avg_hp_kw"] == pytest.approx(2.00, abs=0.05)
    assert est["baseload_kw"] == pytest.approx(0.50, abs=0.05)
    assert est["hp_kw_se"] >= 0.0
    assert est["r2"] > 0.99
    assert float(config.get_setting(conn, "utility_hp_kw")) == pytest.approx(2.00, abs=0.05)
    meta = json.loads(config.get_setting(conn, "utility_hp_kw_meta"))
    assert "hp_kw_se" in meta and meta["n_hours"] == 72


def test_smarthub_daily_preamble_exclusions_huber_and_folder_scan(tmp_path):
    from datetime import date, timedelta

    conn = db.connect(":memory:")
    base = date(2026, 11, 1)
    lines = ["Utility Meter Export", "Generated: 2026-12-20 08:00", "Account: Redacted", "Date,Usage (kWh)"]
    with conn:
        for i in range(18):
            d = (base + timedelta(days=i)).isoformat()
            heat_h = 2.0 + (i % 9) * 1.2
            # Day 0 has a massive EV/oven outlier (+180 kWh), Day 16 has cooling, Day 17 is excluded
            kwh = 30.0 + 2.20 * heat_h + (180.0 if i == 0 else 0.0)
            cool_min = 30.0 if i == 16 else 0.0
            aux_min = 25.0 if i == 15 else 0.0
            excl = "away" if i == 17 else None
            conn.execute(
                "INSERT INTO day(date, data_json, coverage_pct, excluded_reason) VALUES (?, ?, 100.0, ?)",
                (
                    d,
                    json.dumps({"runtime_heat_min": heat_h * 60.0, "runtime_cool_min": cool_min, "runtime_aux_min": aux_min}),
                    excl,
                ),
            )
            lines.append(f"{d},{kwh:.2f}")
        # Out-of-range dates in CSV must be ignored
        lines.append("1995-01-01,50.0")
        lines.append("2099-01-01,50.0")

    imp = tmp_path / "imports"
    imp.mkdir()
    (imp / "daily.csv").write_text("\n".join(lines), encoding="utf-8")
    done = smarthub.scan_import_folder(conn, imp)
    assert len(done) == 1 and done[0]["granularity"] == "daily"
    assert done[0]["days"] == 18
    est = done[0]["hp_estimate"]
    assert est is not None
    # 18 total minus 3 excluded (cool, aux, excluded_reason) = 15 clean days, Huber ignores Day 0's +180 kWh outlier!
    assert est["n_days"] == 15
    assert est["avg_hp_kw"] == pytest.approx(2.20, abs=0.10)
    assert float(config.get_setting(conn, "utility_hp_kw")) == pytest.approx(2.20, abs=0.10)
    meta = json.loads(config.get_setting(conn, "utility_hp_kw_meta"))
    assert "hp_kw_se" in meta and meta["p_value"] < 0.05


@pytest.mark.asyncio
async def test_morning_digest_sends_once_after_target_hour():
    conn = db.connect(":memory:")
    config.set_setting(conn, "tz", "America/New_York")
    config.set_setting(conn, "ntfy_topic", "test-topic-xyz")
    config.set_setting(conn, "digest_hour", "7")
    conn.execute(
        "INSERT INTO day(date, data_json, coverage_pct) VALUES (?,?,?)",
        ("2026-12-19", json.dumps({"runtime_heat_min": 480.0, "out_mean": 34.0}), 100.0),
    )
    conn.commit()

    sent_payloads = []

    class FakeResp:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def text(self): return ""

    class FakeHTTP:
        def post(self, url, data=None, headers=None, timeout=None):
            sent_payloads.append((url, data, headers))
            return FakeResp()

    # 6:30 AM EST (11:30 UTC) -> too early
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 11, 30, tzinfo=timezone.utc)) is False
    assert len(sent_payloads) == 0

    # 12:30 PM EST (17:30 UTC, >= target_hour + 4) -> outside 4h morning window
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 17, 30, tzinfo=timezone.utc)) is False
    assert len(sent_payloads) == 0

    # 7:15 AM EST (12:15 UTC) -> sends once and records in `alert` table
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 12, 15, tzinfo=timezone.utc)) is True
    assert len(sent_payloads) == 1
    assert "8h 00m heating" in sent_payloads[0][1].decode("utf-8")
    logged = conn.execute("SELECT kind, sent FROM alert").fetchall()
    assert [(r[0], r[1]) for r in logged] == [("daily_digest", 1)]

    # 8:00 AM EST same day -> does NOT send twice
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 13, 0, tzinfo=timezone.utc)) is False
    assert len(sent_payloads) == 1
