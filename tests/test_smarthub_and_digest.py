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
        "Clark Energy Cooperative Export\n"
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

    # 7:15 AM EST (12:15 UTC) -> sends once
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 12, 15, tzinfo=timezone.utc)) is True
    assert len(sent_payloads) == 1
    assert "8h 00m heating" in sent_payloads[0][1].decode("utf-8")

    # 8:00 AM EST same day -> does NOT send twice
    assert await alerts.maybe_send_digest(conn, FakeHTTP(), datetime(2026, 12, 20, 13, 0, tzinfo=timezone.utc)) is False
    assert len(sent_payloads) == 1
