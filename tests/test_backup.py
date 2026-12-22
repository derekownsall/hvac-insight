"""One-step backup and restore: every heat pump's database and the attachments, and no sign-ins or other secrets."""
import asyncio
import io
import json
import sqlite3
import zipfile

import pytest
from fastapi.testclient import TestClient

from hvac import backup, cli, config, db, runner
from hvac.web import auth
from hvac.web import app as webapp

SECRETS = ("ACCESS-SECRET-111", "REFRESH-SECRET-222", "HA-SECRET-333", "my-private-topic-444", "PIN-555", "RPIN-666",
           "HomeWifiName-777", "12 Secret Street", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJzZWNyZXQifQ.c2lnbmF0dXJl",
           "urlpassword888", "owner@example.invalid", "someone@example.invalid", "WEB-SESSION-SECRET-999",
           "WEB-PASSWORD-HASH-000")
RECORD = {"macAddress": "AA", "wifiName": "HomeWifiName-777", "latEnv": {"temp": 68},
          "preferences": {"pinCode": "PIN-555", "recoveryPinCode": "RPIN-666", "mode": 1},
          "userId": "someone@example.invalid", "deviceWeatherLocation": {"address": "12 Secret Street", "city": "Exampleville",
                                                                       "state": "KY"}}
LIVE = {"message_type": "StateUpdate", "action": {"pin_code": "PIN-555", "recovery_pin_code": "RPIN-666"},
        "note": "bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJzZWNyZXQifQ.c2lnbmF0dXJl"}


def fill(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("hvac.sqlite3", "system-2.sqlite3"):
        conn = db.connect(folder / name)
        for key, value in (("tz", "America/Chicago"), ("ntfy_topic", "my-private-topic-444"),
                           ("ntfy_server", "https://user:urlpassword888@ntfy.example"),
                           ("odd_access_token", "ACCESS-SECRET-111"), ("location_name", "Exampleville")):
            config.set_setting(conn, key, value)
        with conn:
            for source, payload in (("record", RECORD), ("live", LIVE),
                                    ("live", "error: token ACCESS-SECRET-111 REFRESH-SECRET-222 for owner@example.invalid")):
                conn.execute("INSERT INTO raw_event(received_at, source, payload_json) VALUES (1, ?, ?)",
                             (source, json.dumps(payload)))
            # a live message that is not a thermostat update is kept in a table of its own, with the same fields
            conn.execute("INSERT INTO unrecognized_message(received_at, payload_json) VALUES (1, ?)",
                         (json.dumps({"message_type": "Ack", "device": RECORD, "echo": LIVE}),))
            conn.execute("INSERT INTO alert(kind, ts, message) VALUES ('x', 1, 'failed: HA-SECRET-333')")
            conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (100, 68)")
        conn.close()
    (folder / "session.json").write_text(json.dumps(
        {"access_token": "ACCESS-SECRET-111", "refresh_token": "REFRESH-SECRET-222", "user_id": "owner@example.invalid"}),
        encoding="utf-8")
    (folder / "session.json.tmp").write_text("REFRESH-SECRET-222", encoding="utf-8")
    (folder / "ha_token").write_text("HA-SECRET-333\nhttp://ha.local:8123\n", encoding="utf-8")
    (folder / "web_auth.json").write_text(json.dumps(   # the optional dashboard password: its hash and session secret
        {"password": {"hash": "WEB-PASSWORD-HASH-000"}, "session_secret": "WEB-SESSION-SECRET-999"}), encoding="utf-8")
    (folder / "logs").mkdir()
    (folder / "logs" / "hvac.log").write_text("ACCESS-SECRET-111", encoding="utf-8")
    (folder / "hvac.lock").write_bytes(b"")
    (folder / "attachments" / "3").mkdir(parents=True)
    (folder / "attachments" / "3" / "abc-123.pdf").write_bytes(b"%PDF attachment")
    return folder


@pytest.fixture
def data(tmp_path, monkeypatch):
    folder = fill(tmp_path / "data")
    monkeypatch.setenv("HVAC_DATA", str(folder))
    return folder


def rows(path, sql):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def names(path):
    with zipfile.ZipFile(path) as z:
        return sorted(z.namelist())


def test_backup_holds_every_database_and_attachment_and_nothing_else(data, tmp_path):
    backup.write_backup(data, tmp_path / "b.zip")
    assert names(tmp_path / "b.zip") == ["attachments/3/abc-123.pdf", "hvac.sqlite3", "manifest.json", "system-2.sqlite3"]
    assert not list(data.glob(".backup-*"))


def test_no_secret_is_anywhere_in_the_backup_and_the_originals_are_untouched(data, tmp_path):
    backup.write_backup(data, tmp_path / "b.zip")
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        for name in z.namelist():
            blob = z.read(name)
            for secret in SECRETS:
                assert secret.encode() not in blob, f"{secret} is in {name}"
        z.extractall(tmp_path / "out")
    for name in ("hvac.sqlite3", "system-2.sqlite3"):
        out = tmp_path / "out" / name
        assert rows(out, "SELECT indoor_temp FROM sample") == [(68.0,)]
        settings = dict(rows(out, "SELECT key, value FROM setting"))
        assert settings["location_name"] == "Exampleville" and settings["ntfy_server"] == "https://ntfy.example"
        assert "ntfy_topic" not in settings and "odd_access_token" not in settings
        record = json.loads(rows(out, "SELECT payload_json FROM raw_event WHERE source = 'record'")[0][0])
        assert record["latEnv"] == {"temp": 68} and record["preferences"]["mode"] == 1
        assert record["deviceWeatherLocation"]["city"] == "Exampleville"
        assert rows(data / name, "SELECT value FROM setting WHERE key = 'ntfy_topic'") == [("my-private-topic-444",)]
        assert "PIN-555" in rows(data / name, "SELECT payload_json FROM raw_event WHERE source = 'record'")[0][0]


def test_backup_works_while_the_database_is_being_written(data, tmp_path):
    conn = db.connect(data / "hvac.sqlite3")
    with conn:
        conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (200, 70)")   # still only in the WAL file
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO sample(ts, indoor_temp) VALUES (300, 71)")
    try:
        backup.write_backup(data, tmp_path / "b.zip")
    finally:
        conn.rollback()
        conn.close()
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        z.extract("hvac.sqlite3", tmp_path / "out")
    assert rows(tmp_path / "out" / "hvac.sqlite3", "SELECT ts FROM sample ORDER BY ts") == [(100,), (200,)]


def test_backup_does_not_overwrite_a_file(data, tmp_path):
    (tmp_path / "b.zip").write_text("keep me")
    with pytest.raises(backup.BackupError):
        backup.write_backup(data, tmp_path / "b.zip")
    assert (tmp_path / "b.zip").read_text() == "keep me"


def test_backup_with_nothing_recorded_says_so(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(backup.BackupError):
        backup.write_backup(tmp_path / "empty", tmp_path / "b.zip")
    assert not (tmp_path / "b.zip").exists()


# ---- restore ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def made(data, tmp_path):
    backup.write_backup(data, tmp_path / "b.zip")
    return tmp_path / "b.zip"


def test_restore_into_an_empty_folder(made, tmp_path):
    target = tmp_path / "new"
    result = backup.restore(made, target)
    assert result["databases"] == 2 and result["attachments"] == 1 and result["moved_to"] is None
    assert (target / "attachments" / "3" / "abc-123.pdf").read_bytes() == b"%PDF attachment"
    assert rows(target / "system-2.sqlite3", "SELECT indoor_temp FROM sample") == [(68.0,)]
    assert not list(target.glob(".restore-*"))


def test_restore_refuses_to_overwrite_without_the_flag(made, data):
    before = (data / "hvac.sqlite3").read_bytes()
    with pytest.raises(backup.BackupError, match="--replace"):
        backup.restore(made, data)
    assert (data / "hvac.sqlite3").read_bytes() == before


def test_restore_replace_keeps_the_old_data_aside(made, data):
    conn = db.connect(data / "hvac.sqlite3")
    with conn:
        conn.execute("UPDATE sample SET indoor_temp = 99")
    conn.close()
    (data / "system-3.sqlite3").write_bytes((data / "system-2.sqlite3").read_bytes())
    (data / "hvac.sqlite3-wal").write_bytes(b"stale")
    aside = backup.restore(made, data, replace=True)["moved_to"]
    assert rows(data / "hvac.sqlite3", "SELECT indoor_temp FROM sample") == [(68.0,)]
    assert not (data / "hvac.sqlite3-wal").exists() and not (data / "system-3.sqlite3").exists()
    assert (aside / "hvac.sqlite3").exists() and (aside / "system-3.sqlite3").exists()
    assert (aside / "attachments" / "3" / "abc-123.pdf").exists()
    assert all((data / n).exists() for n in ("session.json", "ha_token", "web_auth.json"))   # sign-ins stay


def make_zip(path, entries, manifest=True):
    with zipfile.ZipFile(path, "w") as z:
        if manifest:
            z.writestr("manifest.json", json.dumps({"app": "hvac-insight", "format": 1}))
        for name, content in entries:
            info = zipfile.ZipInfo("x")
            info.filename = info.orig_filename = name   # as written, without the clean-up ZipInfo does
            z.writestr(info, content)
    return path


@pytest.mark.parametrize("name", [
    "../evil", "/etc/evil", "C:/evil", "attachments/../../evil", "attachments/1/..", "attachments\\1\\x", "session.json",
    "ha_token", "web_auth.json", "attachments/1/CON.txt", "attachments/1/x:stream", "attachments/1/.hidden", "other.sqlite3"])
def test_restore_refuses_unsafe_names(made, tmp_path, name):
    with zipfile.ZipFile(made) as z:
        database = z.read("hvac.sqlite3")
    bad = make_zip(tmp_path / "bad.zip", [("hvac.sqlite3", database), (name, b"x")])
    with pytest.raises(backup.BackupError):
        backup.restore(bad, tmp_path / "t")
    assert not (tmp_path / "t" / "hvac.sqlite3").exists() and not (tmp_path / "evil").exists()


def test_restore_refuses_oversized_entries(made, tmp_path, monkeypatch):
    monkeypatch.setattr(backup, "MAX_ATTACHMENT_BYTES", 4)
    with pytest.raises(backup.BackupError, match="too large"):
        backup.restore(made, tmp_path / "t")
    monkeypatch.setattr(backup, "MAX_ATTACHMENT_BYTES", 1000)
    monkeypatch.setattr(backup, "MAX_TOTAL_BYTES", 100)
    with pytest.raises(backup.BackupError, match="too large"):
        backup.restore(made, tmp_path / "t")


def test_restore_refuses_other_files_and_damaged_databases(tmp_path):
    (tmp_path / "text.zip").write_text("not a zip")
    for bad in (tmp_path / "text.zip", tmp_path / "missing.zip",
                make_zip(tmp_path / "nomanifest.zip", [("hvac.sqlite3", b"x")], manifest=False),
                make_zip(tmp_path / "damaged.zip", [("hvac.sqlite3", b"not a database" * 100)]),
                make_zip(tmp_path / "nodb.zip", [("attachments/1/a.txt", b"x")])):
        with pytest.raises(backup.BackupError):
            backup.restore(bad, tmp_path / "t")
    assert not (tmp_path / "t" / "hvac.sqlite3").exists()
    assert not list((tmp_path / "t").glob(".restore-*"))


# ---- command line and web --------------------------------------------------------------------------------------------
def test_cli_backup_and_restore(data, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["backup"]) == 0
    made = list(tmp_path.glob("hvac-backup-*.zip"))
    assert len(made) == 1 and str(made[0].name) in capsys.readouterr().out
    assert cli.main(["restore", str(made[0])]) == 1
    assert "--replace" in capsys.readouterr().out
    assert cli.main(["restore", str(made[0]), "--replace"]) == 0
    lock = runner.acquire_instance_lock(data)
    try:
        assert cli.main(["restore", str(made[0]), "--replace"]) == 1   # never under a running app
        assert cli.main(["backup", "while-running.zip"]) == 0
    finally:
        runner.release_instance_lock(lock)


def client(folder):
    ctx = runner.AppContext(conn_factory=lambda: db.connect(folder / "hvac.sqlite3"), http=None, collector=None,
                            stop=asyncio.Event())
    return TestClient(webapp.create_app(ctx), raise_server_exceptions=False)


def signed_in(data):
    """A client past a real (made-up) dashboard password; `fill` leaves an unusable one, which locks the app."""
    auth.set_password("made-up test password")
    c = client(data)
    assert c.post("/login", data={"password": "made-up test password"}, headers={"Origin": "http://testserver"},
                  follow_redirects=False).status_code == 303
    return c


def test_download_needs_a_sign_in(data):
    auth.set_password("made-up test password")
    r = client(data).post("/api/setup/backup", headers={"Origin": "http://testserver"})
    assert r.status_code == 401


def test_download_from_the_setup_page(data):
    c = signed_in(data)
    r = c.post("/api/setup/backup", headers={"Origin": "http://testserver"})
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"] and "hvac-backup-" in r.headers["content-disposition"]
    assert r.headers["cache-control"] == "no-store"
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert "system-2.sqlite3" in z.namelist() and "session.json" not in z.namelist()
    assert not list(data.glob(".backup-*"))
    page = c.get("/setup").text
    assert 'id="backup-download"' in page and "/static/backup.js" in page
    assert c.get("/static/backup.js").status_code == 200


def test_download_is_refused_for_other_sites_and_names(data):
    c = signed_in(data)
    assert c.post("/api/setup/backup", headers={"Origin": "http://elsewhere.example"}).status_code == 403
    assert c.post("/api/setup/backup", headers={"Host": "elsewhere.example"}).status_code == 403
    assert c.get("/api/setup/backup").status_code == 405   # a link on another page cannot start it


def test_heat_system_scrubbed_and_short_or_key_named_topics_never_corrupt_json(tmp_path):
    folder = tmp_path / "d"
    folder.mkdir()
    conn = db.connect(folder / "hvac.sqlite3")
    # Short topic (< 8 chars) and a topic matching a JSON schema key if >= 8 chars:
    config.set_setting(conn, "ntfy_topic", "mode")
    with conn:
        conn.execute(
            "INSERT INTO heat_system(id, name, source, entities, device_mac, power_entity, units, tons, backup) "
            "VALUES (2, 'Upstairs', 'smarthvac', 'climate.secret_room', 'AABBCCDDEE11', 'sensor.secret_power', 1, 2.0, 'none')"
        )
        conn.execute(
            "INSERT INTO day(date, data_json, coverage_pct) VALUES ('2026-12-01', ?, 100.0)",
            (json.dumps({"mode": "heating", "runtime_heat_min": 120.0}),),
        )
    conn.close()

    backup.write_backup(folder, tmp_path / "short.zip")
    with zipfile.ZipFile(tmp_path / "short.zip") as z:
        z.extract("hvac.sqlite3", tmp_path / "ext1")
    hs = rows(tmp_path / "ext1" / "hvac.sqlite3", "SELECT device_mac, entities, power_entity FROM heat_system WHERE id = 2")[0]
    assert hs == ("removed", "", "")
    day_raw = rows(tmp_path / "ext1" / "hvac.sqlite3", "SELECT data_json FROM day WHERE date = '2026-12-01'")[0][0]
    assert json.loads(day_raw) == {"mode": "heating", "runtime_heat_min": 120.0}

    # Now test a >= 8 char topic that happens to equal a JSON key ("runtime_heat_min")
    conn = db.connect(folder / "hvac.sqlite3")
    config.set_setting(conn, "ntfy_topic", "runtime_heat_min")
    with conn:
        conn.execute("INSERT INTO alert(kind, ts, message) VALUES ('x', 1, 'sent to runtime_heat_min')")
    conn.close()

    backup.write_backup(folder, tmp_path / "keytopic.zip")
    with zipfile.ZipFile(tmp_path / "keytopic.zip") as z:
        z.extract("hvac.sqlite3", tmp_path / "ext2")
    day_raw2 = rows(tmp_path / "ext2" / "hvac.sqlite3", "SELECT data_json FROM day WHERE date = '2026-12-01'")[0][0]
    assert json.loads(day_raw2) == {"mode": "heating", "runtime_heat_min": 120.0}
    alert_msg = rows(tmp_path / "ext2" / "hvac.sqlite3", "SELECT message FROM alert")[0][0]
    assert "runtime_heat_min" not in alert_msg and "removed" in alert_msg


def test_full_backup_and_weekly_auto_backup_pruning(data, tmp_path, monkeypatch, capsys):
    from datetime import datetime, timedelta, timezone

    monkeypatch.chdir(tmp_path)
    assert cli.main(["backup", "full.zip", "--full"]) == 0
    assert "Full local backup" in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path / "full.zip") as z:
        z.extract("hvac.sqlite3", tmp_path / "full_out")
    settings = dict(rows(tmp_path / "full_out" / "hvac.sqlite3", "SELECT key, value FROM setting"))
    assert settings["ntfy_topic"] == "my-private-topic-444"
    rec = json.loads(rows(tmp_path / "full_out" / "hvac.sqlite3", "SELECT payload_json FROM raw_event WHERE source = 'record'")[0][0])
    assert rec["macAddress"] == "AA"

    t0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    first = backup.maybe_auto_backup(data, now=t0)
    assert first is not None and first.name == "auto-2026-11-01.zip"
    # Within 7 days -> skipped
    assert backup.maybe_auto_backup(data, now=t0 + timedelta(days=3)) is None
    # Create 5 weekly backups total -> oldest pruned so only newest 4 remain
    for w in range(1, 5):
        made = backup.maybe_auto_backup(data, now=t0 + timedelta(days=7 * w))
        assert made is not None
    kept = sorted(p.name for p in (data / "backups").glob("auto-*.zip"))
    assert len(kept) == 4
    assert "auto-2026-11-01.zip" not in kept
    assert kept[-1] == "auto-2026-11-29.zip"


async def test_redacted_backup_restore_live_poll_and_rebuild_keeps_100_pct_history(tmp_path, monkeypatch):
    from pathlib import Path

    from hvac.collector import Collector, ingest, replay, store_raw

    fix = Path(__file__).parent / "fixtures"
    real_mac = "AABBCCDDEE00"
    t0 = 1797193540

    src_dir = tmp_path / "src_data"
    src_dir.mkdir()
    conn = db.connect(src_dir / "hvac.sqlite3")
    config.set_setting(conn, "device_mac", real_mac)

    dev = json.loads((fix / "device_record.json").read_text(encoding="utf-8"))
    live1 = json.loads((fix / "live_state_update.json").read_text(encoding="utf-8"))
    live2 = json.loads((fix / "live_state_update.json").read_text(encoding="utf-8"))
    live2["action"]["equipment_status"] = 0
    live2["action"]["equipment_status_timestamp"] = t0 + 180
    live2["lat_env_var"]["temperature"] = "70"

    for ts, source, payload in ((t0, "record", dev), (t0 + 60, "live", live1), (t0 + 240, "live", live2)):
        rid = store_raw(conn, source, payload, ts)
        ingest(conn, rid, source, payload, ts, real_mac)
    assert conn.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 2
    conn.close()

    # 1. Write share-safe redacted backup (scrubs macAddress/mac_address to "removed" and deletes device_mac setting)
    zip_path = tmp_path / "redacted.zip"
    backup.write_backup(src_dir, zip_path)

    # 2. Restore into fresh data folder
    dst_dir = tmp_path / "restored_data"
    monkeypatch.setenv("HVAC_DATA", str(dst_dir))
    backup.restore(zip_path, dst_dir)

    rconn = db.connect(dst_dir / "hvac.sqlite3")
    assert config.get_setting(rconn, "device_mac") == ""
    raw_macs = [
        json.loads(r[0]).get("macAddress") or json.loads(r[0]).get("mac_address")
        for r in rconn.execute("SELECT payload_json FROM raw_event ORDER BY id").fetchall()
    ]
    assert raw_macs == ["removed", "removed", "removed"]

    # 3. Live poll reconnects to the real thermostat and sets real device_mac
    live_dev = json.loads((fix / "device_record.json").read_text(encoding="utf-8"))
    live_dev["latEnv"]["temp"] = 71.0
    live_dev["preferences"]["equipmentStatus"] = 1
    live_dev["preferences"]["equipmentStatusTimestamp"] = t0 + 500

    class FakeCloud:
        async def devices_raw(self):
            return {"data": {"listDevices": [live_dev]}}

    col = Collector(rconn, FakeCloud(), "", now=lambda: t0 + 540)
    await col.poll_once()
    assert config.get_setting(rconn, "device_mac") == real_mac
    assert rconn.execute("SELECT COUNT(*) FROM sample").fetchone()[0] == 3
    rconn.close()

    # 4. Run full `hvac rebuild` / `replay`: 100% of historical samples MUST survive!
    rconn2 = db.connect(dst_dir / "hvac.sqlite3")
    replayed = replay(rconn2, now=t0 + 600)
    assert replayed == 4
    temps = [r[0] for r in rconn2.execute("SELECT indoor_temp FROM sample ORDER BY ts").fetchall()]
    assert temps == [69.0, 70.0, 71.0]
    rconn2.close()
