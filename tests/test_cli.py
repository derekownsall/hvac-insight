from hvac import cli, config, db


def test_init_db_and_settings(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path / "d"))
    assert cli.main(["init-db"]) == 0
    assert (tmp_path / "d" / "hvac.sqlite3").exists()
    assert cli.main(["settings", "set", "lat", "38.45"]) == 0
    assert cli.main(["settings", "set", "nope", "1"]) == 2
    capsys.readouterr()
    assert cli.main(["settings"]) == 0
    out = capsys.readouterr().out
    assert "lat = 38.45" in out and "tz = America/New_York" in out
    conn = db.connect()
    assert config.get_float(conn, "lat") == 38.45


# ---- final fix wave -----------------------------------------------------------------
def test_writing_commands_refuse_while_run_holds_the_lock(monkeypatch, tmp_path, capsys):
    from hvac import runner

    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    called = []
    import hvac.collector as collector

    monkeypatch.setattr(collector, "replay", lambda conn: called.append("replay") or 0)
    held = runner.acquire_instance_lock(tmp_path)
    assert held is not None
    try:
        for cmd in (["collect"], ["replay"], ["rebuild"], ["analyze"]):
            assert cli.main(cmd) == 1, cmd
            assert "stop it first" in capsys.readouterr().out
    finally:
        runner.release_instance_lock(held)
    assert called == []
    # lock free again: the command runs (and releases the lock afterwards)
    assert cli.main(["replay"]) == 0
    assert called == ["replay"]
    again = runner.acquire_instance_lock(tmp_path)
    assert again is not None
    runner.release_instance_lock(again)


def test_settings_set_validates_like_the_web_page(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    assert cli.main(["settings", "set", "lat", "nan"]) == 2
    assert cli.main(["settings", "set", "tz", "Not/AZone"]) == 2
    assert cli.main(["settings", "set", "web_port", "abc"]) == 2
    capsys.readouterr()
    assert cli.main(["settings", "set", "web_port", " 9000 "]) == 0
    assert "web_port = 9000" in capsys.readouterr().out
