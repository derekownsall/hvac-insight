import asyncio
import logging
import sqlite3
from pathlib import Path

import pytest

from hvac import autostart, cli, runner


@pytest.fixture
def log_file(tmp_path):
    handler = runner.setup_logging(tmp_path / "logs")
    yield tmp_path / "logs" / "hvac.log"
    logging.getLogger().removeHandler(handler)
    handler.close()


def make_ctx(conn_factory=None):
    return runner.AppContext(
        conn_factory=conn_factory or (lambda: sqlite3.connect(":memory:")),
        http=None,
        collector=None,
        stop=asyncio.Event(),
    )


async def test_job_crash_is_isolated(log_file, monkeypatch):
    monkeypatch.setattr(runner, "RESTART_DELAY_S", 0.05)
    ctx = make_ctx()
    counter = {"n": 0, "crashes": 0}

    async def crasher(ctx):
        counter["crashes"] += 1
        raise RuntimeError("boom from test job")

    async def counting(ctx):
        while not ctx.stop.is_set():
            counter["n"] += 1
            await asyncio.sleep(0.01)

    jobs = {"crasher": crasher, "counting": counting}
    task = asyncio.create_task(runner.run_jobs(ctx, jobs))
    await asyncio.sleep(0.15)
    first = counter["n"]
    await asyncio.sleep(0.15)
    assert counter["n"] > first > 0
    assert counter["crashes"] >= 2  # restarted after the delay
    ctx.stop.set()
    await asyncio.wait_for(task, 2)
    for h in logging.getLogger().handlers:
        h.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "crasher" in text and "boom from test job" in text and "Traceback" in text


async def test_stop_event_stops_all():
    ctx = make_ctx()
    ticks = {"a": 0, "b": 0}

    def make(name):
        async def job(ctx):
            while not ctx.stop.is_set():
                ticks[name] += 1
                try:
                    await asyncio.wait_for(ctx.stop.wait(), 0.01)
                except TimeoutError:
                    pass
        return job

    task = asyncio.create_task(runner.run_jobs(ctx, {"a": make("a"), "b": make("b")}))
    await asyncio.sleep(0.1)
    assert ticks["a"] > 0 and ticks["b"] > 0
    ctx.stop.set()
    await asyncio.wait_for(task, 2)
    assert task.done()


async def test_stuck_job_is_cancelled_after_grace(monkeypatch):
    monkeypatch.setattr(runner, "STOP_GRACE_S", 0.1)
    ctx = make_ctx()

    async def stubborn(ctx):
        while True:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise

    task = asyncio.create_task(runner.run_jobs(ctx, {"stubborn": stubborn}))
    await asyncio.sleep(0.05)
    ctx.stop.set()
    await asyncio.wait_for(task, 2)


async def test_sleep_between_restarts_is_interrupted_by_stop(monkeypatch):
    monkeypatch.setattr(runner, "RESTART_DELAY_S", 60)
    ctx = make_ctx()

    async def crasher(ctx):
        raise RuntimeError("x")

    task = asyncio.create_task(runner.run_jobs(ctx, {"crasher": crasher}))
    await asyncio.sleep(0.05)
    ctx.stop.set()
    await asyncio.wait_for(task, 2)


def test_register_job_is_picked_up(monkeypatch):
    monkeypatch.setattr(runner, "_JOBS", {})

    async def job(ctx):
        pass

    runner.register_job("later-task", job)
    assert runner.registered_jobs() == {"later-task": job}


async def test_run_all_stops_on_event(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    monkeypatch.setattr(runner, "_JOBS", {})
    seen = {}

    async def extra(ctx):
        seen["collector"] = ctx.collector
        seen["conn"] = ctx.conn_factory()
        seen["http"] = ctx.http
        ctx.stop.set()  # a job can end the whole run in tests

    runner.register_job("extra", extra)

    async def fake_builtin(ctx):
        await ctx.stop.wait()

    monkeypatch.setattr(runner, "_builtin_jobs", lambda: {"fake": fake_builtin})
    await asyncio.wait_for(runner.run_all(with_web=False, install_signals=False), 5)
    assert seen["collector"] is not None
    assert seen["http"] is not None
    assert seen["conn"].execute("SELECT count(*) FROM raw_event").fetchone()[0] == 0
    seen["conn"].close()
    assert (tmp_path / "logs" / "hvac.log").exists()
    for h in list(logging.getLogger().handlers):
        if getattr(h, "baseFilename", "").endswith("hvac.log"):
            logging.getLogger().removeHandler(h)
            h.close()


def test_log_rotation_settings(log_file):
    handler = next(h for h in logging.getLogger().handlers if getattr(h, "baseFilename", "") == str(log_file))
    assert handler.maxBytes == 2 * 1024 * 1024
    assert handler.backupCount == 4  # current file + 4 backups = 5 files of 2 MB


# ---- startup at sign-in --------------------------------------------------------
def test_task_xml_has_logon_trigger_and_restart():
    xml = autostart.build_task_xml(r"C:\HvacInsight\.venv\Scripts\pythonw.exe", r"C:\HvacInsight", "PC\\User")
    assert "<LogonTrigger>" in xml and "<BootTrigger>" not in xml
    assert "<UserId>PC\\User</UserId>" in xml
    assert "<LogonType>InteractiveToken</LogonType>" in xml
    assert "<RunLevel>LeastPrivilege</RunLevel>" in xml
    assert "<Interval>PT1M</Interval>" in xml and "<Count>999</Count>" in xml
    assert "<Command>C:\\HvacInsight\\.venv\\Scripts\\pythonw.exe</Command>" in xml
    assert "<Arguments>-m hvac run</Arguments>" in xml
    assert "<WorkingDirectory>C:\\HvacInsight</WorkingDirectory>" in xml
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml


def test_task_xml_at_boot_uses_s4u_and_boot_trigger():
    xml = autostart.build_task_xml(r"C:\HvacInsight\.venv\Scripts\pythonw.exe", r"C:\HvacInsight", "PC\\User", at_boot=True)
    assert "<BootTrigger><Enabled>true</Enabled></BootTrigger>" in xml
    assert "<LogonTrigger><Enabled>true</Enabled><UserId>PC\\User</UserId></LogonTrigger>" in xml
    assert "<LogonType>S4U</LogonType>" in xml
    assert "<RunLevel>HighestAvailable</RunLevel>" in xml


def test_task_xml_escapes_user_name():
    xml = autostart.build_task_xml("p.exe", "C:\\w", "A&B\\<x>")
    assert "A&amp;B\\&lt;x&gt;" in xml


def test_install_writes_xml_and_calls_schtasks(tmp_path):
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        xml_path = Path(cmd[cmd.index("/XML") + 1])
        assert xml_path.exists() and xml_path.read_bytes()[:2] == b"\xff\xfe"  # UTF-16 with BOM
        return 0, "SUCCESS"

    msg = autostart.install(run=fake_run, workdir=tmp_path, python=tmp_path / "pythonw.exe",
                            user="PC\\User", tmp_dir=tmp_path)
    assert calls[0][:4] == ["schtasks", "/Create", "/TN", "HVAC Insight"]
    assert "/F" in calls[0]
    assert "HVAC Insight" in msg
    assert not list(tmp_path.glob("*.xml"))  # temp file cleaned up


def test_install_reports_failure(tmp_path):
    with pytest.raises(autostart.AutostartError, match="access denied"):
        autostart.install(run=lambda cmd: (1, "access denied"), workdir=tmp_path,
                          python=tmp_path / "pythonw.exe", user="PC\\User", tmp_dir=tmp_path)


def test_remove_calls_schtasks_delete():
    calls = []
    msg = autostart.remove(run=lambda cmd: (calls.append(cmd), (0, "ok"))[1])
    assert calls == [["schtasks", "/Delete", "/TN", "HVAC Insight", "/F"]]
    assert "removed" in msg.lower()


def test_cli_install_startup_uses_autostart(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(autostart, "install", lambda **kw: seen.append(("install", kw.get("at_boot", False))) or "installed it")
    monkeypatch.setattr(autostart, "remove", lambda **kw: seen.append(("remove", False)) or "removed it")
    assert cli.main(["install-startup"]) == 0
    assert cli.main(["install-startup", "--at-boot"]) == 0
    assert cli.main(["install-startup", "--remove"]) == 0
    assert seen == [("install", False), ("install", True), ("remove", False)]
    out = capsys.readouterr().out
    assert "installed it" in out and "removed it" in out


def test_cli_install_startup_failure_returns_1(monkeypatch, capsys):
    def boom(**kw):
        raise autostart.AutostartError("nope")

    monkeypatch.setattr(autostart, "install", boom)
    assert cli.main(["install-startup"]) == 1
    assert "nope" in capsys.readouterr().out


def test_cli_registers_run():
    assert "run" in cli.build_parser().format_help()


# ---- fix round 1 -----------------------------------------------------------------
async def test_second_run_all_refuses_while_first_holds_lock(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    monkeypatch.setattr(runner, "_JOBS", {})
    started = asyncio.Event()

    async def fake_builtin(ctx):
        started.set()
        await ctx.stop.wait()

    monkeypatch.setattr(runner, "_builtin_jobs", lambda: {"fake": fake_builtin})
    first = asyncio.create_task(runner.run_all(with_web=False, install_signals=False))
    await asyncio.wait_for(started.wait(), 5)
    assert await asyncio.wait_for(runner.run_all(with_web=False, install_signals=False), 5) == 1
    assert "already running" in capsys.readouterr().out
    first_task_done = first.done()
    assert not first_task_done
    # stop the first: find its stop via a registered job is not needed; cancel it
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    # lock released: a new run can start
    again = asyncio.create_task(runner.run_all(with_web=False, install_signals=False))
    await asyncio.sleep(0.3)
    assert not again.done()
    again.cancel()
    await asyncio.gather(again, return_exceptions=True)
    for h in list(logging.getLogger().handlers):
        if getattr(h, "baseFilename", "").endswith("hvac.log"):
            logging.getLogger().removeHandler(h)
            h.close()


async def test_job_that_returns_is_restarted(monkeypatch, caplog):
    monkeypatch.setattr(runner, "RESTART_DELAY_S", 0.03)
    ctx = make_ctx()
    runs = {"n": 0}

    async def quitter(ctx):
        runs["n"] += 1

    task = asyncio.create_task(runner.run_jobs(ctx, {"quitter": quitter}))
    with caplog.at_level(logging.WARNING):
        await asyncio.sleep(0.2)
    assert runs["n"] >= 3
    assert "returned on its own" in caplog.text
    ctx.stop.set()
    await asyncio.wait_for(task, 2)


def test_run_main_logs_startup_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))

    async def broken(**kw):
        raise RuntimeError("startup kaboom")

    monkeypatch.setattr(runner, "run_all", broken)
    assert runner.run_main() == 1
    text = (tmp_path / "logs" / "hvac.log").read_text(encoding="utf-8")
    assert "startup kaboom" in text and "Traceback" in text
    for h in list(logging.getLogger().handlers):
        if getattr(h, "baseFilename", "").endswith("hvac.log"):
            logging.getLogger().removeHandler(h)
            h.close()


def test_run_main_falls_back_to_plain_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))

    async def broken(**kw):
        raise RuntimeError("second kaboom")

    def no_logging(*a, **k):
        raise OSError("log folder unusable")

    monkeypatch.setattr(runner, "run_all", broken)
    monkeypatch.setattr(runner, "setup_logging", no_logging)
    assert runner.run_main() == 1
    assert "second kaboom" in (tmp_path / "logs" / "hvac-startup-error.log").read_text(encoding="utf-8")


async def test_collector_job_builds_fresh_client_each_start(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    ctx = make_ctx()
    seen = []

    class FakeCollector:
        client = "initial"

        async def run(self, stop):
            seen.append(self.client)

    ctx.collector = FakeCollector()
    job = runner._builtin_jobs()["collector"]
    await job(ctx)
    await job(ctx)
    assert seen[0] is not seen[1] and "initial" not in seen


def test_httpx_loggers_silenced_and_stop_grace_under_docker_kill(log_file):
    assert runner.STOP_GRACE_S == 8.0
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING


async def test_safe_resolver_blocks_cloud_imds_and_allows_lan_loopback_and_mdns():
    class FakeInner:
        def __init__(self, host_ip):
            self.host_ip = host_ip

        async def resolve(self, host, port=0, family=0):
            return [{"hostname": host, "host": self.host_ip, "port": port, "family": family, "proto": 0, "flags": 0}]

        async def close(self):
            pass

    for blocked in ("169.254.169.254", "169.254.0.1", "::ffff:169.254.169.254", "fd00:ec2::254"):
        assert runner._is_imds_address(blocked) is True
        with pytest.raises(OSError, match="metadata"):
            await runner._SafeResolver(FakeInner(blocked)).resolve("evil.example", 80)
        with pytest.raises(OSError, match="metadata"):
            await runner._SafeResolver(FakeInner("93.184.216.34")).resolve(blocked, 80)

    for allowed in ("127.0.0.1", "::1", "192.168.1.50", "10.0.0.5", "fe80::1234", "fe80::1234%eth0"):
        assert runner._is_imds_address(allowed) is False
        res = await runner._SafeResolver(FakeInner(allowed)).resolve("device.local", 8123)
        assert res[0]["host"] == allowed


async def test_stop_sentinel_gracefully_stops_runner_and_cli_stop(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    monkeypatch.setattr(runner, "_JOBS", {})
    monkeypatch.setattr(runner, "STOP_CHECK_S", 0.05)
    started = asyncio.Event()

    async def fake_builtin(ctx):
        started.set()
        await ctx.stop.wait()

    monkeypatch.setattr(runner, "_builtin_jobs", lambda: {"fake": fake_builtin})
    assert cli.main(["stop"]) == 0
    assert "not running" in capsys.readouterr().out

    task = asyncio.create_task(runner.run_all(with_web=False, install_signals=False))
    await asyncio.wait_for(started.wait(), 5)
    (tmp_path / "hvac.stop").write_text("stop\n", encoding="ascii")
    assert await asyncio.wait_for(task, 5) == 0
    assert not (tmp_path / "hvac.stop").exists()
    for h in list(logging.getLogger().handlers):
        if getattr(h, "baseFilename", "").endswith("hvac.log"):
            logging.getLogger().removeHandler(h)
            h.close()
