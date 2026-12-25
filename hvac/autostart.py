"""Start HVAC Insight when the user signs in (Windows Scheduled Task "HVAC Insight").

Nothing here runs unless the user types `python -m hvac install-startup`.
"""
from __future__ import annotations

import getpass
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import escape

TASK_NAME = "HVAC Insight"

_XML = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>HVAC Insight: records the thermostat and weather, serves the dashboard.</Description></RegistrationInfo>
  <Triggers>
{boot_trigger}    <LogonTrigger><Enabled>true</Enabled><UserId>{user}</UserId></LogonTrigger>
    <TimeTrigger>
      <Repetition><Interval>PT15M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>
      <StartBoundary>2026-01-01T00:00:00</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author"><UserId>{user}</UserId><LogonType>{logon_type}</LogonType><RunLevel>{run_level}</RunLevel></Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec><Command>{command}</Command><Arguments>{arguments}</Arguments><WorkingDirectory>{workdir}</WorkingDirectory></Exec>
  </Actions>
</Task>
"""


class AutostartError(RuntimeError):
    pass


def build_task_xml(
    python: str | Path,
    workdir: str | Path,
    user: str,
    at_boot: bool = False,
    *,
    watchdog: bool = False,
    data_dir: str | Path | None = None,
) -> str:
    boot_trigger = "    <BootTrigger><Enabled>true</Enabled></BootTrigger>\n" if at_boot else ""
    logon_type = "S4U" if at_boot else "InteractiveToken"
    run_level = "HighestAvailable" if at_boot else "LeastPrivilege"
    args = ["-m", "hvac", "run"]
    if watchdog:
        args.append("--watchdog")
    if data_dir is not None and str(data_dir).strip():
        args.extend(["--data-dir", os.path.normpath(str(data_dir).strip())])
    return _XML.format(
        user=escape(user),
        command=escape(str(python)),
        arguments=escape(subprocess.list2cmdline(args)),
        workdir=escape(str(workdir)),
        boot_trigger=boot_trigger,
        logon_type=logon_type,
        run_level=run_level,
    )


def _schtasks(cmd: list[str]) -> tuple[int, str]:
    done = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return done.returncode, (done.stdout + done.stderr).strip()


def _default_python() -> Path:
    """pythonw.exe (no console window) next to the running interpreter, else the interpreter."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return windowless if windowless.exists() else exe


def _default_user() -> str:
    domain = os.environ.get("USERDOMAIN")
    return f"{domain}\\{getpass.getuser()}" if domain else getpass.getuser()


def install(
    run: Callable[[list[str]], tuple[int, str]] = _schtasks,
    workdir: Path | None = None,
    python: Path | None = None,
    user: str | None = None,
    tmp_dir: Path | None = None,
    at_boot: bool = False,
    data_dir: str | Path | None = None,
) -> str:
    """Register (or replace) the logon (and optional boot) task for the current user. Raises AutostartError."""
    workdir = Path(workdir) if workdir else Path(__file__).resolve().parent.parent
    python = Path(python) if python else _default_python()
    effective_data = data_dir if data_dir is not None else os.environ.get("HVAC_DATA")
    xml = build_task_xml(
        python,
        workdir,
        user or _default_user(),
        at_boot=at_boot,
        watchdog=True,
        data_dir=effective_data,
    )
    fd, name = tempfile.mkstemp(suffix=".xml", dir=tmp_dir)
    os.close(fd)
    path = Path(name)
    try:
        path.write_text(xml, encoding="utf-16")  # schtasks wants UTF-16 with a BOM
        code, out = run(["schtasks", "/Create", "/TN", TASK_NAME, "/XML", str(path), "/F"])
    finally:
        path.unlink(missing_ok=True)
    if code != 0:
        hint = " (run from an Administrator prompt when using --at-boot)" if at_boot else ""
        raise AutostartError(f"could not create the scheduled task{hint}: {out}")
    when = "at boot and sign-in" if at_boot else "at sign-in"
    return (
        f'Scheduled task "{TASK_NAME}" registered: runs `{python} -m hvac run` in {workdir} '
        f"{when} with a 15-minute watchdog and automatic restart on failure."
    )


def remove(run: Callable[[list[str]], tuple[int, str]] = _schtasks) -> str:
    code, out = run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"])
    if code != 0:
        raise AutostartError(f"could not remove the scheduled task: {out}")
    return f'Scheduled task "{TASK_NAME}" removed.'
