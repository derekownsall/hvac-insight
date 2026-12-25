"""Headless browser smoke & mobile-UX test suite via Chrome DevTools Protocol (zero extra deps).

When Microsoft Edge or Chrome is installed locally, starts an ephemeral in-process demo server
and checks mobile (375x812) & desktop (1280x900) viewports for:
- Zero JS runtime exceptions and zero Content-Security-Policy violations
- Zero horizontal page overflow on mobile
- >= 44px touch targets on the mobile bottom navigation dock
- Working Plain / Technical toggle and /report rendering
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import aiohttp
import pytest
import uvicorn

from hvac import config, db, demo
from hvac.web.app import create_app


def _find_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chrome"),
        shutil.which("chromium"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_browser_profile(profile_dir: Path) -> None:
    """Seed Local State before launching any new Edge/Chrome profile on Windows."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "Local State").write_text(
        json.dumps({"password_manager": {"os_password_blank": False, "os_password_last_changed": "99999999999999999"}}),
        encoding="utf-8",
    )


@pytest.mark.skipif(sys.platform != "win32" and _find_browser() is None, reason="No local Chromium/Edge binary")
def test_mobile_and_desktop_browser_ux_and_csp(tmp_path):
    browser_bin = _find_browser()
    if browser_bin is None:
        pytest.skip("No local Edge/Chrome binary available")

    # 1. Build a populated demo DB in tmp_path
    from datetime import datetime, timezone

    now_dt = datetime(2026, 2, 15, 18, 0, tzinfo=timezone.utc)
    demo.build(tmp_path, now_dt, days=35)
    db_path = tmp_path / "hvac.sqlite3"
    conn = db.connect(db_path)
    config.set_setting(conn, "floor_area_sqft", "2000")
    config.set_setting(conn, "housing_type", "manufactured_hud")
    conn.close()

    class Ctx:
        collector = None
        http = None
        @staticmethod
        def conn_factory():
            return db.connect(db_path)

    app = create_app(Ctx(), now=lambda: now_dt)
    app_port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=app_port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{app_port}/login", timeout=1).read()
            break
        except Exception:
            time.sleep(0.1)

    # 2. Seed new browser profile BEFORE launch & force discrete high-performance GPU
    profile_dir = tmp_path / "edge_profile"
    _seed_browser_profile(profile_dir)
    cdp_port = _free_port()
    args = [
        browser_bin,
        "--headless=new",
        "--force_high_performance_gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={cdp_port}",
    ]
    if sys.platform != "win32":
        args.extend(["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
    args.append("about:blank")
    proc = subprocess.Popen(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = None
        for _ in range(50):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1).read())
                page_tabs = [x for x in tabs if x.get("type") == "page" and x.get("webSocketDebuggerUrl")]
                if page_tabs:
                    ws_url = page_tabs[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.15)
        if ws_url is None and os.environ.get("CI"):
            pytest.skip("Headless Chromium CDP unavailable on CI runner")
        assert ws_url is not None, "CDP endpoint did not start"

        async def run_checks():
            errors: list[str] = []
            msg_id = 0

            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ws_url) as ws:
                    async def cdp(method: str, params: dict | None = None) -> dict:
                        nonlocal msg_id
                        msg_id += 1
                        cur_id = msg_id
                        await ws.send_json({"id": cur_id, "method": method, "params": params or {}})
                        while True:
                            raw = await ws.receive_json(timeout=15)
                            if "method" in raw:
                                m = raw["method"]
                                p = raw.get("params") or {}
                                if m == "Runtime.exceptionThrown":
                                    errors.append(f"JS exception: {json.dumps(p)}")
                                elif m == "Log.entryAdded":
                                    entry = p.get("entry") or {}
                                    if entry.get("level") == "error" and "favicon" not in (entry.get("url") or ""):
                                        errors.append(f"Browser error log: {entry.get('text')}")
                                elif m == "Audits.issueAdded":
                                    code = ((p.get("issue") or {}).get("code")) or ""
                                    if "ContentSecurityPolicy" in code:
                                        errors.append(f"CSP issue: {json.dumps(p)}")
                            elif raw.get("id") == cur_id:
                                return raw.get("result") or {}

                    await cdp("Page.enable")
                    await cdp("Runtime.enable")
                    await cdp("Log.enable")

                    # Mobile viewport (375x812)
                    await cdp("Emulation.setDeviceMetricsOverride", {
                        "width": 375, "height": 812, "deviceScaleFactor": 2, "mobile": True,
                    })

                    for route in ("/", "/performance", "/equipment", "/bills", "/settings", "/report"):
                        await cdp("Page.navigate", {"url": f"http://127.0.0.1:{app_port}{route}"})
                        await asyncio.sleep(0.8)
                        eval_res = await cdp("Runtime.evaluate", {
                            "expression": """(() => ({
                                overflow: document.documentElement.scrollWidth - window.innerWidth,
                                dockMinH: Array.from(document.querySelectorAll('.top nav a')).reduce((m, a) => Math.min(m, a.getBoundingClientRect().height), 999),
                                hasToggle: !!document.querySelector('.explain-toggle') && !document.querySelector('.explain-toggle').hidden,
                                title: document.title
                            }))()""",
                            "returnByValue": True,
                        })
                        val = (eval_res.get("result") or {}).get("value") or {}
                        assert val.get("overflow", 99) <= 2, f"Horizontal overflow on mobile {route}: {val}"
                        if route != "/report":
                            assert val.get("dockMinH", 0) >= 43.5, f"Bottom dock < 44px on {route}: {val}"
                        if route in ("/bills", "/settings"):
                            assert val.get("hasToggle") is True, f"Plain/Tech toggle missing on {route}"
                        if route == "/":
                            assert val.get("hasToggle") is True, "Plain/Tech toggle missing on Now"

                    # Desktop viewport (1280x900) + theme cycle check (auto -> dark -> light)
                    await cdp("Emulation.setDeviceMetricsOverride", {
                        "width": 1280, "height": 900, "deviceScaleFactor": 1, "mobile": False,
                    })
                    await cdp("Page.navigate", {"url": f"http://127.0.0.1:{app_port}/"})
                    await asyncio.sleep(0.7)
                    theme_res = await cdp("Runtime.evaluate", {
                        "expression": """(() => {
                            const btn = document.getElementById('theme-btn');
                            if (!btn) return { ok: false, reason: 'missing #theme-btn' };
                            localStorage.removeItem('hvac_theme');
                            if (window.HVACCore && window.HVACCore.setTheme) window.HVACCore.setTheme('auto');
                            const m0 = btn.dataset.themeMode || '';
                            btn.click();
                            const m1 = btn.dataset.themeMode || '';
                            const t1 = document.documentElement.dataset.theme || '';
                            btn.click();
                            const m2 = btn.dataset.themeMode || '';
                            const t2 = document.documentElement.dataset.theme || '';
                            btn.click();
                            const m3 = btn.dataset.themeMode || '';
                            const t3 = document.documentElement.dataset.theme || '';
                            return { ok: true, seq: [m0, m1, m2, m3], domThemes: [t1, t2, t3] };
                        })()""",
                        "returnByValue": True,
                    })
                    tval = (theme_res.get("result") or {}).get("value") or {}
                    assert tval.get("ok") is True, f"Theme button check failed: {tval}"
                    assert tval.get("seq") == ["auto", "dark", "light", "auto"], f"Unexpected theme cycle: {tval}"
                    assert tval.get("domThemes") == ["dark", "light", ""], f"Unexpected documentElement theme attrs: {tval}"

                    # 11" Wall / Kiosk Mode (/?wall=1 at 1194x834)
                    await cdp("Emulation.setDeviceMetricsOverride", {
                        "width": 1194, "height": 834, "deviceScaleFactor": 1, "mobile": False,
                    })
                    await cdp("Page.navigate", {"url": f"http://127.0.0.1:{app_port}/?wall=1"})
                    await asyncio.sleep(0.8)
                    wall_res = await cdp("Runtime.evaluate", {
                        "expression": """(() => {
                            const bar = document.getElementById('wall-bar');
                            const cs = bar ? getComputedStyle(bar) : null;
                            const rect = bar ? bar.getBoundingClientRect() : null;
                            return {
                                wallMode: document.body.classList.contains('wall-mode'),
                                wallBarVisible: !!bar && !bar.hidden && !!cs && cs.display !== 'none' && cs.visibility !== 'hidden' && !!rect && rect.height > 0,
                                overflow: document.documentElement.scrollWidth - window.innerWidth,
                            };
                        })()""",
                        "returnByValue": True,
                    })
                    wval = (wall_res.get("result") or {}).get("value") or {}
                    assert wval.get("wallMode") is True, f"body.wall-mode not active on /?wall=1: {wval}"
                    assert wval.get("wallBarVisible") is True, f"#wall-bar not visible on /?wall=1: {wval}"
                    assert wval.get("overflow", 99) <= 2, f"Horizontal overflow on /?wall=1: {wval}"

            assert not errors, "Browser console / CSP errors:\n" + "\n".join(errors)

        asyncio.run(run_checks())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        srv.should_exit = True
        t.join(timeout=5)
