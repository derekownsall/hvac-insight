import os
from pathlib import Path

import pytest

from hvac import db
from hvac.web import auth

# TestClient calls itself "testserver"; the dashboard answers only to names it knows
os.environ["HVAC_ALLOWED_HOSTS"] = "testserver"


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "test.sqlite3")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def _close_opened_connections(monkeypatch):
    """Close every database a test opens through db.connect, so none is left to the garbage collector."""
    real_connect = db.connect
    opened = []

    def tracked(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(db, "connect", tracked)
    yield
    for connection in opened:
        try:
            connection.close()
        except Exception:
            pass


@pytest.fixture(autouse=True)
def _ignore_the_owners_password(monkeypatch):
    """A test that names no data folder must not pick up the password set for the real one."""
    real_path = auth._path
    monkeypatch.setattr(auth, "_path", lambda: real_path() if os.environ.get("HVAC_DATA")
                        else Path("no-such-folder") / auth.FILE_NAME)


@pytest.fixture(autouse=True)
def _reset_module_caches():
    """Clear in-process module caches before and after every test so temp DBs never leak state."""
    from hvac import alerts, systems
    from hvac.web import api_core, api_rail

    def _clear():
        with api_core._NOW_CACHE_LOCK:
            api_core._BUILD_NOW_CACHE.clear()
            api_core._YESTERDAY_CACHE.clear()
        with api_rail._RAIL_CACHE_LOCK:
            api_rail._RAIL_CACHE.clear()
        systems._SYNC_CACHE.clear()
        auth._invalidate_cache()
        alerts._warned_no_topic = False

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True, scope="module")
def _stub_slow_thermal_fits(request):
    """The grey-box fits (rc_heat / rc_cool) take minutes on 30-day windows; every module that runs the whole
    engine over long synthetic histories (some in module-scoped fixtures) gets a quick refusal instead.
    tests/test_rc_model.py runs the real ones."""
    if request.module.__name__.endswith("test_rc_model"):
        yield
        return
    from hvac.analysis import engine
    from hvac.analysis.stats import AnalysisResult

    patch = pytest.MonkeyPatch()
    for kind in ("rc_heat", "rc_cool"):
        patch.setitem(engine.ANALYSES, kind, lambda inp, kind=kind: AnalysisResult.refuse(kind, "thermal model not run in this test"))
    yield
    patch.undo()
