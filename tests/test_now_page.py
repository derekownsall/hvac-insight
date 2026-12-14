"""The Now page's day chart needs run periods that are current during the day; the menu is grouped."""
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from hvac import db, runner
from hvac.analysis import cycles
from hvac.web import app as webapp

T0 = datetime(2027, 2, 1, 1, 0, tzinfo=timezone.utc)


def add_samples(conn, statuses):
    """One sample a minute from T0 with the given equipment statuses."""
    with conn:
        for i, status in enumerate(statuses):
            conn.execute(
                "INSERT INTO sample(ts, indoor_temp, indoor_rh, mode, heat_sp, cool_sp, equipment_status, status_changed_ts)"
                " VALUES (?,?,?,?,?,?,?,NULL)",
                (int((T0 + timedelta(minutes=i)).timestamp()), 68.0, 40.0, 1, 68.0, 75.0, status),
            )


def test_a_run_that_has_ended_is_no_longer_shown_as_running(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    add_samples(conn, [0] * 5 + [1] * 5)
    cycles.refresh_recent_cycles(conn, T0 + timedelta(minutes=10))
    assert [r[0] for r in conn.execute("SELECT end_ts FROM cycle")] == [None]   # still running

    with conn:
        conn.execute("DELETE FROM sample")
    add_samples(conn, [0] * 5 + [1] * 5 + [0] * 10 + [1] * 4 + [0] * 6)
    cycles.refresh_recent_cycles(conn, T0 + timedelta(minutes=30))
    ends = [r[0] for r in conn.execute("SELECT end_ts FROM cycle ORDER BY start_ts")]
    assert len(ends) == 2 and None not in ends
    conn.close()


def test_refreshing_with_no_readings_does_nothing(tmp_path):
    conn = db.connect(tmp_path / "hvac.sqlite3")
    cycles.refresh_recent_cycles(conn, T0)
    assert conn.execute("SELECT COUNT(*) FROM cycle").fetchone()[0] == 0
    conn.close()


def test_the_runner_keeps_run_periods_current():
    assert "cycles" in runner._builtin_jobs()


def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    db.connect(tmp_path / "hvac.sqlite3").close()
    return TestClient(webapp.create_app(), raise_server_exceptions=False)


def test_every_page_is_reachable_from_the_grouped_menu(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    pages = webapp.registered_pages()
    groups = webapp.nav_groups("/")
    assert [g["label"] for g in groups] == ["Now", "History", "House", "Equipment", "Setup"]
    grouped = [href for g in groups for href, _ in g["pages"]]
    assert sorted(grouped) == sorted(p for p, _ in pages)
    for path, label in pages:
        html = c.get(path).text
        assert f'href="{path}" aria-current="page"' in html, path
        assert sum(g["active"] for g in webapp.nav_groups(path)) == 1, path


def test_the_now_page_has_the_day_chart_and_says_how_far_along_it_is(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert 'id="day-chart"' in c.get("/").text
    now = c.get("/api/now").json()
    assert now["heat_progress"] is None   # no analysis has run: nothing to count yet


def test_browsers_check_for_new_page_files(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert c.get("/static/app.css").headers["cache-control"] == "no-cache"
