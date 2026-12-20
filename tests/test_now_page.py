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
    html = c.get("/").text
    assert 'id="day-chart"' in html
    assert 'id="nav-status"' in html
    assert 'class="day-range"' in html
    now = c.get("/api/now").json()
    assert now["heat_progress"] is None   # no analysis has run: nothing to count yet
    assert "duty_pct" in now["today"] and "cycles" in now["today"]
    assert now["unlocking"] == [] and now["yesterday_expected"] is None


def test_status_endpoint_and_manual_analysis_run(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    st = c.get("/api/status")
    assert st.status_code == 200
    body = st.json()
    assert {"live", "connected", "ongoing_outage", "silent_s"}.issubset(body.keys())

    missing = c.get("/api/analysis/jobs/no-such-job")
    assert missing.status_code == 404

    r = c.post("/api/analysis/run")
    assert r.status_code in (200, 202)
    job = r.json()
    assert job["job"] and job["status"] in ("running", "done")
    import time
    for _ in range(40):
        if job["status"] != "running":
            break
        time.sleep(0.1)
        job = c.get(f"/api/analysis/jobs/{job['job']}").json()
    assert job["status"] == "done" and job["ok"] is True and "fitted" in job and "total" in job


def test_yesterday_expected_and_unlocking_soon(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("HVAC_DATA", str(tmp_path))
    p = tmp_path / "hvac.sqlite3"
    conn = db.connect(p)
    fixed_now = datetime(2027, 2, 2, 15, 0, tzinfo=timezone.utc)
    now_s = int(fixed_now.timestamp())
    ws, we = now_s - 30 * 86400, now_s
    with conn:
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                "expected", ws, we,
                json.dumps({"values": {}, "intervals": {}}), "{}",
                json.dumps({
                    "ok": True, "n": 30, "refusal": None,
                    "details": {"days": [{"date": "2027-02-01", "actual": 440.0, "expected": 400.0, "flag": None}]},
                }),
                "B", now_s,
            ),
        )
        conn.execute(
            "INSERT INTO model_fit(kind, window_start, window_end, params_json, cov_json, metrics_json, grade, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (
                "rc_heat", ws, we,
                json.dumps({"values": {}, "intervals": {}}), "{}",
                json.dumps({"ok": False, "n": 7, "refusal": "waiting for indoor temp"}),
                "insufficient", now_s,
            ),
        )
    conn.close()
    c = TestClient(webapp.create_app(now=lambda: fixed_now), raise_server_exceptions=False)
    now = c.get("/api/now").json()
    assert now["yesterday_expected"] == {
        "date": "2027-02-01", "actual_min": 440.0, "expected_min": 400.0, "diff_pct": 10.0, "flag": None,
    }
    assert any(u["kind"] == "rc_heat" and u["have"] == 7 and u["need"] == 10 for u in now["unlocking"])


def test_browsers_check_for_new_page_files(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    assert c.get("/static/app.css").headers["cache-control"] == "no-cache"
