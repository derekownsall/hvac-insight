"""Background jobs for the slow pages (compare, what-if): 202 + poll, one worker, reuse of an identical request."""
import threading
import time

import pytest

from hvac.web import jobs


def poll(client, post_url, body, *, timeout=120.0):
    """POST to ``post_url`` and poll its job until it is done; the final (status code, JSON)."""
    r = client.post(post_url, json=body)
    if r.status_code != 202:
        return r.status_code, r.json()
    job = r.json()["job"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        g = client.get(f"{post_url}/jobs/{job}")
        if g.status_code != 202:
            return g.status_code, g.json()
        time.sleep(0.05)
    raise AssertionError(f"job {job} still running after {timeout} s")


def wait(job, timeout=10.0):
    deadline = time.monotonic() + timeout
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    return job


def test_jobs_run_one_at_a_time_and_reuse_an_identical_request():
    q = jobs.Jobs()
    gate, running, peak = threading.Event(), [], []

    def slow(tag):
        def body():
            running.append(tag)
            peak.append(len(running))
            gate.wait(5)
            running.remove(tag)
            return {"tag": tag}
        return body

    a = q.submit(("k", 1), slow("a"))
    b = q.submit(("k", 2), slow("b"))
    assert q.submit(("k", 1), slow("again")) is a              # same key while running: the same job
    assert a.status == b.status == "running" and a.id != b.id
    gate.set()
    assert wait(a).status == "done" and wait(b).status == "done"
    assert max(peak) == 1                                       # one worker: never two at once
    assert q.submit(("k", 1), slow("later")) is a               # done and fresh: still the same job
    assert jobs.job_payload(a) == (200, {"tag": "a", **a.info()})
    q.shutdown()


def test_a_stale_result_is_computed_again_and_a_failure_is_readable():
    now = [1000.0]
    q = jobs.Jobs(fresh_s=60, clock=lambda: now[0])
    a = wait(q.submit(("k",), lambda: {"n": 1}))
    now[0] += 61
    b = wait(q.submit(("k",), lambda: {"n": 2}))
    assert b is not a and b.result == {"n": 2}

    def boom():
        raise RuntimeError("no luck")
    f = wait(q.submit(("bad",), boom))
    status, body = jobs.job_payload(f)
    assert status == 200 and f.status == "failed" and body["ok"] is False and body["message"] == "internal error; see the log"
    assert "no luck" not in str(body)
    assert wait(q.submit(("bad",), lambda: {"n": 3})) is not f  # a failed job is never reused
    q.shutdown()


def test_only_the_newest_jobs_are_kept():
    q = jobs.Jobs(max_jobs=3)
    made = [wait(q.submit((i,), lambda i=i: {"i": i})) for i in range(5)]
    assert q.get(made[0].id) is None and q.get(made[-1].id) is made[-1]
    q.shutdown()


@pytest.fixture
def client(tmp_path):
    from test_web_core import FakeCollector, make_client
    return make_client(tmp_path / "empty.sqlite3", FakeCollector())


def test_an_unknown_job_says_to_run_it_again(client):
    for url in ("/api/compare/jobs/nope", "/api/whatif/jobs/nope"):
        r = client.get(url)
        assert r.status_code == 404 and "run it again" in r.json()["detail"]


def test_compare_post_returns_a_job_and_an_identical_post_reuses_it(client):
    body = {"before_start": "2027-01-01", "before_end": "2027-01-31", "after_start": "2027-02-02", "after_end": "2027-03-01"}
    first = client.post("/api/compare", json=body)
    assert first.status_code in (200, 202) and first.json()["job"]
    status, j = poll(client, "/api/compare", body)
    assert status == 200 and j["status"] == "done" and j["ok"] is False and j["message"].startswith("not enough data yet")
    again = client.post("/api/compare", json=body)            # same request, same data: the finished job, at once
    assert again.status_code == 200 and again.json()["job"] == first.json()["job"] and again.json()["status"] == "done"
    # a compare job id is not a what-if job
    assert client.get(f"/api/whatif/jobs/{first.json()['job']}").status_code == 404


def test_a_failing_job_is_reported_readably(client, monkeypatch):
    from hvac.analysis import compare

    def boom(*a, **k):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(compare, "compare", boom)
    status, j = poll(client, "/api/compare", {"before_start": "2026-01-01", "before_end": "2026-01-31", "after_start": "2026-02-02", "after_end": "2026-03-01"})
    assert status == 200 and j["status"] == "failed" and j["message"] == "internal error; see the log" and "secret" not in str(j)


def test_data_version_moves_with_new_days(conn):
    v0 = jobs.data_version(conn)
    with conn:
        conn.execute("INSERT INTO day(date, data_json, coverage_pct) VALUES ('2027-01-01', '{}', 100)")
    assert jobs.data_version(conn) != v0


def test_compare_date_validation_and_queue_full_returns_429(client, monkeypatch):
    # Inverted date range and >365-day span are rejected with 422
    r_inv = client.post("/api/compare", json={
        "before_start": "2027-01-31", "before_end": "2027-01-01",
        "after_start": "2027-02-01", "after_end": "2027-02-28",
    })
    assert r_inv.status_code == 422

    r_long = client.post("/api/compare", json={
        "before_start": "2025-01-01", "before_end": "2026-03-01",
        "after_start": "2026-03-02", "after_end": "2026-04-01",
    })
    assert r_long.status_code == 422 and "365" in r_long.json()["detail"]

    def full(*a, **kw):
        raise jobs.QueueFullError("queue full")

    monkeypatch.setattr(jobs.Jobs, "submit", full)
    r_cmp = client.post("/api/compare", json={
        "before_start": "2027-01-01", "before_end": "2027-01-31",
        "after_start": "2027-02-01", "after_end": "2027-02-28",
    })
    assert r_cmp.status_code == 429 and "too many background runs queued" in r_cmp.json()["detail"]

    r_wi = client.post("/api/whatif", json={"preset": "attic_insulation"})
    assert r_wi.status_code == 429 and "too many background runs queued" in r_wi.json()["detail"]
