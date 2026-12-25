"""The "Electric bills" page: read a bill PDF, check and save its numbers, and what they mean for heating.

``POST /api/bills/read`` takes the PDF itself as the request body (so it is only ever held in memory, never written
to disk) and returns what was found and the line each number came from; it stores nothing. ``POST /api/bills`` saves
the numbers the owner checked (``confirmed = 1``): the period and five numbers, nothing else from the bill.
``GET /api/bills`` lists them with overlapping periods, the price in use, the typical year's heating cost and each
bill's kWh beside the heating hours (and, once there has been cooling, the cooling hours) of its period. ``GET /api/bills/rate`` is dollars per hour of heating for the
other pages (null without a price and a power draw), with ``cooling_rate`` beside it when cooling's is known.
"""
from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from hvac import bills, cost
from hvac.analysis.daily import COVERAGE_MIN_PCT
from hvac.web.app import db_session, get_tz, now_utc, register_router, render_page, valid_date

router = APIRouter()

# field -> (lowest, highest) accepted
_NUMBERS = {
    "kwh": (0.0, 1e6), "total": (-1e5, 1e6), "energy_charges": (-1e5, 1e6), "fixed_charges": (-1e5, 1e6),
    "price_per_kwh": (0.001, 5.0),
}
_COLUMNS = ("id", "start_date", "end_date", *_NUMBERS)


def _today(request: Request, conn: sqlite3.Connection) -> date:
    return now_utc(request).tz_convert(get_tz(conn)).date()


def list_bills(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM bill WHERE confirmed = 1 ORDER BY start_date DESC, id DESC")
    return [dict(r) for r in rows.fetchall()]


def overlaps(rows: list[dict]) -> list[list[int]]:
    """Pairs of bills whose periods share a day. The end date is the next period's start, so touching is not overlap."""
    ordered = sorted(rows, key=lambda b: b["id"])
    return [[a["id"], b["id"]] for i, a in enumerate(ordered) for b in ordered[i + 1:]
            if a["start_date"] < b["end_date"] and b["start_date"] < a["end_date"]]


def usage(conn: sqlite3.Connection, rows: list[dict]) -> list[dict]:
    """Each bill's kWh beside the heating hours of its period (start date up to, not including, the end date), counted
    only on days with nearly complete thermostat data. ``cooling_hours`` and ``cooling_hours_per_day`` are added to
    every row when any of the periods had cooling."""
    out, cooling = [], []
    for b in rows:
        minutes, cool = [], []
        for r in conn.execute("SELECT data_json FROM day WHERE date >= ? AND date < ? AND coverage_pct >= ?",
                              (b["start_date"], b["end_date"], COVERAGE_MIN_PCT)):
            try:
                data = json.loads(r[0] or "{}")
                value, cooled = data.get("runtime_heat_min"), data.get("runtime_cool_min")
            except (ValueError, AttributeError):
                value = cooled = None
            if value is not None:
                minutes.append(float(value))
            if cooled is not None:
                cool.append(float(cooled))
        cooling.append(cool)
        days = (date.fromisoformat(b["end_date"]) - date.fromisoformat(b["start_date"])).days
        hours = sum(minutes) / 60 if minutes else None
        out.append({
            "start_date": b["start_date"], "end_date": b["end_date"], "days": days, "kwh": b["kwh"],
            "kwh_per_day": None if b["kwh"] is None or days < 1 else b["kwh"] / days,
            "heating_hours": hours, "data_days": len(minutes),
            "heating_hours_per_day": None if hours is None else hours / len(minutes),
        })
    if any(sum(c) > 0 for c in cooling):
        for row, c in zip(out, cooling):
            row["cooling_hours"] = sum(c) / 60 if c else None
            row["cooling_hours_per_day"] = sum(c) / 60 / len(c) if c else None
    return out


@router.get("/api/bills")
def api_bills(request: Request):
    with db_session(request) as conn:
        today, rows = _today(request, conn), list_bills(conn)
        return {
            "bills": rows, "overlaps": overlaps(rows), "price": cost.price(conn, today), "power": cost.power_draw(conn),
            "cost": cost.typical_year(conn, today), "cooling_cost": cost.cooling_year(conn, today), "usage": usage(conn, rows),
        }


@router.get("/api/bills/rate")
def api_bills_rate(request: Request):
    with db_session(request) as conn:
        today = _today(request, conn)
        cooling = cost.per_cooling_hour(conn, today)
        return {"rate": cost.per_running_hour(conn, today)} | ({"cooling_rate": cooling} if cooling else {})


_PDF_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hvac-pdf")
_PDF_SEM = threading.Semaphore(2)


@router.post("/api/bills/read")
async def api_bills_read(request: Request):
    # a PDF content type cannot be sent cross-site without a preflight, and the body stays in memory
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/pdf":
        raise HTTPException(415, "send the bill as a PDF (application/pdf)")
    data = await request.body()
    if not _PDF_SEM.acquire(blocking=False):
        raise HTTPException(429, "too many bills are being read at once; try again in a moment")

    rel_lock = threading.Lock()
    released = False

    def _release_once() -> None:
        nonlocal released
        with rel_lock:
            if released:
                return
            released = True
        _PDF_SEM.release()

    def _work():
        try:
            return bills.extract(data)
        finally:
            _release_once()

    try:
        fut = _PDF_EXECUTOR.submit(_work)
    except BaseException:
        _release_once()
        raise
    fut.add_done_callback(lambda _f: _release_once())

    try:
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=15.0)
    except asyncio.TimeoutError:
        fut.cancel()
        raise HTTPException(422, f"This PDF took too long to read. {bills.TYPE_THEM}") from None
    except asyncio.CancelledError:
        fut.cancel()
        raise
    except bills.BillError as exc:
        raise HTTPException(422, str(exc)) from None


def _number(payload: dict, key: str) -> float | None:
    value = payload.get(key)
    if value is None or value == "":
        return None
    lo, hi = _NUMBERS[key]
    number = None
    if not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError):
            pass
    if number is None or not math.isfinite(number) or not lo <= number <= hi:
        raise HTTPException(422, f"{key} must be a number between {lo:g} and {hi:g}, or left empty")
    return number


@router.post("/api/bills", status_code=201)
def add_bill(request: Request, payload: dict = Body(...)):
    unknown = sorted(set(payload) - {"start_date", "end_date", *_NUMBERS})
    if unknown:
        raise HTTPException(422, f"unknown field: {', '.join(unknown)}")
    start, end = valid_date(payload.get("start_date")), valid_date(payload.get("end_date"))
    if not 0 < (date.fromisoformat(end) - date.fromisoformat(start)).days <= bills.MAX_PERIOD_DAYS:
        raise HTTPException(422, f"the end date must be after the start date, at most {bills.MAX_PERIOD_DAYS} days later")
    numbers = {k: _number(payload, k) for k in _NUMBERS}
    if all(v is None for v in numbers.values()):
        raise HTTPException(422, "enter at least one number from the bill")
    if numbers["price_per_kwh"] is None and numbers["kwh"] and numbers["energy_charges"]:
        # Match bills.marginal_price(): prorate taxes/fees onto energy_charges when total & fixed_charges are supplied
        energy = float(numbers["energy_charges"])
        fixed = float(numbers.get("fixed_charges") or 0.0)
        total = numbers.get("total")
        tax = max(0.0, float(total) - energy - fixed) if total is not None else 0.0
        if tax > 0 and (energy + fixed) > 0:
            energy += tax * (energy / (energy + fixed))
        price = round(energy / float(numbers["kwh"]), 5)
        if _NUMBERS["price_per_kwh"][0] <= price <= _NUMBERS["price_per_kwh"][1]:
            numbers["price_per_kwh"] = price
    with db_session(request) as conn:
        with conn:
            cur = conn.execute(
                f"INSERT INTO bill(start_date, end_date, {', '.join(_NUMBERS)}, confirmed, added_at) VALUES (?,?,?,?,?,?,?,1,?)",
                (start, end, *numbers.values(), int(now_utc(request).timestamp())))
        rows = list_bills(conn)
    new = cur.lastrowid
    return {"bill": next(b for b in rows if b["id"] == new),
            "overlaps": [a if b == new else b for a, b in overlaps(rows) if new in (a, b)]}


@router.put("/api/bills/{bill_id}")
def update_bill(bill_id: int, request: Request, payload: dict = Body(...)):
    unknown = sorted(set(payload) - {"start_date", "end_date", *_NUMBERS})
    if unknown:
        raise HTTPException(422, f"unknown field: {', '.join(unknown)}")
    start, end = valid_date(payload.get("start_date")), valid_date(payload.get("end_date"))
    if not 0 < (date.fromisoformat(end) - date.fromisoformat(start)).days <= bills.MAX_PERIOD_DAYS:
        raise HTTPException(422, f"the end date must be after the start date, at most {bills.MAX_PERIOD_DAYS} days later")
    numbers = {k: _number(payload, k) for k in _NUMBERS}
    if all(v is None for v in numbers.values()):
        raise HTTPException(422, "enter at least one number from the bill")
    if numbers["price_per_kwh"] is None and numbers["kwh"] and numbers["energy_charges"]:
        energy = float(numbers["energy_charges"])
        fixed = float(numbers.get("fixed_charges") or 0.0)
        total = numbers.get("total")
        tax = max(0.0, float(total) - energy - fixed) if total is not None else 0.0
        if tax > 0 and (energy + fixed) > 0:
            energy += tax * (energy / (energy + fixed))
        price = round(energy / float(numbers["kwh"]), 5)
        if _NUMBERS["price_per_kwh"][0] <= price <= _NUMBERS["price_per_kwh"][1]:
            numbers["price_per_kwh"] = price
    set_cols = ", ".join(f"{k} = ?" for k in _NUMBERS)
    with db_session(request) as conn:
        with conn:
            cur = conn.execute(
                f"UPDATE bill SET start_date = ?, end_date = ?, {set_cols}, confirmed = 1 WHERE id = ?",
                (start, end, *numbers.values(), bill_id),
            )
            if cur.rowcount == 0:
                raise HTTPException(404, "no such bill")
        rows = list_bills(conn)
    return {"bill": next(b for b in rows if b["id"] == bill_id),
            "overlaps": [a if b == bill_id else b for a, b in overlaps(rows) if bill_id in (a, b)]}


@router.delete("/api/bills/{bill_id}")
def delete_bill(bill_id: int, request: Request):
    with db_session(request) as conn, conn:
        if conn.execute("DELETE FROM bill WHERE id = ?", (bill_id,)).rowcount == 0:
            raise HTTPException(404, "no such bill")
    return {"deleted": bill_id}


@router.post("/api/bills/smarthub")
async def api_import_smarthub(request: Request):
    """Import a usage export from your utility portal (e.g. SmartHub CSV) into whole_home power."""
    import asyncio
    from hvac.sources import smarthub

    data = await request.body()
    if not data:
        raise HTTPException(400, "empty CSV upload")
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "CSV exceeds 10 MB limit")
    if b"\x00" in data[:4096]:
        raise HTTPException(422, "CSV appears to be a binary file, not text")

    lock = getattr(request.app.state, "smarthub_lock", None)
    if lock is None:
        lock = request.app.state.smarthub_lock = asyncio.Lock()

    def _work() -> dict:
        text = data.decode("utf-8-sig", errors="replace")
        with db_session(request) as conn:
            return smarthub.import_any_csv(conn, text)

    async with lock:
        try:
            return await run_in_threadpool(_work)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None


@router.get("/bills", include_in_schema=False, name="page_bills")
def page_bills(request: Request):
    return render_page(request, "bills.html", "Electric bills")


register_router(router, ("/bills", "Electric bills"))
