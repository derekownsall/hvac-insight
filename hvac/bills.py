"""Read an electric bill PDF on this PC: billing period, kWh, total, usage and fixed charges, price per kWh.

``extract(data)`` returns ``{"fields": {name: {"value", "lines"}}, "notes": [...]}``. Nothing is sent anywhere and
nothing is written to disk. Bills differ a great deal, so the rule is **never guess**: a value is returned only when
the bill states it in a recognised way, two different candidates of the same rank give none, and every value comes
with the line it was read from so the owner can check it. Only the part of a line holding the value is returned
(never other columns), with long numbers hidden, so names, addresses and account numbers do not leave this module.

The price rule. The price per kWh is the *marginal* price, what one kWh more or less changes the bill by:

    price = (usage charges + taxes x usage / (usage + fixed charges)) / kWh

* usage charges: every line billed per kWh or for energy (energy, supply or generation, transmission, distribution
  or delivery, fuel and power-cost adjustments, per-kWh riders and surcharges, credits of those);
* fixed charges: customer, basic service, facility, meter and other per-month charges, which do not change with use;
* taxes and franchise fees are shared between the two in proportion.

Demand (kW) charges, deposits, late fees, payments and earlier balances are in neither. When the usage, fixed and tax
lines found do not add up to the bill's own total for the period (more than 2% off), no price is given.
"""
from __future__ import annotations

import io
import re
import zlib
from dataclasses import dataclass
from datetime import date

from pypdf import PdfReader
from pypdf.errors import DependencyError

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PAGES = 20
MAX_PAGE_CONTENT = 5 * 1024 * 1024    # one page's drawing instructions, unpacked
MAX_TEXT = 200_000                    # characters of text looked at
MAX_LINE = 600                        # ... and of one line (bounds the matching work)
MIN_TEXT = 20                         # less than this and the pages are pictures
MAX_PERIOD_DAYS = 120
PRICE_RANGE = (0.02, 1.50)            # dollars per kWh outside this is a misreading
FIELDS = ("start_date", "end_date", "kwh", "total", "energy_charges", "fixed_charges", "price_per_kwh")
_LABELS = {"start_date": "the start date", "end_date": "the end date", "kwh": "the kWh used", "total": "the total",
           "energy_charges": "the usage charges", "fixed_charges": "the fixed charges", "price_per_kwh": "the price per kWh"}
TYPE_THEM = "Type the numbers from the bill into the boxes instead."


class BillError(Exception):
    """This PDF cannot be read; the message says why in plain words (shown to the owner as is)."""


# ---- the PDF's text --------------------------------------------------------------------------------------------------
def _guard_run_length(data: bytes, budget: int) -> bytes:
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        length = data[i]
        i += 1
        if length == 128:
            break
        if length < 128:
            count = length + 1
            if len(out) + count >= budget:
                raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
            out.extend(data[i:i + count])
            i += count
        else:
            count = 257 - length
            if i >= n:
                break
            if len(out) + count >= budget:
                raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
            out.extend(bytes([data[i]]) * count)
            i += 1
    return bytes(out)


def _guard_page_streams(page) -> None:
    """Reject oversized or decompression-bomb PDF content streams across all filters before ``get_data()`` allocates full buffers."""
    from pypdf import filters as pdf_filters

    raw_contents = page.get("/Contents") if hasattr(page, "get") else None
    if hasattr(raw_contents, "get_object"):
        raw_contents = raw_contents.get_object()
    if raw_contents is None:
        return
    if isinstance(raw_contents, list):
        if len(raw_contents) > 128:
            raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
        streams = [s.get_object() if hasattr(s, "get_object") else s for s in raw_contents]
    else:
        streams = [raw_contents]
    total_raw = 0
    total_unpacked = 0
    for st in streams:
        if hasattr(st, "get"):
            declared = st.get("/Length")
            if hasattr(declared, "get_object"):
                declared = declared.get_object()
            if isinstance(declared, (int, float)) and int(declared) > MAX_PAGE_CONTENT:
                raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
        raw_data = getattr(st, "_data", None)
        if not isinstance(raw_data, (bytes, bytearray)):
            continue
        total_raw += len(raw_data)
        if total_raw > MAX_PAGE_CONTENT:
            raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
        flt = st.get("/Filter") if hasattr(st, "get") else None
        if hasattr(flt, "get_object"):
            flt = flt.get_object()
        if isinstance(flt, list):
            filters = [str(f.get_object() if hasattr(f, "get_object") else f) for f in flt]
        elif flt is not None:
            filters = [str(flt)]
        else:
            filters = []
        if len(filters) > 4:
            raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
        if not filters:
            continue
        cur = bytes(raw_data)
        for fname in filters:
            budget = max(1, MAX_PAGE_CONTENT + 1 - total_unpacked)
            if fname in ("/FlateDecode", "/Fl"):
                try:
                    dec = zlib.decompressobj()
                    out = dec.decompress(cur, budget)
                except zlib.error:
                    raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
                if len(out) >= budget or dec.unconsumed_tail:
                    raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
                cur = out
            elif fname in ("/LZWDecode", "/LZW"):
                codec = getattr(pdf_filters, "_LzwCodec", None)
                if codec is None:
                    raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
                try:
                    out = codec(max_output_length=budget).decode(cur)
                except Exception as exc:
                    name = type(exc).__name__.lower()
                    if "limit" in name or "max" in str(exc).lower() or "size" in str(exc).lower():
                        raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}") from None
                    raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
                if len(out) >= budget:
                    raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
                cur = out
            elif fname in ("/ASCIIHexDecode", "/AHx"):
                try:
                    cur = pdf_filters.ASCIIHexDecode.decode(cur)
                except Exception:
                    raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
            elif fname in ("/ASCII85Decode", "/A85"):
                try:
                    cur = pdf_filters.ASCII85Decode.decode(cur)
                except Exception:
                    raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
            elif fname in ("/RunLengthDecode", "/RL"):
                cur = _guard_run_length(cur, budget)
            else:
                raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
            if len(cur) >= budget:
                raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
        total_unpacked += len(cur)
        if total_unpacked > MAX_PAGE_CONTENT:
            raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")


def _page_text(page) -> str:
    _guard_page_streams(page)
    content = page.get_contents()
    if content is None:
        return ""
    try:
        unpacked = content.get_data()
    except BillError:
        raise
    except Exception:
        raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
    if len(unpacked) > MAX_PAGE_CONTENT:
        raise BillError(f"A page of this PDF is too complex to read. {TYPE_THEM}")
    try:
        return page.extract_text(extraction_mode="layout") or ""  # keeps columns where the bill draws them
    except Exception:
        return page.extract_text() or ""


def read_pdf_text(data: bytes) -> str:
    """The text layer of a PDF. ``BillError`` when there is none to read."""
    if not data:
        raise BillError("The file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise BillError(f"The file is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB. Download the bill itself from "
                        "the utility's website rather than a scan of it.")
    if b"%PDF-" not in data[:1024]:
        raise BillError(f"This file is not a PDF. {TYPE_THEM}")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):   # many bills carry only an "owner" password
            raise BillError(f"This PDF needs a password to open. Save an unprotected copy, or: {TYPE_THEM}")
        if len(reader.pages) > MAX_PAGES:
            raise BillError(f"This PDF has more than {MAX_PAGES} pages, which is not a single bill. {TYPE_THEM}")
        parts, size = [], 0
        for page in reader.pages:
            parts.append(_page_text(page))
            size += len(parts[-1])
            if size > MAX_TEXT:
                break
    except BillError:
        raise
    except DependencyError:
        raise BillError(f"This PDF is encrypted in a way this app cannot open. {TYPE_THEM}") from None
    except Exception:
        raise BillError(f"This PDF could not be read; it may be damaged. {TYPE_THEM}") from None
    text = "\n".join(parts)[:MAX_TEXT]
    if len("".join(text.split())) < MIN_TEXT:
        raise BillError(f"This PDF has no text, only pictures (a scan or a photo), so nothing can be read from it. {TYPE_THEM}")
    return text


# ---- lines and columns -------------------------------------------------------------------------------------------------
@dataclass
class Row:
    """One logical line: the cells of one column group (text, start column), with its line number and section."""
    cells: list[tuple[str, int]]
    line: int
    section: str | None = None

    @property
    def text(self) -> str:
        return "  ".join(c for c, _ in self.cells)

    def span(self, start: int, end: int) -> str:
        """The cells that hold characters ``start`` to ``end`` of ``text``: what may be shown to the owner."""
        out, at = [], 0
        for cell, _ in self.cells:
            if at < end and at + len(cell) > start:
                out.append(cell)
            at += len(cell) + 2
        return _redact("  ".join(out))


_UNIT_WORD = re.compile(r"^(per|kwh|kw|cr|x|days?|due|therms?)\b", re.I)
_HAS_AMOUNT = re.compile(r"\.\d{2}(?!\d)|\d\s*kwh\b", re.I)
_OTHER_HEADER = re.compile(r"^(natural\s+gas|gas|water|sewer|trash|refuse|sanitation|stormwater|garbage)"
                           r"(\s*&\s*\w+)?(\s+(service|services|charges|usage|detail|details|summary))?\s*:?$", re.I)
_ELECTRIC_HEADER = re.compile(r"^(residential\s+)?electric(ity|al)?(\s+(service|services|charges|usage|detail|details|summary))?\s*:?$", re.I)


def _rows(text: str) -> list[list[Row]]:
    """The text as lines, each split into its column groups: a new group starts at a label that follows an amount."""
    out, section = [], None
    for number, raw in enumerate(text.replace("\xa0", " ").splitlines()):
        cells = [(m.group(), m.start()) for m in re.finditer(r"\S+(?: {1,2}\S+)*", raw.replace("\t", "   ").strip()[:MAX_LINE])]
        if not cells:
            continue
        groups: list[list[tuple[str, int]]] = [[cells[0]]]
        for cell in cells[1:]:
            have = "  ".join(c for c, _ in groups[-1])
            if _HAS_AMOUNT.search(have) and cell[0][:1].isalpha() and not _UNIT_WORD.match(cell[0]):
                groups.append([cell])
            else:
                groups[-1].append(cell)
        whole = " ".join(c for c, _ in cells)
        if _OTHER_HEADER.match(whole):
            section = "other"
        elif _ELECTRIC_HEADER.match(whole):
            section = "electric"
        out.append([Row(g, number, section) for g in groups])
    return out


_DATE_LIKE = re.compile(r"^\d{1,2}-\d{1,2}-\d{2,4}$|^\d{4}-\d{2}-\d{2}$")
_ID_LABEL = re.compile(r"\b(account|acct|customer|meter|invoice|service\s+id|premise)(\s*(number|no\.?|num|#|id))?\s*[:#]?\s*"
                       r"[A-Z0-9*-]*\d[A-Z0-9*-]*", re.I)
_LONG_NUMBER = re.compile(r"\d{7,}|\b\d+(?:-\d+){2,}\b")
_EMAIL_BILL = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def _redact(text: str) -> str:
    text = _ID_LABEL.sub(lambda m: f"{m.group(1)} …", text)
    text = _EMAIL_BILL.sub("…", text)
    return _LONG_NUMBER.sub(lambda m: m.group() if _DATE_LIKE.match(m.group()) else "…", text)


# ---- amounts -------------------------------------------------------------------------------------------------------------
_MONEY = re.compile(r"(?<![\w.,/])(?P<paren>\()?(?P<neg1>-(?=[$\d]))?(?:\$\s?)?(?P<neg2>-(?=\d))?"
                    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d{2})(?!\d|\.\d)(?P<cr>\s?CR\b|-(?![\w$]))?\)?")
_NOT_MONEY_AFTER = re.compile(r"^\s*(%|¢|per\b|/\s*(kwh|day|month)|kwh\b|kw\b|therms?\b|cents?\b)", re.I)
_RATE_BEFORE = re.compile(r"(@|×|\bx|\bat)\s*$", re.I)


def _money(text: str, start: int = 0) -> list[tuple[float, int, int]]:
    """(value, start, end) of the dollar amounts in ``text``; rates, percentages and quantities are not amounts."""
    out = []
    for m in _MONEY.finditer(text, start):
        if _NOT_MONEY_AFTER.match(text[m.end():]) or _RATE_BEFORE.search(text[:m.start()]):
            continue
        value = float(m.group("num").replace(",", "") + m.group("frac"))
        negative = m.group("neg1") or m.group("neg2") or m.group("cr") or (m.group("paren") and m.group().endswith(")"))
        out.append((-value if negative else value, m.start(), m.end()))
    return out


def _below(rows: list[list[Row]], index: int, column: int, pattern: re.Pattern) -> tuple[re.Match, str] | None:
    """A value printed under its heading: a whole cell matching ``pattern`` in the next two lines, in the same column."""
    for following in rows[index + 1:index + 3]:
        for row in following:
            for cell, at in row.cells:
                m = pattern.match(cell)
                if m and abs(at - column) <= 15:
                    return m, cell
    return None


# ---- choosing among candidates ----------------------------------------------------------------------------------------------
def _field(value=None, lines=()) -> dict:
    return {"value": value, "lines": list(dict.fromkeys(lines))}


def _best(candidates: list[tuple[int, object, str]], what: str, notes: list[str]) -> dict:
    """``candidates`` are (rank, value, line): the value of the best (lowest) rank, if that rank agrees on one."""
    if not candidates:
        return _field()
    top = min(c[0] for c in candidates)
    hits = [c for c in candidates if c[0] == top]
    if len({c[1] for c in hits}) > 1:
        notes.append(f"The bill shows more than one {what}, so none was picked.")
        return _field()
    return _field(hits[0][1], [c[2] for c in hits])


# ---- the billing period ----------------------------------------------------------------------------------------------------------
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_DATE = (r"(?<![\w/])(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/(?:\d{4}|\d{2}))?|\d{1,2}-\d{1,2}-(?:\d{4}|\d{2})"
         rf"|{_MONTH}\.?\s*\d{{1,2}}(?:st|nd|rd|th)?(?!\d)(?:\s*,\s*\d{{4}}|\s+\d{{4}}|\s*,?\s*'\d{{2}})?"
         rf"|\d{{1,2}}[\s-]{_MONTH}[\s-]\d{{4}})(?![\w/])")
_RANGE = re.compile(rf"(?P<a>{_DATE})\s*(?:-|–|—|\bto\b|\bthrough\b|\bthru\b)\s*(?P<b>{_DATE})", re.I)
_PAIR = re.compile(rf"(?P<a>{_DATE})\s+(?P<b>{_DATE})", re.I)
_PERIOD_WORDS = re.compile(r"(service|billing|bill|usage)\s*(period|from|dates?)|period\s+of\s+service|meter\s+read(ing)?\s*"
                           r"(dates?|period)|read(ing)?\s+(period|dates?)|\bfrom\b.*\bto\b", re.I)
_NOT_PERIOD = re.compile(r"\bdue\b|payment|statement date|bill date|year ago|last year|previous (period|bill|month)|"
                         r"compar|next read|outage|program|effective", re.I)
_START = re.compile(rf"(?:service\s+(?:from|start)(?:\s+date)?|start\s+date|from\s+date|billing\s+start(?:\s+date)?|"
                    rf"(?:previous|prior)\s+(?:meter\s+)?read(?:ing)?\s+date)\s*:?\s*(?P<a>{_DATE})", re.I)
_END = re.compile(rf"(?:service\s+(?:to|end)(?:\s+date)?|end\s+date|to\s+date|billing\s+end(?:\s+date)?|"
                  rf"(?:current|present|this)\s+(?:meter\s+)?read(?:ing)?\s+date)\s*:?\s*(?P<a>{_DATE})", re.I)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")

# ---- bills written the European way: not read, because a wrong number is worse than none -----------------------------
_COMMA_AMOUNT = re.compile(r"(?<![\w.,/])(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}(?![\d.,])")
_NUMERIC_DATE = re.compile(r"(?<![\w/.-])(\d{1,2})(?:/(\d{1,2})/(?:\d{4}|\d{2})|\.(\d{1,2})\.\d{4}|-(\d{1,2})-\d{4})(?![\w/])")
_NUMERIC_DAY_MONTH = re.compile(r"\d{1,2}[/-]\d{1,2}(?!\d)")


def _decimal_commas(text: str) -> bool:
    """More amounts written 1.234,56 (or 14,00) than 1,234.56."""
    return len(_COMMA_AMOUNT.findall(text)) > sum(1 for _ in _MONEY.finditer(text))


def _maybe_day_first(text: str) -> bool:
    """Pounds or euros, or a date that only works as day/month."""
    if re.search(r"£|€|\b(GBP|EUR)\b", text):
        return True
    for m in _NUMERIC_DATE.finditer(text):
        first, second = int(m[1]), int(m[2] or m[3] or m[4])
        if 12 < first <= 31 and second <= 12:
            return True
    return False


def _parts(text: str) -> tuple[int | None, int, int] | None:
    """(year or None, month, day) of a matched date; US month/day order for numbers."""
    t = text.lower()
    if m := re.match(r"(\d{4})-(\d{2})-(\d{2})$", t):
        return int(m[1]), int(m[2]), int(m[3])
    if m := re.match(r"(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}|\d{2}))?$", t):
        year, month, day = m[3], int(m[1]), int(m[2])
    elif m := re.match(r"(\d{1,2})[\s-]([a-z]+)[\s-](\d{4})$", t):
        year, month, day = m[3], _MONTHS.index(m[2][:3]) + 1, int(m[1])
    else:
        m = re.match(r"([a-z]+)\.?\s*(\d{1,2})(?:st|nd|rd|th)?[\s,']*(\d{4}|\d{2})?$", t)
        if not m or m[1][:3] not in _MONTHS:
            return None
        year, month, day = m[3], _MONTHS.index(m[1][:3]) + 1, int(m[2])
    if year is not None:
        year = int(year) + (2000 if len(year) == 2 else 0)
    return year, month, day


def _period_of(a: str, b: str) -> tuple[str, str] | None:
    """ISO start and end, or None. A year written on one side only dates the other; no year at all is not guessed."""
    pa, pb = _parts(a), _parts(b)
    if pa is None or pb is None or (pa[0] is None and pb[0] is None):
        return None
    ya, yb = pa[0], pb[0]
    if ya is None:
        ya = yb - 1 if pa[1:] > pb[1:] else yb
    if yb is None:
        yb = ya + 1 if pb[1:] < pa[1:] else ya
    try:
        start, end = date(ya, pa[1], pa[2]), date(yb, pb[1], pb[2])
    except ValueError:
        return None
    if not 0 < (end - start).days <= MAX_PERIOD_DAYS:
        return None
    return start.isoformat(), end.isoformat()


def _period(rows: list[list[Row]], notes: list[str], day_first: bool = False) -> tuple[dict, dict]:
    skipped = False

    def unreadable(*dates: str) -> bool:
        nonlocal skipped
        numeric = day_first and any(_NUMERIC_DAY_MONTH.match(d) for d in dates)
        skipped = skipped or numeric
        return numeric

    found: list[tuple[int, tuple[str, str], str]] = []
    starts, ends = [], []
    recent: list[tuple[int, str]] = []   # lines that say a period follows
    for line in rows:
        for row in line:
            if row.section == "other":
                continue
            text = row.text
            heading = _PERIOD_WORDS.search(text)
            if _NOT_PERIOD.search(text) and not heading:
                continue
            headed = any(0 < row.line - n <= 3 for n, _ in recent)
            ranges = list(_RANGE.finditer(text)) or (list(_PAIR.finditer(text)) if heading or headed else [])
            for m in ranges:
                pair = None if unreadable(m["a"], m["b"]) else _period_of(m["a"], m["b"])
                if pair and (heading or headed):
                    at = heading.start() if heading and heading.start() < m.start() else m.start()
                    found.append((1 if heading else 2, pair, row.span(at, m.end())))
            if m := _START.search(text):
                starts.append((m["a"], row.span(m.start(), m.end())))
            if m := _END.search(text):
                ends.append((m["a"], row.span(m.start(), m.end())))
            if heading:
                recent.append((row.line, text))
    if not found:
        for a, line_a in starts:
            for b, line_b in ends:
                if not unreadable(a, b) and (pair := _period_of(a, b)):
                    found.append((3, pair, f"{line_a}\n{line_b}"))
    if skipped:
        notes.append("This bill may write dates as day/month, so the billing period was not read from numbers such as "
                     "03/11/2026. Type the two dates from the bill.")
    best = _best([(rank, pair, line) for rank, pair, line in found], "billing period", notes)
    if best["value"] is None:
        return _field(), _field()
    start, end = best["value"]
    lines = [part for line in best["lines"] for part in line.split("\n")]
    return _field(start, lines[:1]), _field(end, lines[-1:])


# ---- kWh ----------------------------------------------------------------------------------------------------------------------------
_NUM = r"(?<![\w.,$/-])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
_NOT_USAGE = re.compile(r"average|\bavg\b|daily|per\s+day|/\s*day|last\s+(year|month)|previous|prior|year\s+ago|history|"
                        r"same\s+(month|period)|compar|forecast|projected|goal|allowance|baseline|annual|12[\s-]?month|neighbou?r|"
                        r"similar|\brate\b|@|¢|\bfirst\b|\bnext\b|\bover\b|\btier|\bblock\b|(on|off|mid)[\s-]?peak|delivered|received|"
                        r"generated|export|reading|multiplier|credit", re.I)
_AFTER = r"(?![\d,]|\.\d|\s*days?\b|\s*(?:kw\b|%|/))"
_USAGE_TOTAL = re.compile(rf"total\s+(?:kwh(?:\s+(?:used|usage|billed|consumed))?|(?:electric(?:ity)?\s+)?(?:usage|energy(?:\s+used)?|"
                          rf"consumption|use|used))(?:\s*\(kwh\))?\s*[:=]?\s*{_NUM}{_AFTER}", re.I)
_USAGE_LABEL = re.compile(rf"(?:kwh\s+(?:used|usage|consumed|billed)|billed\s+(?:kwh|usage)|(?:electricity|energy|power)\s+used|"
                          rf"usage\s*\(kwh\)|you\s+used|\busage\b|\bused\b)(?:\s*\(kwh\))?\s*[:=]?\s*{_NUM}{_AFTER}", re.I)
_USAGE_AFTER = re.compile(rf"{_NUM}\s*kwh\s+(?:used|billed|consumed)\b", re.I)
_BARE = re.compile(rf"{_NUM}\s*kwh\b", re.I)
_KWH_HEADING = re.compile(r"^(total\s+)?(kwh(\s+(used|usage|billed))?|(usage|used)\s*\(kwh\))\s*:?$", re.I)
_PLAIN_NUMBER = re.compile(r"^(\d{1,3}(?:,\d{3})+|\d{1,6})(\.\d+)?(\s*kwh)?$", re.I)


def _number(m: re.Match) -> float:
    return float(m[1].replace(",", "") + (m[2] or ""))


def _meter_difference(rows: list[list[Row]], notes: list[str]) -> list[tuple[int, float, str]]:
    """Usage from a meter table: on one row, a present reading minus a previous one equals a third number."""
    out = []
    for i, line in enumerate(rows):
        context = " ".join(r.text for earlier in rows[max(0, i - 3):i + 1] for r in earlier).lower()
        if not ("read" in context and "kwh" in context):
            continue
        for row in line:
            if _MONEY.search(row.text) or row.section == "other":
                continue
            text = re.sub(_DATE, " ", row.text, flags=re.I)
            numbers = [float(n.replace(",", "")) for n in re.findall(r"(?<![\w.,-])(\d{1,3}(?:,\d{3})+|\d{1,6})(?![\w.,-])", text)]
            if len(numbers) > 12:       # not a meter line
                continue
            hits = {c for a in numbers for b in numbers for c in numbers if c >= 10 and b > a and b - a == c}
            if len(hits) == 1:
                used = hits.pop()
                shown = f"Meter table: present reading minus previous reading = {used:g} kWh"
                out.append((3, used, shown))
    if len({v for _, v, _ in out}) > 1:
        notes.append("The bill has more than one meter; add their kWh from the bill.")
    return out


def _kwh(rows: list[list[Row]], notes: list[str]) -> dict:
    found: list[tuple[int, float, str]] = []
    for i, line in enumerate(rows):
        for row in line:
            if row.section == "other":
                continue
            for cell, at in row.cells:
                if _KWH_HEADING.match(cell) and (below := _below(rows, i, at, _PLAIN_NUMBER)):
                    found.append((2, _number(below[0]), f"{cell}  {below[1]}"))
            text = row.text
            if "kwh" not in text.lower() or _NOT_USAGE.search(text):
                continue
            charged = bool(_money(text))
            for rank, pattern in ((1, _USAGE_TOTAL), (2, _USAGE_LABEL), (2, _USAGE_AFTER), (4, _BARE)):
                if rank == 4 and charged:
                    continue
                for m in pattern.finditer(text):
                    found.append((rank, _number(m), row.span(m.start(), m.end())))
    if not any(rank < 3 for rank, _, _ in found):
        found += _meter_difference(rows, notes)
    best = _best([c for c in found if 0 < c[1] < 1_000_000], "kWh figure", notes)
    return best if found else _billed_quantity(rows, notes)


def _billed_quantity(rows: list[list[Row]], notes: list[str]) -> dict:
    """Usage stated only in the charge lines: every per-kWh charge bills the same quantity (never for tiers)."""
    hits = []
    for line in rows:
        for row in line:
            if row.section == "other" or not _money(row.text) or not _PER_KWH.search(row.text):
                continue
            if _TIERED.search(row.text):
                return _field()
            hits += [(_number(m), row.span(0, len(row.text))) for m in _BARE.finditer(row.text)]
    if len({v for v, _ in hits}) != 1:
        return _field()
    notes.append("The kWh used comes from a charge line (the bill states no usage on its own line); check it.")
    return _field(hits[0][0], [line for _, line in hits[:2]])


_TIERED = re.compile(r"\bfirst\b|\bnext\b|\bover\b|\btier|\bblock\b|peak|baseline", re.I)


# ---- totals -------------------------------------------------------------------------------------------------------------------------------
_ELECTRIC_TOTAL = re.compile(r"total\s+(?:current\s+)?electric(?:ity)?(?:\s+service)?\s+charges|electric(?:ity)?\s+charges\s+total|"
                             r"current\s+electric(?:ity)?\s+charges|total\s+electric(?:ity)?\b(?!\s*(?:usage|use|energy|consumption|used))", re.I)
_CURRENT_TOTAL = re.compile(r"(?:total\s+)?(?:current|new)\s+(?:monthly\s+|actual\s+)?charges|charges\s+(?:for\s+)?this\s+(?:period|month|bill)|"
                            r"(?:current\s+)?actual\s+charges|this\s+(?:month|period)'?s?\s+charges|total\s+charges", re.I)
_DUE = re.compile(r"(?:total\s+)?amount\s+(?:now\s+)?due|total\s+(?:now\s+)?due|balance\s+due|please\s+pay(?:\s+this\s+amount)?|"
                  r"pay\s+this\s+amount|total\s+amount", re.I)
_NOT_TOTAL = re.compile(r"\bafter\b|\blate\b|if\s+paid|previous|last\s+(bill|month)|prior|budget|levelized", re.I)
_MONEY_CELL = re.compile(r"^-?\$?\s?((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})$")
_PREVIOUS = re.compile(r"(previous|prior)\s+(balance|bill|amount|statement)|balance\s+from\s+last|last\s+bill\s+amount", re.I)
_PAYMENT = re.compile(r"\bpayments?\b(?!\s+due)", re.I)
_FORWARD = re.compile(r"balance\s+forward|past\s+due|unpaid\s+balance|previous\s+unpaid|arrears", re.I)
_BUDGET = re.compile(r"budget\s+(billing|amount|payment|bill|plan)|levelized|equal\s+payment|average\s+payment\s+plan", re.I)
_OTHER_WORDS = re.compile(r"\btherms?\b|\bccf\b|\bgas\b|\bwater\b|\bsewer\b|\btrash\b|\bgarbage\b", re.I)


def _totals(rows: list[list[Row]]) -> dict[str, list[tuple[float, str]]]:
    out: dict[str, list[tuple[float, str]]] = {"electric": [], "current": [], "due": []}
    for i, line in enumerate(rows):
        for row in line:
            text = row.text
            if _NOT_TOTAL.search(text) and not re.search(r"actual\s+charges", text, re.I):
                continue
            for kind, pattern in (("electric", _ELECTRIC_TOTAL), ("current", _CURRENT_TOTAL), ("due", _DUE)):
                m = pattern.search(text)
                if not m or (kind == "current" and row.section == "other"):
                    continue
                amounts = _money(text, m.end())
                if amounts:
                    value, _, end = amounts[0]
                    out[kind].append((value, row.span(m.start(), end)))
                else:
                    column = next((at for cell, at in row.cells if pattern.search(cell)), None)
                    if column is not None and (below := _below(rows, i, column, _MONEY_CELL)):
                        label = next(cell for cell, _ in row.cells if pattern.search(cell))
                        out[kind].append((float(below[0][1].replace(",", "")), _redact(f"{label}  {below[1]}")))
                break
    return out


def _carried_balance(rows: list[list[Row]]) -> bool:
    """An earlier balance that was not paid off is part of the amount due."""
    previous, paid, forward = [], 0.0, []
    for line in rows:
        for row in line:
            for pattern in (_FORWARD, _PREVIOUS, _PAYMENT):
                m = pattern.search(row.text)
                if not m or not (amounts := _money(row.text, m.end())):
                    continue
                if pattern is _FORWARD:
                    forward.append(amounts[0][0])
                elif pattern is _PREVIOUS:
                    previous.append(amounts[0][0])
                else:
                    paid += abs(amounts[0][0])
                break
    if forward:
        return any(abs(v) > 0.005 for v in forward)
    return bool(previous) and abs(previous[0] - paid) > 0.005


def _total(totals, rows, budget: bool, carried: bool, other: bool, notes: list[str]) -> dict:
    for kind in ("electric", "current", "due"):
        if not totals[kind]:
            continue
        if other and kind != "electric":
            notes.append("This bill also charges for other services, and no total for electricity alone was found.")
            return _field()
        if kind == "due" and budget:
            notes.append("This bill uses budget billing: the amount due is a level payment, not what this period's "
                         "electricity cost, and no line with the actual charges was found.")
            return _field()
        if kind == "due" and carried:
            notes.append("The amount due includes an earlier balance, and no line with this period's charges alone was found.")
            return _field()
        best = _best([(1, v, line) for v, line in totals[kind]], "total", notes)
        due = {v for v, _ in totals["due"]}
        if best["value"] is not None and kind != "due" and due and best["value"] not in due:
            notes.append("The total shown is this period's charges; the amount due differs (other services, an earlier "
                         "balance, credits or a payment plan).")
        return best
    return _field()


# ---- the charge lines -------------------------------------------------------------------------------------------------------------------------
_SKIP = re.compile(r"previous|balance|payment|amount\s+due|total\s+due|current\s+charges|new\s+charges|actual\s+charges|^\W*total\b|"
                   r"\bsub-?total|deposit|\blate\b|past\s+due|budget|levelized|installment|if\s+paid|thank|average|last\s+year|pledge|"
                   r"donation|(outdoor|area|security|street|yard)\s+light|protection\s+plan|warranty|surge\s+protect|reconnect|"
                   r"disconnect|returned|please\s+pay", re.I)
_HEADLINE = re.compile(r"^\W*(delivery|supply|generation|electric(ity)?|distribution|transmission|utility|service|new|other)\s+charges\b"
                       r"(?!.*\d\s*kwh)", re.I)
_TAX = re.compile(r"\btax(es)?\b|franchise|gross\s+receipts|(municipal|city|county)\s+(utility\s+)?fee", re.I)
_FIXED = re.compile(r"customer\s+(charge|fee|service)|basic\s+(service|customer|facilit\w+|charge|monthly)|service\s+(charge|availability)|"
                    r"facilit(y|ies)\s+(charge|fee)|meter(ing)?\s+(charge|fee)|monthly\s+(charge|fee|service|customer)|base\s+(service\s+)?(charge|fee)|"
                    r"access\s+(charge|fee)|connection\s+charge|fixed\s+(charge|fee)|minimum\s+(charge|bill)", re.I)
_PER_KWH = re.compile(r"\d\s*kwh\b.*(@|×|\bx\b|\bat\b|per\s+kwh|/\s*kwh)|(@|×|\bx\b|\bat\b)[^a-z]*\d\s*kwh\b|per\s+kwh|/\s*kwh", re.I)
_USAGE_WORDS = re.compile(r"energy|fuel|generation|supply|transmission|distribution|delivery|power\s*(cost|supply)|purchased\s+power|"
                          r"\bkwh\b|rider|environmental|conservation|efficiency|renewable|\bdsm\b|demand[\s-]side|decoupling|surcharge|"
                          r"recovery|adjustment|non-?bypassable|public\s+(benefit|purpose)|system\s+benefit", re.I)
_DEMAND_CHARGE = re.compile(r"demand\s+charge|\bkw\b\s*(@|x|×)|\d\s*kw\b.*(@|×|\bx\b)", re.I)


@dataclass
class Item:
    kind: str       # "usage" | "fixed" | "tax" | "demand"
    amount: float
    line: str


def _charges(rows: list[list[Row]]) -> list[Item]:
    items: dict[tuple[str, float], Item] = {}
    summaries: list[Item] = []
    for line in rows:
        for row in line:
            text = row.text
            if row.section == "other" or _OTHER_WORDS.search(text):
                continue
            amounts = _money(text)
            if not amounts:
                continue
            value, _, end = amounts[-1]
            if _DEMAND_CHARGE.search(text):
                kind = "demand"
            elif _SKIP.search(text):
                continue
            elif _TAX.search(text):
                kind = "tax"
            elif _FIXED.search(text) and not re.search(r"per\s+kwh|\d\s*kwh", text, re.I):
                kind = "fixed"
            elif _PER_KWH.search(text) or (_USAGE_WORDS.search(text) and not _HEADLINE.search(text)):
                kind = "usage"
            else:
                continue
            pattern = {"fixed": _FIXED, "tax": _TAX, "demand": _DEMAND_CHARGE}.get(kind)
            m = pattern.search(text) if pattern else (_USAGE_WORDS.search(text) or _PER_KWH.search(text))
            start = m.start() if m else 0
            while start > 0 and text[start - 2:start] != "  ":    # back to the start of that column
                start -= 1
            item = Item(kind, value, row.span(start, end))
            label = " ".join(text.lower().split())
            if kind == "usage" and re.search(r"energy\s+charges\b", label) and not re.search(r"\d\s*kwh", label):
                summaries.append(item)     # "Energy charges" may sum lines shown elsewhere
            else:
                items[(label, value)] = item
    out = list(items.values())
    if not any(i.kind == "usage" and re.search(r"energy\s+charge\b", i.line, re.I) for i in out):
        out += summaries[:1]
    return out


def _sum(items: list[Item], kind: str) -> dict:
    hits = [i for i in items if i.kind == kind]
    if not hits:
        return _field()
    return _field(round(sum(i.amount for i in hits), 2), [i.line for i in hits])


# ---- putting it together -----------------------------------------------------------------------------------------------------------------------
def marginal_price(kwh, energy, fixed, tax, totals: list[float], notes: list[str]) -> float | None:
    """The price per kWh (module note), checked against the bill's totals."""
    if not kwh or energy is None or energy <= 0:
        return None
    fixed, tax = fixed or 0.0, tax or 0.0
    known = energy + fixed + tax
    if totals:
        off = min(min(abs(known - t), abs(energy + fixed - t)) for t in totals)
        if off > 0.02:
            if off > 0.02 * max(abs(t) for t in totals):
                notes.append(f"The usage, fixed and tax lines found come to ${known:,.2f} and do not add up to the bill's total, "
                             "so no price per kWh was worked out. Check the charges against the bill.")
                return None
            notes.append(f"The lines found are ${off:,.2f} off the bill's total; check the price.")
    else:
        notes.append("There was no total to check the charges against; check the price.")
    share = energy / (energy + fixed) if energy + fixed > 0 else 0.0
    price = round((energy + tax * share) / kwh, 5)
    if not PRICE_RANGE[0] <= price <= PRICE_RANGE[1]:
        notes.append("The price worked out is not believable, so it was left out; check the kWh and the charges.")
        return None
    return price


def parse_text(text: str) -> dict:
    rows = _rows(text)
    flat = [r for line in rows for r in line]
    notes: list[str] = []
    fields: dict[str, dict] = {}
    if _decimal_commas(text):
        return {"fields": {k: _field() for k in FIELDS},
                "notes": ["This bill writes numbers with a decimal comma (such as 1.234,56), which this app does not "
                          f"read, so nothing was guessed. {TYPE_THEM}"]}
    fields["start_date"], fields["end_date"] = _period(rows, notes, _maybe_day_first(text))
    fields["kwh"] = _kwh(rows, notes)

    other = any(r.section == "other" or re.search(r"\btherms?\b", r.text, re.I) for r in flat)
    if other:
        notes.append("This bill also covers gas, water or another service; only the electric lines were used.")
    budget = any(_BUDGET.search(r.text) and _money(r.text) for r in flat)
    if budget:
        notes.append("This bill mentions budget billing, so the amount due may not be what the electricity cost.")
    totals, carried = _totals(rows), _carried_balance(rows)
    fields["total"] = _total(totals, rows, budget, carried, other, notes)

    items = _charges(rows)
    fields["energy_charges"], fields["fixed_charges"] = _sum(items, "usage"), _sum(items, "fixed")
    if any(i.kind == "demand" for i in items):
        notes.append("This bill has a demand charge (billed per kW). It is not part of the price per kWh.")
    if any(re.search(r"net\s+meter|net\s+energy|solar|delivered\s+to\s+(the\s+)?grid|received\s+from\s+customer", r.text, re.I) for r in flat):
        notes.append("This bill mentions solar or net metering; check that the kWh is what you used from the utility.")

    checks = [v for v, _ in totals["electric"]]
    if not other:
        checks += [v for v, _ in totals["current"]]
        if not budget and not carried:
            checks += [v for v, _ in totals["due"]]
    demand = sum(i.amount for i in items if i.kind == "demand")
    price = marginal_price(fields["kwh"]["value"], fields["energy_charges"]["value"], fields["fixed_charges"]["value"],
                           _sum(items, "tax")["value"], [t - demand for t in checks], notes)
    fields["price_per_kwh"] = _field(price, [])
    if price is not None:
        fields["price_per_kwh"]["lines"] = ["Worked out: usage charges plus their share of the taxes, divided by the kWh"]

    missing = [_LABELS[k] for k in FIELDS if fields[k]["value"] is None]
    if len(missing) == len(FIELDS):
        notes.append(f"None of the numbers were found; this layout is not one the app recognises. {TYPE_THEM}")
    elif missing:
        notes.append("Not found: " + ", ".join(missing) + ". Type what you can read on the bill.")
    return {"fields": fields, "notes": list(dict.fromkeys(notes))}


def extract(data: bytes) -> dict:
    """``parse_text`` of a PDF's text. ``BillError`` when the PDF cannot be read."""
    return parse_text(read_pdf_text(data))
