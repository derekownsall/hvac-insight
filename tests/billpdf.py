"""Synthetic electric bills for the tests: minimal PDFs written by hand, with invented names and numbers."""
from __future__ import annotations

import io

from pypdf import PdfReader, PdfWriter


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(*pages) -> bytes:
    """One argument per page. A page is a list of rows; a row is a string (printed at the left margin) or a list
    of ``(x, text)`` pieces on the same baseline (columns)."""
    objects: list[bytes] = [b"", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    kids = []
    for rows in pages:
        ops = []
        y = 760
        for row in rows:
            for x, text in ([(40, row)] if isinstance(row, str) else row):
                if text:
                    ops.append(f"BT /F1 9 Tf {x} {y} Td ({_escape(text)}) Tj ET")
            y -= 14
        stream = "\n".join(ops).encode("cp1252")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content = len(objects)
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % content)
        kids.append(len(objects))
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))
    return out.getvalue()


def encrypted(data: bytes, user_password: str, owner_password: str = "owner-secret") -> bytes:
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(data)).pages:
        writer.add_page(page)
    writer.encrypt(user_password=user_password, owner_password=owner_password, algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


# ---- layouts --------------------------------------------------------------------------------------------------------
# A: one column, itemised charges with rates, meter table, a paid previous balance.
SIMPLE = [
    "Bluegrass Example Electric Cooperative",
    "Account Number: 9988776655",
    "Pat Q. Sample",
    "12 Nowhere Lane, Faketown, KY 40000",
    "Bill Date: 12/07/2026      Due Date: 12/28/2026",
    "Service Period: 11/03/2026 - 12/04/2026   (31 days)",
    "Meter Number 55501234   Previous Reading 44000   Current Reading 45210",
    "Total kWh Used: 1,210",
    "Average daily use: 39 kWh",
    "Previous Balance                         $142.18",
    "Payment Received - Thank You            -$142.18",
    "Customer Charge                           $14.00",
    "Energy Charge 1,210 kWh @ $0.09500       $114.95",
    "Fuel Adjustment 1,210 kWh @ $0.01000      $12.10",
    "State Sales Tax                            $8.46",
    "Total Current Charges                    $149.51",
    "Total Amount Due                         $149.51",
    "Amount due after 12/28/2026              $157.00",
]

# B: two columns, tiered rates, month names, the amount due printed under its heading.
TWO_COLUMN = [
    [(40, "SUNSHINE POWER & LIGHT (EXAMPLE)"), (360, "AMOUNT DUE")],
    [(40, "Jordan Testperson"), (360, "$186.30")],
    [(40, "44 Imaginary Street"), (360, "Due Jan 5, 2027")],
    [(40, "Customer # 4400-1122-33"), (360, "If paid after Jan 5 pay $189.10")],
    [(40, "Billing period: Nov 20, 2026 to Dec 21, 2026")],
    [(40, "Your usage"), (360, "Compare")],
    [(40, "You used 1,450 kWh this period"), (360, "Last year: 1,720 kWh")],
    [(40, "Electric charges")],
    [(40, "Basic service charge"), (250, "$9.50")],
    [(40, "First 1000 kWh @ $0.10500"), (250, "$105.00")],
    [(40, "Over 1000 kWh 450 kWh @ $0.12500"), (250, "$56.25")],
    [(40, "Franchise fee"), (250, "$5.34")],
    [(40, "Gross receipts tax"), (250, "$10.21")],
    [(40, "Total new charges"), (250, "$186.30")],
]

# C: retail choice: delivery and supply sections with subtotals, a summary that repeats them, a demand reading.
SUPPLY_DELIVERY = [
    "Lakeshore Example Utilities",
    "Summary",
    "Delivery charges                                   $63.20",
    "Supply charges                                     $88.00",
    "Total electric charges                            $151.20",
    "Please pay this amount                            $151.20",
    "Meter read dates: 10/09/26 to 11/09/26",
    "Total usage 1,000 kWh",
    "Demand 7.20 kW",
    "Same month last year 1,500 kWh",
    "Delivery Charges",
    "Customer charge                                    $11.00",
    "Distribution charge 1000 kWh x $0.04200           $42.00",
    "Transmission charge 1000 kWh x $0.01020           $10.20",
    "Total delivery charges                             $63.20",
    "Supply Charges",
    "Generation charge 1000 kWh x $0.09000             $90.00",
    "Purchased power adjustment 1000 kWh x -$0.00200    -$2.00",
    "Total supply charges                               $88.00",
]

# D: electric and natural gas on one bill.
DUAL_FUEL = [
    "Prairie Example Energy",
    "Electric Service",
    "Service from 09/15/2026 through 10/16/2026",
    "kWh used 620",
    "Customer charge                       $12.00",
    "Energy charge 620 kWh @ 0.11000       $68.20",
    "Total electric charges                $80.20",
    "Natural Gas Service",
    "Service from 09/15/2026 through 10/16/2026",
    "Therms used 22",
    "Customer charge                       $15.00",
    "Delivery charge 22 therms @ 0.60      $13.20",
    "Gas supply 22 therms @ 0.55           $12.10",
    "Total gas charges                     $40.30",
    "Total Amount Due                     $120.50",
]

# E: budget billing: the amount due is a level payment, not this month's cost.
BUDGET = [
    "Valley Example Power",
    "Service period 12/02/2026 - 01/04/2027",
    "Total kWh 2,100",
    "Customer charge                          $10.00",
    "Energy charge 2100 kWh @ $0.10000       $210.00",
    "Current actual charges                  $220.00",
    "Budget billing amount                   $140.00",
    "Amount Due                              $140.00",
]

# F: nothing but a meter table and read dates; the usage is the difference of the readings.
METER_TABLE = [
    "Hilltop Example Rural Electric",
    "Previous Read Date 10/01/2026",
    "Current Read Date 11/01/2026",
    "Meter       Previous Reading    Present Reading    kWh",
    "55509999    60123               61001              878",
    "Facility charge                          $20.00",
    "Energy 878 kWh x 0.12000                $105.36",
    "Balance due                             $125.36",
]

# G: an unpaid balance carried forward, and no line for this period's charges alone.
CARRIED = [
    "Riverbend Example Electric",
    "Service period: 08/01/2026 - 09/01/2026",
    "kWh used: 900",
    "Previous balance                        $101.00",
    "Balance forward                         $101.00",
    "Customer charge                          $10.00",
    "Energy charge                            $99.00",
    "Total Amount Due                        $210.00",
]
