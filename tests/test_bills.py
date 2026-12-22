"""Reading electric bills: synthetic PDFs in several layouts, each trap, and the refusals."""
import json

import pytest

import billpdf
from billpdf import make_pdf
from hvac import bills


def read(rows, *more):
    return bills.extract(make_pdf(rows, *more))


def values(result):
    return {k: v["value"] for k, v in result["fields"].items()}


def shown(result):
    return " | ".join(line for f in result["fields"].values() for line in f["lines"])


def notes(result):
    return " ".join(result["notes"]).lower()


# ---- layouts ------------------------------------------------------------------------------------------------------------
def test_one_column_itemised_bill():
    r = read(billpdf.SIMPLE)
    v = values(r)
    assert (v["start_date"], v["end_date"]) == ("2026-11-03", "2026-12-04")
    assert v["kwh"] == 1210
    assert v["total"] == 149.51
    assert v["energy_charges"] == 127.05
    assert v["fixed_charges"] == 14.0
    # usage charges plus their share of the tax, per kWh
    assert v["price_per_kwh"] == pytest.approx((127.05 + 8.46 * 127.05 / 141.05) / 1210, abs=1e-5)


def test_two_column_tiered_bill():
    r = read(billpdf.TWO_COLUMN)
    v = values(r)
    assert (v["start_date"], v["end_date"]) == ("2026-11-20", "2026-12-21")
    assert v["kwh"] == 1450
    assert v["total"] == 186.30
    assert v["energy_charges"] == 161.25
    assert v["fixed_charges"] == 9.50
    assert v["price_per_kwh"] == pytest.approx((161.25 + 15.55 * 161.25 / 170.75) / 1450, abs=1e-5)


def test_supply_and_delivery_sections_are_not_counted_twice():
    v = values(read(billpdf.SUPPLY_DELIVERY))
    assert (v["start_date"], v["end_date"]) == ("2026-10-09", "2026-11-09")
    assert v["kwh"] == 1000  # not the 7.2 kW demand, not last year's 1,500
    assert v["total"] == 151.20
    assert v["energy_charges"] == 140.20
    assert v["fixed_charges"] == 11.0
    assert v["price_per_kwh"] == pytest.approx(0.1402, abs=1e-5)


def test_electric_and_gas_on_one_bill():
    r = read(billpdf.DUAL_FUEL)
    v = values(r)
    assert (v["start_date"], v["end_date"]) == ("2026-09-15", "2026-10-16")
    assert v["kwh"] == 620
    assert v["total"] == 80.20  # the electric part, not the 120.50 due
    assert v["energy_charges"] == 68.20
    assert v["fixed_charges"] == 12.0
    assert v["price_per_kwh"] == pytest.approx(0.11, abs=1e-5)
    assert "gas" in notes(r)


def test_budget_billing_uses_the_actual_charges():
    r = read(billpdf.BUDGET)
    v = values(r)
    assert v["total"] == 220.0
    assert v["kwh"] == 2100
    assert v["price_per_kwh"] == pytest.approx(0.10, abs=1e-5)
    assert "budget" in notes(r)


def test_budget_billing_without_actual_charges_gives_no_total():
    rows = [line for line in billpdf.BUDGET if not line.startswith("Current actual")]
    r = read(rows)
    assert values(r)["total"] is None
    assert "budget" in notes(r)


def test_usage_and_period_from_a_meter_table():
    v = values(read(billpdf.METER_TABLE))
    assert (v["start_date"], v["end_date"]) == ("2026-10-01", "2026-11-01")
    assert v["kwh"] == 878  # not the 61001 reading
    assert v["total"] == 125.36
    assert v["energy_charges"] == 105.36
    assert v["fixed_charges"] == 20.0


def test_a_carried_balance_is_not_this_periods_total():
    r = read(billpdf.CARRIED)
    assert values(r)["total"] is None
    assert "balance" in notes(r)


RETAIL = ["Billing Period 06/05/2026 - 07/06/2026", "Energy Charge (1,500 kWh @ 11.9000 cents)   $178.50",
          "TDU Delivery Charges   $66.10", "Base Charge   $9.95", "Sales Tax   $2.62", "Current Charges   $257.17"]


def test_usage_stated_only_in_the_energy_charge_line():
    r = read(RETAIL)
    v = values(r)
    assert v["kwh"] == 1500 and v["energy_charges"] == 244.60 and v["fixed_charges"] == 9.95
    assert v["price_per_kwh"] == pytest.approx((244.60 + 2.62 * 244.60 / 254.55) / 1500, abs=1e-5)
    assert "charge line" in notes(r)


def test_tiers_alone_do_not_give_the_usage():
    assert values(read(["First 1000 kWh @ $0.10   $100.00", "Next 1000 kWh @ $0.12   $24.00"]))["kwh"] is None


def test_headings_printed_over_their_values():
    v = values(read([[(40, "Service From"), (150, "Service To"), (260, "Days"), (330, "kWh Used"), (450, "Amount Due")],
                     [(40, "03/02/26"), (150, "04/01/26"), (260, "30"), (330, "845"), (450, "$121.77")]]))
    assert (v["start_date"], v["end_date"], v["kwh"], v["total"]) == ("2026-03-02", "2026-04-01", 845, 121.77)


def test_values_on_a_second_page_are_found():
    v = values(read(billpdf.SIMPLE[:6], billpdf.SIMPLE[6:]))
    assert v["kwh"] == 1210 and v["total"] == 149.51 and v["start_date"] == "2026-11-03"


# ---- traps and honesty ---------------------------------------------------------------------------------------------------
def test_two_different_periods_give_none():
    r = read(["Service period: 01/02/2026 - 02/02/2026", "Service period: 02/02/2026 - 03/02/2026", "Total kWh 10"])
    assert values(r)["start_date"] is None and values(r)["end_date"] is None
    assert "more than one" in notes(r)


def test_bill_and_due_dates_are_not_a_service_period():
    r = read(["Bill date 12/01/2026 - Due date 12/22/2026", "Total kWh 500"])
    assert values(r)["start_date"] is None


def test_a_range_across_new_year_with_one_year():
    v = values(read(["Billing period: Dec 4 - Jan 5, 2027"]))
    assert (v["start_date"], v["end_date"]) == ("2026-12-04", "2027-01-05")


def test_a_range_without_any_year_is_not_guessed():
    assert values(read(["Billing period: Dec 4 - Jan 5", "Total kWh 500"]))["start_date"] is None


def test_demand_is_never_usage():
    assert values(read(["Billed demand 12.5 kW", "Peak demand kW 14"]))["kwh"] is None


def test_readings_alone_do_not_become_usage():
    assert values(read(["Current meter reading 45210 kWh"]))["kwh"] is None


def test_history_and_averages_are_not_usage():
    assert values(read(["Average usage 31 kWh per day", "Last year 900 kWh", "Previous month 750 kWh"]))["kwh"] is None


def test_an_average_price_is_not_used_as_the_marginal_price():
    r = read(["Total kWh used 1000", "Your average price per kWh: $0.15", "Current charges $150.00"])
    assert values(r)["price_per_kwh"] is None and values(r)["energy_charges"] is None


def test_charges_that_do_not_add_up_give_no_price():
    rows = ["kWh used 1000", "Customer charge $10.00", "Energy charge 1000 kWh @ 0.10 $100.00",
            "Mystery program $40.00", "Total current charges $150.00"]
    r = read(rows)
    assert values(r)["energy_charges"] == 100.0
    assert values(r)["price_per_kwh"] is None
    assert "add up" in notes(r)


def test_account_numbers_names_and_addresses_are_not_returned():
    for rows in (billpdf.SIMPLE, billpdf.TWO_COLUMN, billpdf.METER_TABLE):
        text = json.dumps(read(rows))
        for secret in ("9988776655", "Sample", "Nowhere", "Faketown", "4400-1122-33", "Testperson", "Imaginary",
                       "55501234", "55509999", "Bluegrass"):
            assert secret not in text


def test_an_account_number_beside_the_value_is_left_out():
    r = read([[(40, "Account 123456789"), (300, "Amount Due"), (450, "$50.00")]])
    assert values(r)["total"] == 50.0
    assert "123456789" not in shown(r)


def test_each_found_value_names_its_line():
    r = read(billpdf.SIMPLE)
    assert "Total kWh Used" in r["fields"]["kwh"]["lines"][0]
    assert "Service Period" in r["fields"]["start_date"]["lines"][0]
    assert any("Customer Charge" in x for x in r["fields"]["fixed_charges"]["lines"])
    assert len(r["fields"]["energy_charges"]["lines"]) == 2


def test_a_document_that_is_not_a_bill_finds_nothing():
    r = read(["Minutes of the garden club", "We met on a Tuesday."])
    assert all(v is None for v in values(r).values())
    assert "type" in notes(r)


def test_a_very_long_line_is_read_quickly():
    import time

    start = time.monotonic()
    bills.parse_text("Meter read kWh " + "1 kwh 5 " * 20_000 + "\n" + "12 " * 20_000)
    assert time.monotonic() - start < 5


# ---- refusals -------------------------------------------------------------------------------------------------------------
def refusal(data):
    with pytest.raises(bills.BillError) as info:
        bills.extract(data)
    return str(info.value)


def test_a_scan_has_no_text():
    assert "scan" in refusal(make_pdf([]))


def test_not_a_pdf():
    assert "not a PDF" in refusal(b"hello, I am a text file")


def test_a_damaged_pdf():
    assert "could not be read" in refusal(b"%PDF-1.4\n" + b"\x00\x01garbage" * 50)


def test_an_empty_upload():
    assert "empty" in refusal(b"")


def test_too_large():
    assert "10 MB" in refusal(b"%PDF-1.4\n" + b"0" * (bills.MAX_PDF_BYTES + 1))


def test_too_many_pages():
    assert "pages" in refusal(make_pdf(*[["x"]] * (bills.MAX_PAGES + 1)))


def test_a_password_protected_pdf():
    assert "password" in refusal(billpdf.encrypted(make_pdf(billpdf.SIMPLE), "letmein"))


def test_a_pdf_with_only_an_owner_password_is_read():
    v = values(bills.extract(billpdf.encrypted(make_pdf(billpdf.SIMPLE), "")))
    assert v["kwh"] == 1210


def test_flatedecode_decompression_bomb_is_refused():
    import io
    import zlib
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject, NumberObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    # 8 MB of spaces (> MAX_PAGE_CONTENT = 5 MB) compresses to ~8 KB via zlib
    compressed = zlib.compress(b" " * (bills.MAX_PAGE_CONTENT + 3 * 1024 * 1024))
    assert len(compressed) < 50_000
    stream = DecodedStreamObject()
    stream._data = compressed
    stream[NameObject("/Filter")] = NameObject("/FlateDecode")
    stream[NameObject("/Length")] = NumberObject(len(compressed))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    assert "too complex" in refusal(buf.getvalue())
