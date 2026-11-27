"""
STEP 2 - VALIDATION
Checks each extracted invoice using regex and math, then decides the final status:

  INVALID    - nothing could be extracted
  INCOMPLETE - one or more required fields are missing
  INCORRECT  - all fields are present, but at least one check failed
  VALID      - all checks passed
"""

import math
import re
from datetime import date, datetime

from extraction import InvoiceData

# GSTIN format: 2 digits + 5 letters + 4 digits + 1 letter + 1 letter/digit + Z + 1 letter/digit
GSTIN_PATTERN = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

ITEM_TOLERANCE = 0.05    # allowed difference for qty x price = amount (rounding)
TOTAL_TOLERANCE = 1.00   # allowed difference for subtotal/tax/total (invoices often round off)

# Required fields: attribute name -> label used in messages
# (tax rate and discount are optional, so they are not listed here)
REQUIRED_FIELDS = {
    "invoice_no": "Invoice No",
    "date": "Date",
    "vendor": "Vendor",
    "vendor_address": "Vendor Address",
    "gstin": "GSTIN",
    "subtotal": "Subtotal",
    "tax": "Tax",
    "total": "Total",
}


def is_missing(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def close(a: float, b: float, tol: float) -> bool:
    return math.isclose(a, b, abs_tol=tol)


def get_discount(inv: InvoiceData) -> float:
    """Discount as a positive number (0 if the invoice has none)."""
    return abs(inv.discount) if inv.discount else 0.0


# Individual checks - each returns a list of problem messages

def find_missing(inv: InvoiceData) -> list[str]:
    missing = [label for field, label in REQUIRED_FIELDS.items() if is_missing(getattr(inv, field))]
    if not inv.items:
        missing.append("Line items")
    return missing


def check_gstin(inv: InvoiceData) -> list[str]:
    if is_missing(inv.gstin):
        return []  # already reported as missing
    if not GSTIN_PATTERN.match(inv.gstin.strip().upper()):
        return [f"GSTIN '{inv.gstin}' has an invalid format"]
    return []


def check_date(inv: InvoiceData) -> list[str]:
    if is_missing(inv.date):
        return []
    try:
        invoice_date = datetime.strptime(inv.date.strip(), "%Y-%m-%d").date()
    except ValueError:
        return [f"Date '{inv.date}' is not a real date (expected YYYY-MM-DD)"]
    if invoice_date > date.today():
        return [f"Date {inv.date} is in the future"]
    return []


def check_duplicate(inv: InvoiceData, seen_numbers: set) -> list[str]:
    if is_missing(inv.invoice_no):
        return []
    key = inv.invoice_no.strip().upper()
    if key in seen_numbers:
        return [f"Invoice number '{inv.invoice_no}' already appeared in this batch"]
    seen_numbers.add(key)
    return []


def check_items(inv: InvoiceData) -> list[str]:
    """Quantity and price must be positive, and quantity x price = amount.

    The row amount is accepted if it equals quantity x price, or the same figure
    with tax added, or the same figure after the invoice discount.
    """
    problems = []
    rate = (inv.tax_rate or 0) / 100
    discount = get_discount(inv)

    for i, item in enumerate(inv.items, start=1):
        if item.quantity is None or item.unit_price is None or item.amount is None:
            problems.append(f"Item {i}: quantity, unit price or amount is missing")
            continue
        if item.quantity <= 0:
            problems.append(f"Item {i}: quantity must be positive ({item.quantity})")
        if item.unit_price <= 0:
            problems.append(f"Item {i}: unit price must be positive ({item.unit_price})")

        base = item.quantity * item.unit_price
        accepted = [base]
        if rate:
            accepted.append(base * (1 + rate))   # row amount includes tax
        if discount:
            accepted.append(base - discount)     # row amount is after discount

        if not any(close(value, item.amount, TOTAL_TOLERANCE if value != base else ITEM_TOLERANCE)
                   for value in accepted):
            problems.append(
                f"Item {i}: quantity x price = {base:.2f}, but amount is {item.amount:.2f}"
            )
    return problems


def check_amounts(inv: InvoiceData) -> list[str]:
    """Items add up to subtotal, tax = subtotal x rate, subtotal + tax (- discount) = total."""
    problems = []
    discount = get_discount(inv)

    # 1. Sum of line items matches the invoice figures.
    #    Row amounts may be before or after tax, and before or after discount,
    #    so the sum is compared with subtotal, subtotal + tax and total.
    amounts = [item.amount for item in inv.items if item.amount is not None]
    if inv.subtotal is not None and amounts and len(amounts) == len(inv.items):
        items_sum = sum(amounts)
        sums = [items_sum, items_sum - discount] if discount else [items_sum]

        targets = [inv.subtotal]
        if inv.tax is not None:
            targets.append(inv.subtotal + inv.tax)
        if inv.total is not None:
            targets.append(inv.total)

        if not any(close(s, t, TOTAL_TOLERANCE) for s in sums for t in targets):
            note = f" (discount {discount:.2f})" if discount else ""
            problems.append(
                f"Line items add up to {items_sum:.2f}{note}, but subtotal is {inv.subtotal:.2f}"
            )

    # 2. Tax = subtotal x tax rate  (skipped if the invoice shows no tax rate)
    if inv.subtotal is not None and inv.tax is not None and inv.tax_rate is not None:
        expected_tax = inv.subtotal * inv.tax_rate / 100
        if not close(expected_tax, inv.tax, TOTAL_TOLERANCE):
            problems.append(
                f"Tax should be {expected_tax:.2f} ({inv.tax_rate}% of {inv.subtotal:.2f}), but is {inv.tax:.2f}"
            )

    # 3. Subtotal + tax = total, or subtotal + tax - discount = total
    #    (some invoices already include the discount in the taxable value, others deduct it after tax)
    if inv.subtotal is not None and inv.tax is not None and inv.total is not None:
        expected_total = inv.subtotal + inv.tax
        after_discount = expected_total - discount
        if not (close(expected_total, inv.total, TOTAL_TOLERANCE)
                or close(after_discount, inv.total, TOTAL_TOLERANCE)):
            if discount:
                problems.append(
                    f"Subtotal + tax = {expected_total:.2f} ({after_discount:.2f} after discount "
                    f"{discount:.2f}), but total is {inv.total:.2f}"
                )
            else:
                problems.append(
                    f"Subtotal + tax = {expected_total:.2f}, but total is {inv.total:.2f}"
                )

    return problems


# ---------------------------------------------------------------
# Main validation functions
# ---------------------------------------------------------------
def validate_invoice(inv: InvoiceData, seen_numbers: set) -> tuple[str, list[str]]:
    """Return (status, list_of_problems) for one invoice."""
    missing = find_missing(inv)

    # Everything is missing -> nothing was extracted
    if len(missing) == len(REQUIRED_FIELDS) + 1:
        return "INVALID", ["No data could be extracted"]

    problems = [f"Missing: {name}" for name in missing]
    problems += check_gstin(inv)
    problems += check_date(inv)
    problems += check_duplicate(inv, seen_numbers)
    problems += check_items(inv)
    problems += check_amounts(inv)

    if missing:
        status = "INCOMPLETE"
    elif problems:
        status = "INCORRECT"
    else:
        status = "VALID"
    return status, problems

def validate_batch(invoices: list[InvoiceData]) -> list[tuple[str, list[str]]]:
    """Validate all invoices. The 'seen' set is how duplicates are found within the batch."""
    seen_numbers = set()
    return [validate_invoice(inv, seen_numbers) for inv in invoices]