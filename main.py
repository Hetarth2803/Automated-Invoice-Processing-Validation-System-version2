"""
MAIN PROGRAM
1. Reads all PDFs from the 'invoices' folder
2. Extracts data from each one (extraction.py)
3. Validates the data (validation.py)
4. Saves a summary CSV to the 'output' folder
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from extraction import API_KEY, InvoiceData, extract_invoice
from validation import validate_batch

BASE_DIR = Path(__file__).parent          # the folder this program is in
INVOICE_DIR = BASE_DIR / "invoices"       # put your PDF invoices here
OUTPUT_DIR = BASE_DIR / "output"          # the CSV will be saved here


def short_item_names(inv: InvoiceData, max_len: int = 30, max_items: int = 3) -> str:
    """Build a short 'Item Name' text: each name is cut to max_len characters."""
    names = []
    for item in inv.items[:max_items]:
        if item.name:
            name = item.name.strip()
            names.append(name if len(name) <= max_len else name[: max_len - 3] + "...")
    text = ", ".join(names)
    if len(inv.items) > max_items:
        text += f" (+{len(inv.items) - max_items} more)"
    return text


def main():
    if not API_KEY:
        print("No API key found. Paste it into API_KEY in extraction.py "
              "or set the NVIDIA_API_KEY environment variable.")
        return

    INVOICE_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    pdf_files = sorted(p for p in INVOICE_DIR.iterdir() if p.suffix.lower() == ".pdf")
    if not pdf_files:
        print(f"No PDF files found. Put your invoices in: {INVOICE_DIR}")
        return

    # ---- Step 1: Extraction ----
    invoices = []
    errors = {}  # file name -> error message (for files that could not be read)
    for pdf in pdf_files:
        print(f"Extracting: {pdf.name}")
        try:
            invoices.append(extract_invoice(pdf))
        except Exception as e:
            print(f"  Failed: {e}")
            invoices.append(InvoiceData(file_name=pdf.name))  # empty record -> INVALID
            errors[pdf.name] = str(e)

    # ---- Step 2: Validation ----
    print("Validating...")
    results = validate_batch(invoices)

    # ---- Step 3: Summary CSV ----
    rows = []
    for inv, (status, problems) in zip(invoices, results):
        if inv.file_name in errors:
            problems.insert(0, f"Extraction failed: {errors[inv.file_name]}")
        rows.append({
            "File Name": inv.file_name,
            "Item Name": short_item_names(inv),
            "Invoice No": inv.invoice_no,
            "Date": inv.date,
            "Vendor": inv.vendor,
            "Vendor Address": inv.vendor_address,
            "GSTIN": inv.gstin,
            "Subtotal": inv.subtotal,
            "Tax Rate (%)": inv.tax_rate,
            "Tax": inv.tax,
            "Discount": inv.discount,
            "Total": inv.total,
            "Status": status,
            "Problems": " | ".join(problems) if problems else "None",
        })

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "invoice_summary.csv"
    try:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")  # utf-8-sig opens cleanly in Excel
    except PermissionError:
        # The file is probably open in Excel: save under a new name instead of crashing
        csv_path = csv_path.with_name(f"{csv_path.stem}_{datetime.now():%Y%m%d_%H%M%S}{csv_path.suffix}")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print("invoice_summary.csv is open in another program, so a new file was created.")

    print("\nResults:")
    print(df["Status"].value_counts().to_string())
    print(f"\nSummary saved to: {csv_path}")


if __name__ == "__main__":
    main()