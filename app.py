"""
STREAMLIT WEBSITE
Upload invoice PDFs -> extract data with AI -> validate -> view table -> download CSV.

Run with:  streamlit run app.py
(keep this file in the same folder as extraction.py and validation.py)
"""

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import extraction
from extraction import InvoiceData, extract_invoice
from validation import validate_batch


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


def process_invoices(files, progress) -> pd.DataFrame:
    """Extract and validate all uploaded PDFs, and return the summary table."""
    invoices = []
    errors = {}  # file name -> error message

    # Save the uploaded files to a temporary folder so the extractor can open them
    with tempfile.TemporaryDirectory() as tmp:
        for i, uploaded in enumerate(files, start=1):
            progress.progress((i - 1) / len(files), text=f"Reading {uploaded.name} ({i}/{len(files)})")
            pdf_path = Path(tmp) / uploaded.name
            pdf_path.write_bytes(uploaded.getvalue())
            try:
                invoices.append(extract_invoice(pdf_path))
            except Exception as e:
                invoices.append(InvoiceData(file_name=uploaded.name))  # empty record -> INVALID
                errors[uploaded.name] = str(e)

    progress.progress(1.0, text="Validating...")
    results = validate_batch(invoices)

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
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------
st.set_page_config(page_title="Invoice Validator", page_icon="🧾", layout="wide")

st.title("🧾 Invoice Validator")
st.write(
    "Upload your invoice PDFs. The AI reads each invoice, the program checks the data, "
    "and you get a summary table you can download."
)

# Sidebar: API key and a short explanation of the statuses
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "NVIDIA API key",
        value=extraction.API_KEY,
        type="password",
        help="Not needed if the NVIDIA_API_KEY environment variable is already set.",
    )
    st.header("Status meaning")
    st.markdown(
        "- **VALID**: all checks passed\n"
        "- **INCORRECT**: data found, but a check failed\n"
        "- **INCOMPLETE**: some required fields are missing\n"
        "- **INVALID**: nothing could be extracted"
    )

# Step 1: upload
uploaded_files = st.file_uploader(
    "Choose invoice PDF files", type="pdf", accept_multiple_files=True
)

# Step 2: run
if st.button("Extract and Validate", type="primary", disabled=not uploaded_files):
    if not api_key:
        st.error("Please enter your NVIDIA API key in the sidebar.")
        st.stop()

    extraction.API_KEY = api_key  # the extractor reads the key from this module
    progress = st.progress(0.0, text="Starting...")
    st.session_state["df"] = process_invoices(uploaded_files, progress)
    progress.empty()

# Step 3: show results (kept in session_state so the page does not lose them
# when the download button is clicked)
if "df" in st.session_state:
    df = st.session_state["df"]

    st.subheader("Summary")
    counts = df["Status"].value_counts()
    columns = st.columns(4)
    for col, status in zip(columns, ["VALID", "INCORRECT", "INCOMPLETE", "INVALID"]):
        col.metric(status, int(counts.get(status, 0)))

    st.subheader("Results")
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")  # utf-8-sig opens cleanly in Excel
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="invoice_summary.csv",
        mime="text/csv",
    )
