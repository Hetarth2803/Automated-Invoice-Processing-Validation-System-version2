"""
STEP 1 - EXTRACTION
Sends each invoice PDF to the NVIDIA vision-language model and returns
the data it reads as an InvoiceData object.

The field descriptions below are the single source of truth: they are used
both for validation (pydantic) and to build the prompt sent to the AI model.
"""

import base64
import json
import os
from pathlib import Path

import pymupdf  # converts PDF pages into images for the AI model
from openai import OpenAI
from pydantic import BaseModel, Field

# Set the NVIDIA_API_KEY environment variable (recommended), or paste the key
# between the quotes below. Never share a file that contains a real key.
API_KEY = os.getenv("NVIDIA_API_KEY", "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")
BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL_NAME = "nvidia/nemotron-3.5-super-vl-120b-a12b"


# ---------------------------------------------------------------
# Data structure (everything is optional because the AI may not
# find every field - the validation step will report what's missing)
# ---------------------------------------------------------------
class LineItem(BaseModel):
    name: str | None = Field(
        default=None,
        description="Short item name or description (max 5 words)",
    )
    quantity: float | None = Field(
        default=None, description="Quantity of this item"
    )
    unit_price: float | None = Field(
        default=None,
        description="Rate per single unit as printed (if there is no rate column: amount / quantity)",
    )
    amount: float | None = Field(
        default=None,
        description=(
            "Row amount BEFORE discount (quantity x unit price), as printed "
            "(e.g. Amount / Gross Amount). Not the after-discount or net figure"
        ),
    )


class InvoiceData(BaseModel):
    file_name: str = Field(description="Name of the PDF file")
    invoice_no: str | None = Field(
        default=None,
        description="Invoice number, bill number, or receipt ID",
    )
    date: str | None = Field(
        default=None,
        description="Invoice date or issue date (standardized to YYYY-MM-DD if possible)",
    )
    vendor: str | None = Field(
        default=None,
        description=(
            "Name of the company or person issuing the invoice "
            "(e.g., Vendor, Issued by, Sold by, Supplier, Billed from)"
        ),
    )
    vendor_address: str | None = Field(
        default=None,
        description="Full address of the vendor (the seller, not the customer)",
    )
    gstin: str | None = Field(
        default=None,
        description="15-character GSTIN or tax registration number of the vendor",
    )
    items: list[LineItem] = Field(
        default_factory=list,
        description="One entry per line item on the invoice; [] if there are none",
    )
    subtotal: float | None = Field(
        default=None,
        description="Amount before taxes (Taxable value / Subtotal)",
    )
    tax_rate: float | None = Field(
        default=None,
        description="Combined tax rate in percent (e.g., CGST 9 + SGST 9 -> 18)",
    )
    tax: float | None = Field(
        default=None,
        description="Total tax amount (sum of CGST, SGST, IGST, VAT, or Sales Tax)",
    )
    discount: float | None = Field(
        default=None,
        description=(
            "Total discount given, as a positive number (Discount column, coupon, "
            "scheme, 'support' or any amount deducted from the total); null if none"
        ),
    )
    total: float | None = Field(
        default=None,
        description="Final grand total payable amount after tax and after discount (Net Total / Grand Total)",
    )


# ---------------------------------------------------------------
# Prompt is generated from the Field descriptions above
# ---------------------------------------------------------------
def _field_lines() -> str:
    """Turn the model's field descriptions into a readable list for the prompt."""
    lines = []
    for name, field in InvoiceData.model_fields.items():
        if name == "file_name":  # added by the program, not read from the invoice
            continue
        lines.append(f'- "{name}": {field.description}')
        if name == "items":
            for sub_name, sub_field in LineItem.model_fields.items():
                lines.append(f'    - "{sub_name}": {sub_field.description}')
    return "\n".join(lines)


def _json_template() -> str:
    """Build the empty JSON skeleton shown to the model."""
    template = {
        name: None
        for name in InvoiceData.model_fields
        if name != "file_name"
    }
    template["items"] = [{name: None for name in LineItem.model_fields}]
    return json.dumps(template, indent=2)


PROMPT = f"""
You are an invoice data extraction system. Read the attached invoice image(s)
(all pages together form ONE invoice) and extract the fields below.

FIELDS:
{_field_lines()}

Return ONLY one raw JSON object (no markdown, no explanation) in exactly this format:
{_json_template()}

GENERAL RULES:
- Copy values exactly as printed on the invoice. Do NOT calculate, guess or fix any numbers.
- Use null for anything that is not on the invoice. Never leave a key out.
- Numbers must be plain numbers (no currency symbols, no commas, no % sign).
- Vendor fields (vendor, vendor_address, gstin) belong to the SELLER, never the customer / buyer / "Bill To" / "Ship To".

DATE RULES:
- Use the invoice date / bill date / date of issue. Do NOT use due date, delivery date or order date.
- Convert to YYYY-MM-DD. Indian invoices usually write day first: 05/03/2024 means 2024-03-05.
- Month names are fine too: "30/Mar/2024" -> 2024-03-30.
- Look at the header, top-right corner and footer of every page before answering null.

AMOUNT RULES (subtotal / tax / discount / total):
- subtotal = amount BEFORE tax (labels: Taxable Value, Taxable Amt, Sub Total, Net Amount).
  If the taxable value is repeated once per tax component (a CGST row and an SGST row),
  it is the SAME amount: use it once, do not add the rows together.
- tax = total tax amount; if tax is split, add CGST + SGST (or use IGST) only if the total tax
  is not printed. tax_rate = combined percentage (CGST 9 + SGST 9 -> 18).
- discount = every amount deducted from the price (Discount column, coupon, scheme, support,
  "Total" minus "Net Total" lines). Add them up if there are several. Do not count round-off.
- total = the FINAL amount payable, after tax and after discount (labels: Net Total, Grand Total,
  Amount Payable). If the total is also written in words, use the figure, not the words.
- subtotal and total are different numbers whenever tax is charged. Never copy the grand total into subtotal.
  If there is no separate "before tax" amount printed on the invoice, set subtotal to null.
- Ignore shipping lines and "amount paid / balance due" when choosing these values.

ITEMS RULES:
- One entry per line item, in the order printed.
- unit_price = the rate per unit as printed. If the row has no rate column, use amount / quantity.
- amount = the row figure that equals quantity x unit price, BEFORE discount (labels: Amount, Gross Amount).
  Never use an after-discount, net or tax-total column for it.
- Do not include tax rows, totals or discount rows as items.
"""


def pdf_to_images(pdf_path: Path) -> list[str]:
    """Convert every PDF page to a base64 PNG image."""
    images = []
    doc = pymupdf.open(pdf_path)
    for page in doc:
        pix = page.get_pixmap(dpi=200)  # 200 DPI keeps small GSTIN digits readable
        b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
        images.append(f"data:image/png;base64,{b64}")
    doc.close()
    return images


def extract_invoice(pdf_path: Path) -> InvoiceData:
    """Extract the data from one invoice PDF using the AI model."""
    images = pdf_to_images(pdf_path)

    # Message = text prompt + one image per page
    content = [{"type": "text", "text": PROMPT}]
    for img in images:
        content.append({"type": "image_url", "image_url": {"url": img}})

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": content}],
        temperature=0.1,  # low = more accurate, less creative
        top_p=0.95,
        max_tokens=4096,
        seed=42,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )
    raw = completion.choices[0].message.content.strip()

    # Keep only the part between the first { and the last } (removes ```json fences)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("The model did not return JSON")
    data = json.loads(raw[start : end + 1])

    data["items"] = data.get("items") or []  # "items": null -> []
    data["file_name"] = pdf_path.name
    return InvoiceData(**data)
