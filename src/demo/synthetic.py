"""Synthetic demo documents.

The public demo never ships or accepts real documents. The three PDFs are
generated at startup from the clearly fictional text below, so no binary
PDFs live in Git and every deployment rebuilds identical content. The same
generator backs ``scripts/generate_demo_pdfs.py`` for local inspection.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SyntheticDocument:
    filename: str
    category: str
    title: str
    pages: tuple[str, ...]


SYNTHETIC_DOCUMENTS: tuple[SyntheticDocument, ...] = (
    SyntheticDocument(
        filename="synthetic-hr-policy.pdf",
        category="HR",
        title="Acme Widgets HR Policy (Synthetic Demo)",
        pages=(
            ("Acme Widgets HR Policy. This is a synthetic demonstration document; "
            "Acme Widgets is a fictional company and every policy below is invented "
            "for demo purposes only. Annual leave: full-time employees receive "
            "24 days of paid annual leave per calendar year, accrued monthly at "
            "2 days per month. Leave requests must be submitted at least 10 working "
            "days in advance through the HR portal and approved by the reporting "
            "manager. Unused annual leave up to 5 days may be carried into the "
            "next calendar year; any additional unused leave lapses on 31 December."),
            ("Sick leave and remote work. Employees receive 12 days of paid sick leave "
            "per year; a medical certificate is required for absences longer than "
            "3 consecutive working days. Hybrid work: employees may work from home "
            "up to 3 days per week after completing probation, provided their team "
            "anchor days are attended in the office. Probation lasts 6 months for "
            "new joiners and may be extended once by up to 3 months with written "
            "notice from HR."),
        ),
    ),
    SyntheticDocument(
        filename="synthetic-it-runbook.pdf",
        category="IT",
        title="Acme Widgets IT Runbook (Synthetic Demo)",
        pages=(
            ("Acme Widgets IT Runbook. This is a synthetic demonstration document; "
            "all systems, thresholds and procedures below are invented for demo "
            "purposes only. Password resets: employees reset passwords through the "
            "self-service portal; the IT helpdesk never asks for a password by "
            "email or chat. Passwords must be at least 14 characters and are "
            "rotated every 180 days. Multi-factor authentication is mandatory for "
            "VPN, email and the HR portal, using an authenticator app or hardware key."),
            ("Incident response. Severity 1 incidents, meaning a production outage "
            "affecting customers, must be acknowledged within 15 minutes and "
            "escalated to the on-call engineering lead. The incident commander "
            "posts updates every 30 minutes until service is restored. Laptop "
            "replacement: standard laptops are refreshed every 4 years, and a "
            "damaged device is replaced within 5 working days after IT inspection."),
        ),
    ),
    SyntheticDocument(
        filename="synthetic-finance-sop.pdf",
        category="Finance",
        title="Acme Widgets Finance SOP (Synthetic Demo)",
        pages=(
            ("Acme Widgets Finance SOP. This is a synthetic demonstration document; "
            "all amounts, limits and procedures below are invented for demo "
            "purposes only. Expense claims: employees submit expense claims within "
            "30 days of the purchase date with itemised receipts. Claims up to "
            "5000 rupees are approved by the reporting manager; claims above "
            "5000 rupees also require finance team approval. Reimbursement is "
            "paid in the next payroll cycle after approval."),
            ("Purchase orders and travel. A purchase order is required before "
            "ordering goods or services above 25000 rupees. Vendor invoices are "
            "paid on net 30 terms after goods receipt is confirmed. Business "
            "travel must be booked at least 14 days in advance where possible, "
            "and economy class is standard for flights under 6 hours. Hotel "
            "stays are reimbursed up to 6000 rupees per night in metro cities."),
        ),
    ),
)

SAMPLE_QUESTIONS: tuple[str, ...] = (
    "How many days of paid annual leave do employees receive?",
    "How quickly must a severity 1 incident be acknowledged?",
    "What approval is needed for an expense claim above 5000 rupees?",
    "How many days per week can employees work from home?",
    "When is a purchase order required?",
)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _page_stream(text: str) -> bytes:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        lines.extend(textwrap.wrap(paragraph, width=92) or [""])
    commands = ["BT", "/F1 11 Tf", "56 780 Td", "15 TL"]
    for line in lines[:44]:
        commands.append(f"({_escape(line)}) Tj")
        commands.append("T*")
    commands.append("ET")
    return "\n".join(commands).encode("latin-1", "replace")


def render_pdf(document: SyntheticDocument) -> bytes:
    """Render a minimal, valid multi-page PDF (no third-party writer needed)."""
    objects: list[bytes] = []
    page_ids = [4 + 2 * i for i in range(len(document.pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for page_id, page_text in zip(page_ids, document.pages, strict=True):
        stream = _page_stream(f"{document.title}\n\n{page_text}")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>".encode())
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
                       + stream + b"\nendstream")

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode()
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
               f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(output)


def write_synthetic_pdfs(directory: str | Path) -> list[Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for document in SYNTHETIC_DOCUMENTS:
        path = target / document.filename
        path.write_bytes(render_pdf(document))
        paths.append(path)
    return paths
