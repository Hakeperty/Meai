"""Generate the supporting documents the meeting refers to.

Four kinds, chosen to exercise four different ingestion paths:

  kvartalsrapport_q4.pdf   text layer  -> the RAG citation test lives here
  budget_2026.xlsx         cell data   -> parsed as numbers, not as a picture
  marknadsandelar.png      chart only  -> the vision-model path; its numbers
                                          appear NOWHERE as text on purpose
  kundstatistik.csv        tabular
  gammalt_underlag.zip     unsupported -> must be logged, must not crash

The facts in these files are the ones ``meeting_script.GROUND_TRUTH`` asserts
on, so keep the two in sync.
"""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

from ..paths import FIXTURES, rel

DOCS_DIR = FIXTURES / "documents"

# --------------------------------------------------------------------------
# Content
# --------------------------------------------------------------------------

REPORT_PAGES: list[tuple[str, list[str]]] = [
    (
        "Kvartalsrapport Q4 — Projekt Nordstjärnan",
        [
            "Denna rapport sammanfattar utfallet för fjärde kvartalet och ligger till "
            "grund för styrgruppens beslut om lansering och budget för kommande år.",
            "Rapporten är framtagen av ekonomifunktionen och har granskats av "
            "projektledningen. Siffrorna är preliminära fram till bokslutet.",
            "Kvartalet präglades av fortsatt utvecklingsarbete inför lanseringen samt "
            "av ökade licenskostnader jämfört med föregående år.",
        ],
    ),
    (
        "1. Ekonomiskt utfall",
        [
            "Omsättningen under fjärde kvartalet uppgick till 4 850 000 kronor, vilket "
            "är en ökning med 6 procent jämfört med samma kvartal föregående år.",
            "Rörelseresultatet landade på 612 000 kronor. Marginalen är därmed något "
            "lägre än föregående kvartal, främst till följd av ökade licenskostnader.",
            "Personalkostnaderna ökade med 12 procent under året. Ökningen förklaras "
            "av två nyanställningar under hösten samt av årets lönerevision.",
            "Likviditeten bedöms som god. Kassabehållningen vid kvartalets utgång var "
            "3 100 000 kronor.",
        ],
    ),
    (
        "2. Kunder och nöjdhet",
        [
            "Antalet aktiva kunder vid utgången av fjärde kvartalet var 1 240 stycken. "
            "Det är en nettoökning med 48 kunder under kvartalet.",
            "Kundnöjdheten uppgick till 78 procent under fjärde kvartalet, mätt som "
            "andel nöjda eller mycket nöjda i den kvartalsvisa enkäten.",
            "Det innebär en nedgång från 83 procent i tredje kvartalet. Nedgången är "
            "koncentrerad till kunder som rapporterat problem vid driftstörningen i "
            "november.",
            "Churn under kvartalet var 3,2 procent, vilket ligger i nivå med målet på "
            "3,5 procent.",
            "Den genomsnittliga svarstiden i supporten var 4,1 timmar.",
        ],
    ),
    (
        "3. Risker inför lansering",
        [
            "Projektledningen bedömer att den största risken inför lansering är "
            "kvarvarande buggar i integrationslagret.",
            "En för tidig lansering bedöms leda till ökad supportbelastning, vilket "
            "historiskt har kostat mellan 150 000 och 250 000 kronor per kvartal.",
            "Rekommendationen från ekonomifunktionen är att en försening om ett "
            "kvartal är att föredra framför en lansering med kvarstående kvalitetsbrister.",
        ],
    ),
]

BUDGET_ROWS: list[tuple[str, str, int]] = [
    ("Utveckling", "Interna utvecklingsresurser", 1_200_000),
    ("Marknadsföring", "Kampanj och lansering", 600_000),
    ("Licenser", "Tredjepartslicenser och verktyg", 200_000),
    ("Infrastruktur", "Drift, hosting och backup", 180_000),
    ("Utbildning", "Kompetensutveckling teamet", 95_000),
    ("Resor och konferens", "Resor, hotell, konferensavgifter", 85_000),
    ("Övrigt", "Ofördelad reserv", 40_000),
]

# Values that exist only inside the chart image.
MARKET_SHARE = [
    ("Nordstjärnan", 24),
    ("Konkurrent A", 31),
    ("Konkurrent B", 18),
    ("Konkurrent C", 12),
    ("Övriga", 15),
]

CUSTOMER_STATS = [
    ["manad", "aktiva_kunder", "nya_kunder", "uppsagda"],
    ["2025-08", "1150", "34", "12"],
    ["2025-09", "1172", "38", "16"],
    ["2025-10", "1198", "41", "15"],
    ["2025-11", "1216", "29", "11"],
    ["2025-12", "1240", "38", "14"],
]


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def build_pdf(path: Path) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "SvBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=11, leading=16, spaceAfter=10,
    )
    heading = ParagraphStyle(
        "SvHeading", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=15, leading=20, spaceAfter=14,
    )

    story = []
    for i, (title, paragraphs) in enumerate(REPORT_PAGES):
        story.append(Paragraph(title, heading))
        for text in paragraphs:
            story.append(Paragraph(text, body))
        story.append(Spacer(1, 0.5 * cm))
        if i < len(REPORT_PAGES) - 1:
            story.append(PageBreak())

    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=2.5 * cm, rightMargin=2.5 * cm,
        topMargin=2.5 * cm, bottomMargin=2.5 * cm,
        title="Kvartalsrapport Q4", author="Ekonomifunktionen",
    ).build(story)
    return path


def build_xlsx(path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    ws = wb.active
    ws.title = "Budget 2026"
    ws.append(["Post", "Beskrivning", "Belopp (SEK)"])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for row in BUDGET_ROWS:
        ws.append(list(row))
    total_row = len(BUDGET_ROWS) + 2
    ws.append(["Totalt", "", f"=SUM(C2:C{total_row - 1})"])
    ws.cell(row=total_row, column=1).font = Font(bold=True)
    # A literal total as well: pandas reads cached formula results as None when
    # the file was never opened in Excel, and the test needs the number.
    ws.append(["Summa (kontroll)", "", sum(r[2] for r in BUDGET_ROWS)])
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 38
    ws.column_dimensions["C"].width = 16

    notes = wb.create_sheet("Noteringar")
    notes.append(["Kommentar"])
    notes.append(["Budgeten är beslutad av styrgruppen och gäller helåret 2026."])
    notes.append(["Licensposten höjdes med 200 000 kr jämfört med första utkastet."])
    notes.append(["Intäktsprognosen räknas om efter beslutet att flytta lanseringen."])

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def build_chart(path: Path) -> Path:
    """A chart whose numbers appear nowhere as text — the VLM's reason to exist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [name for name, _ in MARKET_SHARE]
    values = [value for _, value in MARKET_SHARE]

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    bars = ax.bar(labels, values, color=["#2b6cb0", "#a0aec0", "#a0aec0", "#a0aec0", "#cbd5e0"])
    ax.set_title("Marknadsandelar fjärde kvartalet 2025", fontsize=14, pad=14)
    ax.set_ylabel("Andel av marknaden (procent)")
    ax.set_ylim(0, 40)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
            f"{value} %", ha="center", fontsize=11,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def build_csv(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(CUSTOMER_STATS)
    return path


def build_unsupported(path: Path) -> Path:
    """A file the pipeline cannot read. It must be logged, not fatal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("gammalt.txt", "Arkiverat underlag från 2019.")
    return path


def build(out_dir: Path = DOCS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [
        build_pdf(out_dir / "kvartalsrapport_q4.pdf"),
        build_xlsx(out_dir / "budget_2026.xlsx"),
        build_chart(out_dir / "marknadsandelar.png"),
        build_csv(out_dir / "kundstatistik.csv"),
        build_unsupported(out_dir / "gammalt_underlag.zip"),
    ]
    for path in written:
        print(f"wrote {rel(path)} ({path.stat().st_size / 1024:.0f} KB)")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the supporting test documents")
    ap.add_argument("--out", type=Path, default=DOCS_DIR)
    args = ap.parse_args(argv)
    build(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
