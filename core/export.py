"""Turn a pipeline result into Markdown, plain text, JSON or PDF."""
import json

from fpdf import FPDF

SECTIONS = [
    ("actions", "Action Items", "No action items found."),
    ("decisions", "Key Decisions", "No decisions found."),
    ("questions", "Questions", "No questions asked."),
]
FIELDS = ("title", "summary", "actions", "decisions", "questions", "transcript")

# The built-in PDF fonts only cover Latin-1.
PDF_REPLACEMENTS = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...", "•": "-", "\u202f": " ",
})


def _details(item: dict) -> tuple[str, list[str]]:
    (_, headline), *rest = item.items()
    return headline, [f"{key.replace('_', ' ').capitalize()}: {value}" for key, value in rest]


def items_to_markdown(items: list[dict], empty: str) -> str:
    if not items:
        return empty
    lines = []
    for number, item in enumerate(items, start=1):
        headline, details = _details(item)
        lines.append(f"{number}. **{headline}**")
        lines += [f"    - {detail}" for detail in details]
    return "\n".join(lines)


def to_json(result: dict) -> str:
    return json.dumps({key: result[key] for key in FIELDS}, indent=2, ensure_ascii=False)


def to_text(result: dict) -> str:
    parts = [result["title"], "", "SUMMARY", result["summary"]]
    for key, heading, empty in SECTIONS:
        parts += ["", heading.upper()]
        for number, item in enumerate(result[key], start=1):
            headline, details = _details(item)
            parts += [f"{number}. {headline}"] + [f"   {detail}" for detail in details]
        if not result[key]:
            parts.append(empty)
    return "\n".join(parts + ["", "TRANSCRIPT", result["transcript"], ""])


def to_pdf(result: dict) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    def write(text: str, size: int = 11, style: str = "", gap: float = 0, indent: float = 0):
        clean = text.translate(PDF_REPLACEMENTS).encode("latin-1", "replace").decode("latin-1")
        pdf.set_font("Helvetica", style, size)
        pdf.set_x(pdf.l_margin + indent)
        pdf.multi_cell(0, size * 0.5, clean, new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(gap)

    def plain(markdown: str) -> str:
        return markdown.replace("**", "").replace("### ", "").replace("## ", "").replace("# ", "")

    write(plain(result["title"]), 18, "B", gap=4)
    write("Summary", 14, "B", gap=1)
    write(plain(result["summary"]), gap=4)
    for key, heading, empty in SECTIONS:
        write(heading, 14, "B", gap=1)
        if not result[key]:
            write(empty)
        for number, item in enumerate(result[key], start=1):
            headline, details = _details(item)
            write(f"{number}. {headline}", style="B")
            for detail in details:
                write(detail, 10, indent=6)
        pdf.ln(4)
    write("Transcript", 14, "B", gap=1)
    write(result["transcript"], 10)
    return bytes(pdf.output())
