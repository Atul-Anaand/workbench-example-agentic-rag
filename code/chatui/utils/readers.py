# -*- coding: utf-8 -*-
"""Whole text of every attached file, for the Business Copilot checks (2026-12-13).

bc_readers.py is an unchanged copy of G:\\AI-Stack\\bc-bridge\\bc_readers.py. excel_text below is the reading code of
bc-bridge\\patch_openwebui.py, so table_query in the gateway finds the same rows it finds in the chat app.
Rule: a file that cannot be read raises an error the user sees. Nothing is read as raw bytes, nothing is cut."""
import glob
import os
import subprocess
import tempfile

from langchain_core.documents import Document

from chatui.utils import bc_readers, scans

EXCEL = (".xlsx", ".xls", ".xlsm", ".xlsb")
TEXT = (".txt", ".md", ".csv", ".json")
PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
SUPPORTED = (".pdf", ".docx", ".doc", ".pptx", ".ppt", ".odt", ".ods", ".odp", ".msg", ".eml", ".zip",
             ".html", ".htm") + EXCEL + TEXT
MIN_PAGE_CHARS = 25


def excel_text(path):
    class _S:
        file_path = path
    self = _S()
    import pandas as pd  

    def show(v):
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return ' '.join(str(v).split())

    def label(v):
        if isinstance(v, str):
            return v
        if hasattr(v, 'strftime'):
            return v.strftime('%d %b %Y')
        if isinstance(v, (int, float)) and float(v).is_integer() and 43000 <= v <= 55000:
            return (pd.Timestamp('1899-12-30') + pd.Timedelta(days=int(v))).strftime('%d %b %Y')
        return None

    text_parts = []
    # .xlsb is read by calamine, which keeps dates as dates; the other workbook types keep their usual reader
    xls = pd.ExcelFile(self.file_path, engine="calamine" if self.file_path.lower().endswith(".xlsb") else None)
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet_name, header=None, dtype=object)
        rows = [(i + 1, [(c, v) for c, v in enumerate(r) if pd.notna(v) and str(v).strip()]) for i, r in enumerate(df.values.tolist())]
        rows = [(n, cells) for n, cells in rows if cells]
        lines = [f'Sheet: {sheet_name}']
        heads = {}
        for n, cells in rows:
            is_head = not heads and len(cells) > 1 and isinstance(cells[0][1], str) and all(label(v) is not None for _, v in cells)
            if is_head:
                heads = {c: show(label(v)) for c, v in cells}
                lines.append(f'Row {n} (headings): ' + ' | '.join(heads.values()) + '.')
                continue
            parts = [f'{heads[c]}: {show(v)}' if c in heads else show(v) for c, v in cells]
            lines.append(f'Sheet {sheet_name}, row {n}: ' + ' | '.join(parts) + '.')
        text_parts.append('\n'.join(lines))
    text = "\n".join(text_parts)
    if not any(l.startswith(("Row ", "Sheet ")) and not l.startswith("Sheet: ") for l in text.split("\n")):
        raise ValueError("the workbook holds no readable cells")
    return text


def pptx_text(path):
    """Same walk as the chat app's patched PowerPoint reader: groups, tables and speaker notes included."""
    from pptx import Presentation
    out = []
    for n, slide in enumerate(Presentation(path).slides, 1):
        out.append("Slide %d:" % n)
        queue = list(slide.shapes)
        while queue:
            shape = queue.pop(0)
            if shape.shape_type == 6:
                queue = list(shape.shapes) + queue
            elif shape.has_text_frame:
                out.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    out.append(" | ".join(" ".join(c.text.split()) for c in row.cells) + ".")
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            note = slide.notes_slide.notes_text_frame.text.strip()
            if note:
                out.append("Speaker notes: " + note)
    return "\n".join(out)


def _page_png(path, page):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-f", str(page), "-l", str(page), path,
                        os.path.join(tmp, "pg")], capture_output=True, timeout=180, check=True)
        images = sorted(glob.glob(os.path.join(tmp, "pg*.png")))
        if not images:
            raise ValueError("page %d could not be turned into a picture" % page)
        with open(images[0], "rb") as f:
            return f.read()


def _ocr_page(png):
    out = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng"], input=png, capture_output=True, timeout=300,
                         check=True)
    return out.stdout.decode("utf-8", errors="ignore")


def pdf_text(path):
    """pdftotext keeps table columns; a page with no text layer is read by OCR. A page that fails stops the file.
    A scanned page (a picture with almost no text of its own) is read a second time and the two are compared."""
    raw = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, timeout=300,
                         check=True).stdout.decode("utf-8", errors="ignore")
    pages = raw.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    pictures = scans.picture_pages(path)
    covered = scans.covered_pages(path, len(pages)) if pictures else set()
    out, found, scanned = [], False, []                   # scanned: (index in out, png)
    for n, text in enumerate(pages, 1):
        text = text.strip()
        if n in covered or (n in pictures and len(text) < scans.OWN_TEXT):
            png = _page_png(path, n)
            first = text if len(text) >= scans.OWN_TEXT else (_ocr_page(png).strip() or text)
            body = scans.second_reading(n, first, lambda: png, len(scanned))
            scanned.append((len(out), png))
            found = found or not body.endswith("(no text on this page)")
        else:
            if len(text) < MIN_PAGE_CHARS:
                text = (_ocr_page(_page_png(path, n)).strip() or text)
            found = found or bool(text)
            body = text or "(no text on this page)"
        out.append("[page %d]\n%s" % (n, body))
    if not found:
        raise ValueError("no readable text found (no text layer and OCR returned nothing)")
    bodies = scans.check_fields([(out[i].partition("\n")[2], png) for i, png in scanned])
    for (i, _), body in zip(scanned, bodies):
        out[i] = "%s\n%s" % (out[i].partition("\n")[0], body)
    return "\n\n".join(out)


def _plain_text(path):
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data:
        raise ValueError("this is not a text file")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252")


def _csv_text(path):
    """'heading: value' lines, the form the gateway's table reader understands."""
    import csv
    import io
    rows = [r for r in csv.reader(io.StringIO(_plain_text(path))) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("the file has no data rows")
    heads = [h.strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) != len(heads):
            raise ValueError("the rows do not all have the same number of columns")
        out.append("\n".join("%s: %s" % (h, " ".join(v.split())) for h, v in zip(heads, r)))
    return "\n\n".join(out)


class _Loader:
    """What bc_readers calls to read a file found inside a zip or an email."""

    def load(self, name, _content_type, path):
        ext = os.path.splitext(name)[1].lower()
        return [Document(page_content=read_text(path, ext), metadata={"source": name})]


def read_text(path, ext=None):
    ext = (ext or os.path.splitext(path)[1]).lower()
    if ext not in SUPPORTED:
        raise ValueError("unsupported file type " + (ext or "(none)"))
    if ext in EXCEL:
        try:
            text = excel_text(path)
        except ImportError:
            raise ValueError("this computer cannot read %s files: save it as .xlsx in Excel and attach that" % ext)
    elif ext == ".pdf":
        text = pdf_text(path)
    elif ext == ".pptx":
        text = pptx_text(path)
    elif ext == ".csv":
        text = _csv_text(path)
    elif ext in TEXT:
        text = _plain_text(path)
    elif ext in (".html", ".htm"):
        text = bc_readers._html_text(_plain_text(path))
    else:
        text = bc_readers.Reader(path, ext[1:], _Loader()).load()[0].page_content
    text = text.strip()
    if not text:
        raise ValueError("no text was found in this file")
    return text
