# -*- coding: utf-8 -*-
"""Readers Open WebUI lacks, or gets wrong, on a machine with no internet (business-copilot, 2026-12-12).

Old Office files (.doc .ppt), open formats (.odt .ods .odp), Outlook mail (.msg) and .zip. Rule: a file that cannot be
read raises an error the user sees. It is never passed on as raw bytes."""
import datetime
import email
import html
import io
import mimetypes
import os
import re
import struct
import tempfile
import zipfile
from email import policy
from xml.etree import ElementTree as ET

from langchain_core.documents import Document

EXTENSIONS = {"eml", "docx", "doc", "ppt", "odt", "ods", "odp", "msg", "zip", "rar", "7z", "gz", "tar"}
MAX_MEMBERS, MAX_BYTES = 60, 200 * 1024 * 1024


def _clean(text):
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)).strip()


def _html_text(raw):
    raw = re.sub(r"(?i)</(p|div|tr|li|h\d)>|<br[^>]*>", "\n", re.sub(r"(?is)<(script|style|head).*?</\1>", " ", raw))
    raw = re.sub(r"(?i)</t[dh]>", " | ", raw)
    return "\n".join(l.strip() for l in html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("\xa0", " ").split("\n") if l.strip(" |\t"))


def _ole(path):
    import olefile
    if not olefile.isOleFile(path):
        raise ValueError("this is not a real Office file of its type")
    return olefile.OleFileIO(path)


def _msg_date(ole):
    """When an Outlook mail was sent (else received), from its fixed-size properties; "" when it holds neither (a draft)."""
    name = "__properties_version1.0"
    if not ole.exists(name):
        return ""
    raw = ole.openstream(name).read()
    times = {}
    for at in range(32, len(raw) - 15, 16):            # 32-byte header, then 16-byte entries: tag, flags, value
        tag, _, value = struct.unpack_from("<IIQ", raw, at)
        times[tag] = value
    for tag, label in ((0x00390040, "Date"), (0x0E060040, "Received")):
        if times.get(tag):                             # 100-nanosecond steps since 1601, UTC
            try:
                when = datetime.datetime(1601, 1, 1) + datetime.timedelta(microseconds=times[tag] // 10)
            except OverflowError:
                continue
            return "%s: %s UTC" % (label, when.strftime("%d %b %Y %H:%M"))
    return ""


def read_doc(path):
    """Word 97-2003: the text is found through the piece table."""
    with _ole(path) as ole:
        main = ole.openstream("WordDocument").read()
        flags = struct.unpack_from("<H", main, 0x0A)[0]
        if flags & 0x0100:
            raise ValueError("the file is password protected")
        table = ole.openstream("1Table" if flags & 0x0200 else "0Table").read()
    start, size = struct.unpack_from("<II", main, 0x01A2)
    clx, at = table[start:start + size], 0
    while at < len(clx) and clx[at] == 1:
        at += 3 + struct.unpack_from("<H", clx, at + 1)[0]
    if at >= len(clx) or clx[at] != 2:
        raise ValueError("the text of this .doc file could not be located; save it as .docx")
    length = struct.unpack_from("<I", clx, at + 1)[0]
    plc = clx[at + 5:at + 5 + length]
    count = (length - 4) // 12
    cps = struct.unpack_from("<%dI" % (count + 1), plc, 0)
    out = []
    for i in range(count):
        fc = struct.unpack_from("<I", plc, 4 * (count + 1) + 8 * i + 2)[0]
        chars = cps[i + 1] - cps[i]
        if fc & 0x40000000:
            begin = (fc & 0x3FFFFFFF) // 2
            out.append(main[begin:begin + chars].decode("cp1252", "replace"))
        else:
            out.append(main[fc:fc + 2 * chars].decode("utf-16-le", "replace"))
    text = "".join(out)
    text = re.sub(r"\x13[^\x13\x14\x15]*\x14", "", text).replace("\x13", "").replace("\x15", "")     # field codes
    return text.replace("\r\x07", "\n").replace("\x07", " | ").replace("\r", "\n").replace("\x0b", "\n").replace("\x0c", "\n")


def read_ppt(path):
    """PowerPoint 97-2003: walk the records and collect the two kinds of text atom; master slides are skipped."""
    with _ole(path) as ole:
        data = ole.openstream("PowerPoint Document").read()
    out, stack = [], [(0, len(data))]
    while stack:
        at, end = stack.pop()
        while at + 8 <= end:
            version, kind, length = struct.unpack_from("<HHI", data, at)
            body, after = at + 8, at + 8 + length
            if version & 0x000F == 0x000F:
                if kind != 1016:                             # the slide master holds only placeholder wording
                    stack.append((after, end))
                    end, after = min(after, end), body
            elif kind == 4000:
                out.append(data[body:after].decode("utf-16-le", "replace"))
            elif kind == 4008:
                out.append(data[body:after].decode("cp1252", "replace"))
            at = after
    lines = [l for t in out for l in t.replace("\r", "\n").replace("\x0b", "\n").split("\n")
             if l.strip() and l.strip() != "*" and not l.startswith("Click to edit")]
    return "\n".join(lines)


_NS = {"table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0", "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
       "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"}


def _q(prefix, name):
    return "{%s}%s" % (_NS[prefix], name)


def _text_of(element):
    out = [element.text or ""]
    for child in element:
        if child.tag == _q("text", "s"):
            out.append(" " * int(child.get(_q("text", "c"), "1")))
        elif child.tag in (_q("text", "tab"), _q("text", "line-break")):
            out.append(" ")
        else:
            out.append(_text_of(child))
        out.append(child.tail or "")
    return "".join(out)


def _rows(table):
    for row in table.iter(_q("table", "table-row")):
        cells = []
        for cell in row:
            if cell.tag not in (_q("table", "table-cell"), _q("table", "covered-table-cell")):
                continue
            value = " ".join(_text_of(p) for p in cell.findall(_q("text", "p"))).strip()
            cells += [value] * min(int(cell.get(_q("table", "number-columns-repeated"), "1")), 200)
        while cells and not cells[-1]:
            cells.pop()
        yield cells


def read_odf(path, ext):
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    out = []
    if ext == "ods":                  # written the way the Excel reader writes, so the same questions work on it
        for table in root.iter(_q("table", "table")):
            sheet, heads = table.get(_q("table", "name"), "Sheet"), {}
            out.append("Sheet: %s" % sheet)
            for n, cells in enumerate(_rows(table), 1):
                filled = [(c, v) for c, v in enumerate(cells) if v]
                if not filled:
                    continue
                if not heads and len(filled) > 1 and not re.match(r"^[\d.,]+$", filled[0][1]):
                    heads = dict(filled)
                    out.append("Row %d (headings): %s." % (n, " | ".join(heads.values())))
                    continue
                out.append("Sheet %s, row %d: %s." % (sheet, n, " | ".join("%s: %s" % (heads[c], v) if c in heads else v for c, v in filled)))
        return "\n".join(out)
    inside = {p for t in root.iter(_q("table", "table")) for p in t.iter(_q("text", "p"))}
    pages = list(root.iter(_q("draw", "page"))) if ext == "odp" else [root]
    for n, page in enumerate(pages, 1):
        if ext == "odp":
            out.append("Slide %d:" % n)
        for element in page.iter():
            if element.tag == _q("table", "table"):
                out += [" | ".join(cells) + "." for cells in _rows(element) if cells]
            elif element.tag in (_q("text", "p"), _q("text", "h")) and element not in inside:
                line = _text_of(element).strip()
                if line:
                    out.append(line)
    return "\n".join(out)


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"       # a second copy of text boxes


def _words(element):
    out = []
    for child in element:
        if child.tag == _W + "t":
            out.append(child.text or "")
        elif child.tag in (_W + "tab", _W + "br", _W + "cr"):
            out.append(" ")
        elif child.tag != _FALLBACK:
            if child.tag == _W + "p" and out:
                out.append(" ")
            out.append(_words(child))
    return "".join(out)


def _body(element, out):
    """Paragraphs and tables in reading order; a table row stays one line, so figures keep their column."""
    for child in element:
        if child.tag == _W + "p":
            line = _words(child).strip()
            if line:
                style = child.find(_W + "pPr/" + _W + "pStyle")
                level = re.match(r"(?i)heading\s*(\d)", style.get(_W + "val", "")) if style is not None else None
                out.append(("#" * int(level.group(1)) + " " + line) if level else line)
        elif child.tag == _W + "tbl":
            for row in child.iter(_W + "tr"):
                cells = [_words(c).strip() for c in row.findall(_W + "tc")]
                if any(cells):
                    out.append(" | ".join(cells) + ".")
        elif child.tag != _FALLBACK:
            _body(child, out)


def read_docx(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        parts = (sorted(n for n in names if re.match(r"word/header\d*\.xml$", n)) + ["word/document.xml"]
                 + sorted(n for n in names if re.match(r"word/(footer\d*|footnotes|endnotes|comments)\.xml$", n)))
        out, seen = [], set()
        for name in parts:
            block = []
            _body(ET.fromstring(z.read(name)), block)
            text = "\n".join(block)
            if not text or text in seen:
                continue
            seen.add(text)
            if name == "word/comments.xml":
                text = "Reviewer comments:\n" + text
            out.append(text)
    return "\n".join(out)


class Reader:
    def __init__(self, file_path, ext, loader, depth=0):
        self.file_path, self.ext, self.loader, self.depth = file_path, ext, loader, depth

    def _member(self, name, data):
        """One file from inside a zip or an email, read by the same loader as an ordinary attachment."""
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if ext in ("zip", "rar", "7z", "gz", "tar", "exe", "dll"):
            raise ValueError("archives and programs inside an archive are not opened")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "member." + (ext or "txt"))
            with open(path, "wb") as f:
                f.write(data)
            docs = self.loader.load("member." + (ext or "txt"), mimetypes.guess_type(path)[0] or "application/octet-stream", path)
        text = "\n".join(d.page_content for d in docs)
        if text.count("\x00") > 3 or text.count("\ufffd") > len(text) // 20 + 5:
            raise ValueError("not a readable document")
        return text

    def _zip(self):
        out, unread, total = [], [], 0
        with zipfile.ZipFile(self.file_path) as z:
            members = [m for m in z.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX")]
            if len(members) > MAX_MEMBERS or sum(m.file_size for m in members) > MAX_BYTES:
                raise ValueError("the zip holds too much (%d files); attach the files you need" % len(members))
            for m in members:
                try:
                    out.append("=== File inside the zip: %s ===\n%s" % (m.filename, self._member(m.filename, z.read(m))))
                    total += 1
                except Exception as exc:
                    unread.append("%s (%s)" % (m.filename, str(exc)[:80] or type(exc).__name__))
        if not total:
            raise ValueError("no file in the zip could be read")
        if unread:
            out.insert(0, "NOT READ from this zip: " + "; ".join(unread))
        return "\n\n".join(out)

    def _msg(self):
        with _ole(self.file_path) as ole:
            def get(prefix, tag):
                for kind, coding in (("001F", "utf-16-le"), ("001E", "cp1252")):
                    name = "%s__substg1.0_%s%s" % (prefix, tag, kind)
                    if ole.exists(name):
                        return ole.openstream(name).read().decode(coding, "replace").rstrip("\x00")
                return ""
            body = get("", "1000")
            if not body.strip():                            # some mail holds only the HTML form
                raw = ole.openstream("__substg1.0_10130102").read().decode("utf-8", "replace") if ole.exists("__substg1.0_10130102") else get("", "1013")
                body = _html_text(raw)
            out = ["Subject: " + get("", "0037"), "From: " + get("", "0C1A"), "To: " + get("", "0E04"), "", body]
            date = _msg_date(ole)
            folders = sorted({e[0] for e in ole.listdir() if e[0].startswith("__attach")})
            for folder in folders:
                name = get(folder + "/", "3707") or get(folder + "/", "3704") or "attachment"
                stream = folder + "/__substg1.0_37010102"
                try:
                    if not ole.exists(stream) or self.depth:
                        raise ValueError("not opened")
                    out.append("\n=== Attached to the email: %s ===\n%s" % (name, self._member(name, ole.openstream(stream).read())))
                except Exception as exc:
                    out.append("NOT READ, attached to the email: %s (%s)" % (name, str(exc)[:80]))
        if not "".join(out[4:]).strip():
            raise ValueError("no text was found in this email")
        if date:
            out.insert(3, date)
        return "\n".join(out)

    def _eml(self):
        """A saved email: the decoded headers, one copy of the message (plain text, else the HTML as text), attachments."""
        with open(self.file_path, "rb") as f:
            m = email.message_from_binary_file(f, policy=policy.default)
        body = m.get_body(preferencelist=("plain", "html"))
        text = ""
        if body is not None:
            text = body.get_content()
            if body.get_content_type() == "text/html":
                text = _html_text(text)
        out = ["%s: %s" % (h, m[h]) for h in ("Subject", "From", "To", "Cc", "Date") if m[h]] + ["", text]
        for part in m.iter_attachments():
            name = part.get_filename() or ("message.eml" if part.get_content_type() == "message/rfc822" else "attachment")
            try:
                if self.depth:
                    raise ValueError("not opened")
                data = part.get_content().as_bytes() if part.get_content_type() == "message/rfc822" else part.get_payload(decode=True)
                out.append("\n=== Attached to the email: %s ===\n%s" % (name, self._member(name, data)))
            except Exception as exc:
                out.append("NOT READ, attached to the email: %s (%s)" % (name, str(exc)[:80]))
        if not text.strip() and len(out) <= 6:
            raise ValueError("no text was found in this email")
        return "\n".join(out)

    def load(self):
        if self.ext in ("rar", "7z", "gz", "tar"):
            raise ValueError("." + self.ext + " archives are not supported: unpack it and attach the files, or re-pack as .zip")
        if self.ext == "zip":
            text = self._zip()
        elif self.ext == "eml":
            text = self._eml()
        elif self.ext == "msg":
            text = self._msg()
        elif self.ext == "doc":
            text = read_doc(self.file_path)
        elif self.ext == "docx":
            text = read_docx(self.file_path)
        elif self.ext == "ppt":
            text = read_ppt(self.file_path)
        else:
            text = read_odf(self.file_path, self.ext)
        text = _clean(text)
        if not text:
            raise ValueError("no text was found in this file")
        return [Document(page_content=text, metadata={"source": self.file_path})]
