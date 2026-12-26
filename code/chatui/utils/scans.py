# -*- coding: utf-8 -*-
"""Second reading of scanned PDF pages by GLM-OCR through the local Business Copilot gateway.

The first reader (Tesseract) stays as the cross-check. Page pictures go only to the gateway on this machine, in hosted
mode too. Needs only BC_GATEWAY_URL and BC_GATEWAY_TOKEN, so it can be copied to the standalone app as it is.
The note wording matches bc-bridge/bc_readers.py: the gateway's trust receipt looks for "[Scanned page N: ...]"."""
import base64
import json
import os
import re
import subprocess

import requests

MAX_SCAN_PAGES = 30                  # second readings per file
OWN_TEXT = 40                        # a picture page with less text of its own than this is a scan


def picture_pages(path):
    """Numbers (from 1) of the pages that hold a picture. Empty if that cannot be told."""
    try:
        out = subprocess.run(["pdfimages", "-list", path], capture_output=True, timeout=180,
                             check=True).stdout.decode("utf-8", errors="ignore")
    except (OSError, subprocess.SubprocessError):
        return set()
    return {int(p[0]) for p in (line.split() for line in out.split("\n")[2:]) if p and p[0].isdigit()}


def covered_pages(path, count):
    """Numbers of the pages that one picture covers almost entirely: a scan, even if the scanner app hid its own text
    behind it (Adobe Scan and others). Empty if that cannot be told."""
    try:
        def run(*a):
            return subprocess.run(list(a), capture_output=True, timeout=180, check=True).stdout.decode("utf-8", "ignore")
        sizes = {int(n): float(w) * float(h) for n, w, h in
                 re.findall(r"Page\s+(\d+) size:\s+([\d.]+) x ([\d.]+)", run("pdfinfo", "-f", "1", "-l", str(count), path))}
        found = set()
        for p in (line.split() for line in run("pdfimages", "-list", path).split("\n")[2:]):
            if len(p) > 13 and p[2] == "image" and float(p[12]) > 0 and float(p[13]) > 0:
                area = int(p[3]) / float(p[12]) * 72 * int(p[4]) / float(p[13]) * 72
                if area >= 0.8 * sizes.get(int(p[0]), float("inf")):
                    found.add(int(p[0]))
        return found
    except (OSError, subprocess.SubprocessError, ValueError):
        return set()


def only_first(first, second):
    """Lines the first reader has and the second dropped (a title, a footer). A line counts as dropped when it holds at
    least three words and fewer than half of them appear anywhere in the second reading."""
    def words(s):
        return re.findall(r"[a-z]{3,}", s.lower())
    seen = set(words(second))
    out = []
    for line in first.split("\n"):
        line = " ".join(line.split())
        w = words(line)
        if len(w) >= 3 and sum(x in seen for x in w) * 2 < len(w) and line not in out:
            out.append(line)
    return out[:15]


def gateway_ocr(png):
    """PNG bytes -> text. The gateway is on this machine, so no proxy is used."""
    url = os.environ.get("BC_GATEWAY_URL", "http://host.docker.internal:8090").rstrip("/")
    with requests.Session() as session:
        session.trust_env = False
        r = session.post(url + "/api/ocr", json={"image": base64.b64encode(png).decode("ascii")},
                         headers={"Authorization": "Bearer " + os.environ.get("BC_GATEWAY_TOKEN", "").strip()},
                         timeout=320, allow_redirects=False)
    r.raise_for_status()
    return r.json()["text"]


def _numbers(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text or "")
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _compare(first, second):
    """Note for the top of a scanned page."""
    a, b = _numbers(first), _numbers(second)
    only = lambda x, y: ", ".join(sorted(x - y, key=lambda v: (len(v), v))[:15]) or "none"
    if not first.strip():
        return "read by one reader only, so its figures are not cross-checked"
    if a == b:
        return "read by two readers, which agree on the figures"
    return ("read by two readers that do NOT agree on every figure; check these against the page. "
            "Second reader only: %s. First reader only: %s" % (only(b, a), only(a, b)))


MAX_FIELD_PAGES = 10                 # third readings per file: about 40 s a page
FIELD_PROMPT = ("This is a scanned page. If it is a form, write one line 'label: value' for every printed label, giving "
                "what is written in that label's OWN cell. If the cell is empty write BLANK. Never take a value from a "
                "neighbouring cell. Copy letters and digits exactly. No headings, no section names. In a table of items, the item's own text is the label; never write column names such as Particulars or "
                "Status. If the page has no labelled fields, give an empty list.")
# The model has put every pair on one line, so the shape is enforced, not only asked for.
FIELD_SHAPE = {"type": "object", "required": ["fields"], "properties": {"fields": {"type": "array", "items": {
    "type": "object", "required": ["label", "value"],
    "properties": {"label": {"type": "string"}, "value": {"type": "string"}}}}}}


def field_lines(content):
    """One 'label: value' line per field. Raises ValueError if the reply is not the shape asked for."""
    try:
        rows = json.loads(content)["fields"]
        one = lambda v: " ".join(str(v).split())
        return "\n".join("%s: %s" % (one(r["label"]).rstrip(" :"), one(r["value"]) or "BLANK") for r in rows)
    except (KeyError, TypeError, json.JSONDecodeError):
        raise ValueError("BAD_FIELD_READING")


def model_fields(png):
    """The main local model's field-by-field reading. The model is on this machine (Ollama)."""
    url = "http://%s:%s" % (os.environ.get("LOCAL_LLM_HOST", "host.docker.internal"), os.environ.get("LOCAL_LLM_PORT", "11434"))
    with requests.Session() as session:
        session.trust_env = False
        r = session.post(url + "/api/chat", json={
            "model": os.environ.get("BC_FIELD_MODEL", "qwen4-wb:latest"), "stream": False, "think": False,
            "format": FIELD_SHAPE, "options": {"temperature": 0, "num_predict": 3000},
            "messages": [{"role": "user", "content": FIELD_PROMPT, "images": [base64.b64encode(png).decode("ascii")]}]},
            timeout=900, allow_redirects=False)
    r.raise_for_status()
    out = r.json()
    if out.get("done_reason") == "length":
        raise ValueError("PAGE_TOO_LONG")
    return field_lines(out["message"]["content"])


def _tokens(s):
    """Words, whole numbers and the marks that change a value, in order. Thousands commas go; decimal points stay. A
    minus before or after a figure, and a figure in brackets (accounts), are all read as negative."""
    s = re.sub(r"(?<=\d),(?=\d)", "", (s or "").lower()).replace("\u2212", "-")
    s = re.sub(r"\(\s*(\d+(?:\.\d+)?)\s*(%?)\s*\)", r" -\1\2 ", s)
    s = re.sub(r"(?<![a-z0-9.-])(\d+(?:\.\d+)?)-(?![a-z0-9])", r" -\1 ", s)
    return re.findall(r"(?<![a-z0-9])-\d+(?:\.\d+)?|\d+(?:\.\d+)?|[a-z]+|[%<>+\u20b9$\u20ac\u00a3]", s)


def _same_value(value, rest, labels):
    """True only if the text after a label is exactly that value, or the value followed by the next label."""
    next_label = lambda left: not left or any(left[:len(x)] == x for x in labels)
    v, r = _tokens(value), _tokens(rest)
    if not value:
        return next_label(r)
    if not v:                                          # a tick or a dash: compare as written
        return " ".join(value.split()) == " ".join(rest.split())
    return r[:len(v)] == v and next_label(r[len(v):])


def _label_pattern(label):
    words = re.findall(r"[A-Za-z0-9]+", label)
    return re.compile(r"(?i)(?<![A-Za-z])" + r"[^A-Za-z0-9]*".join(map(re.escape, words)) + r"(?![A-Za-z])")


def _column_pairs(pairs, lines):
    """Pairs whose label is a column heading: repeated in the field reading, but printed once, at the end of a line."""
    names = [tuple(_tokens(label)) for _, label, _ in pairs]
    found = []
    for pair, name in zip(pairs, names):
        if not name or names.count(name) < 2:
            continue
        hits = [(line, m) for line in lines for m in _label_pattern(pair[1]).finditer(line)]
        if len(hits) == 1 and not hits[0][0][hits[0][1].end():].strip(" :|.*"):
            found.append(pair)
    return found


def field_differences(reading, fields):
    """(fields compared, [differences], table fields, [(label, value, status)] in the order read).
    reading: the second reader's page text. fields: 'label: value' lines."""
    pairs, listed = [], []
    split = []
    for line in fields.split("\n"):
        # a model may still write table rows as "Particulars: item Status: NA"
        row = re.findall(r"Particulars:\s*(.*?)\s+Status:\s*(.*?)(?=\s+Particulars:|$)", line)
        split += ["%s: %s" % r for r in row] if row else [line]
    for index, line in enumerate(split):
        line = line.strip().strip("-*| ")
        label, sep, value = line.partition(":")
        # a question is often written with its answer after it and no colon
        asked = re.match(r"^(.*\?|.*\b[A-Z]{3,}\.)\s+([^\s:].*)$", line)
        if asked and (not sep or len(asked.group(1)) < len(label)):
            label, sep, value = asked.group(1), ":", asked.group(2)
        label, value = label.strip(" *"), value.strip(" *|")
        if sep and re.search(r"[A-Za-z]{2}", label) and not re.match(r"(?i)(particulars|status)$|.*\bDEPT\b", label):
            pairs.append((index, label, "" if value.upper() in ("BLANK", "") else value))
        elif sep and label and not re.match(r"(?i)(particulars|status)$|.*\bDEPT\b", label):
            listed.append((index, label, value, "not cross-checked"))
    labels = [t for t in (_tokens(a) for _, a, _ in pairs) if t]
    lines = reading.split("\n")
    used, differ, tabled = [], [], 0
    columns = _column_pairs(pairs, lines)
    column_of = {}                                       # row's index -> the column value that shares its line
    for index, label, value in columns:
        before = [p for p in pairs if p[0] < index and p not in columns]
        if before and value:
            column_of[before[-1][0]] = (index, value)
    seen_on_row, unchecked_columns = set(), 0
    plain = [p for p in pairs if p not in columns]
    for index, label, value in sorted(plain, key=lambda p: -len(p[1])):          # longest label claims its place first
        pattern = _label_pattern(label)
        hit = next(((n, m) for n, line in enumerate(lines) for m in pattern.finditer(line)
                    if not any(n == k and m.start() < end and start < m.end() for k, start, end in used)), None)
        shown = lambda v: "'%s'" % v if v else "blank"
        if not hit:
            differ.append("%s: one reader has %s, the other does not show this label" % (label, shown(value)))
            listed.append((index, label, value, "UNCONFIRMED: the page reading does not show this label"))
            continue
        n, m = hit
        used.append((n, m.start(), m.end()))
        if lines[n].lstrip().startswith("|") or "<td" in lines[n]:
            tabled += 1                              # a table row is not a form field: cells are not compared here
            listed.append((index, label, value, "table, not cross-checked"))
            continue
        rest = re.sub(r"^[\s:?.=_|*)\]]+", "", lines[n][m.end():]).strip()   # drops a question's "?", keeps a minus sign
        if not rest and value:                       # the value may sit on the next line
            rest = next((x.strip() for x in lines[n + 1:n + 3] if x.strip()), "")
        shared = False
        if index in column_of:
            column_index, column_value = column_of[index]
            cut = re.sub(r"(?i)(?:^|[\s|]+)" + re.escape(column_value) + r"[\s.|]*$", "", rest)
            if cut != rest:
                rest, shared = cut.strip(), True
                seen_on_row.add(column_index)
        if not _same_value(value, rest, labels):
            differ.append("%s: %s or %s" % (label, shown(rest[:90]), shown(value)))
            listed.append((index, label, value, "UNCONFIRMED: the page reading has %s" % shown(rest[:90])))
        else:
            listed.append((index, label, value,
                           "same value; column not cross-checked" if shared else "two readers agree"))
    for index, label, value in columns:
        if not value or index in seen_on_row:
            unchecked_columns += 1
            listed.append((index, label, value, "column, not cross-checked"))
        else:
            differ.append("%s: '%s' is not on the same line in the page reading" % (label, value))
            listed.append((index, label, value, "UNCONFIRMED: the page reading does not show this on the line"))
    return len(pairs) - tabled - unchecked_columns, differ, tabled, [row[1:] for row in sorted(listed)]


def check_fields(scanned, third=None):
    """scanned: [(page body from second_reading, png)]. Adds the fields the readers disagree on to each page's note.
    Run after all second readings, so the two models are loaded once each."""
    out = []
    for count, (body, png) in enumerate(scanned):
        head, _, text = body.partition("\n")
        extra, listed = "", []
        if count >= MAX_FIELD_PAGES:
            extra = "Fields on this page were not cross-checked (over %d scanned pages)" % MAX_FIELD_PAGES
        else:
            try:
                reading = (third or model_fields)(png)
                compared, differ, tabled, listed = field_differences(text.split("\n\n[Lines only the first reader")[0], reading)
                if differ:
                    extra = ("Treat these fields as UNCONFIRMED and check them against the page: " + "; ".join(differ[:12])
                             + (" (and %d more)" % (len(differ) - 12) if len(differ) > 12 else ""))
                elif compared:
                    extra = "%d labelled fields read the same by two readers" % compared
                if tabled:
                    extra += (". " if extra else "") + "Table cells were not cross-checked"
                if any("column" in row[2] for row in listed):
                    extra += (". " if extra else "") + "Which column a value sits in was not cross-checked"
            except Exception as exc:
                print("[OCR] field check failed: %s" % type(exc).__name__)
                extra = "Fields on this page were not cross-checked, so check each value against its label"
        if listed:
            # one line a field, in the shape the gateway lists from (field_listing_v1_0); the status shows both readings
            clean = lambda v: " ".join(v.split()).replace("||", "/")
            text += "\n\n[Field-by-field reading of this page:]\n" + "\n".join(
                "%s: %s || %s" % (clean(a), clean(v) or "BLANK", clean(c)) for a, v, c in listed) + "\n[End of field reading]"
        if extra:
            extra = extra.replace("[", "(").replace("]", ")").replace("\n", " ")
            if "UNCONFIRMED" in extra or "cross-checked" in extra:
                head = head.replace("which agree on the figures", "which match on figures only")
            head = head[:-1] + " " + extra + ".]"
        out.append(head + "\n" + text)
    return out


def second_reading(number, first, png, count, ocr=None):
    """The page's text with its note on top. number: page number from 1. count: scanned pages before this one."""
    second, note = "", ""
    if count >= MAX_SCAN_PAGES:
        note = "read by one reader only (over %d scanned pages), so check its figures" % MAX_SCAN_PAGES
    else:
        try:
            second = (ocr or gateway_ocr)(png()).strip()
        except Exception as exc:                       # never fail the file over the second reading
            print("[OCR] second reading of page %d failed: %s" % (number, type(exc).__name__))
            note = "the second reader was not available, so check its figures against the page"
        size = len(" ".join(first.split()))                 # a hidden text layer is padded with spaces
        if not note and (not second or (size > 200 and len(second) < size // 2) or len(second) > 4 * size + 2000):
            note = "the second reader's result looked incomplete or too long and was not used; check the figures"
            second = ""
    if second:
        note = _compare(first, second)
        dropped = only_first(first, second)
        if dropped:
            second += "\n\n[Lines only the first reader found, not checked:]\n" + "\n".join(dropped)
    return "[Scanned page %d: %s.]\n%s" % (number, note, second or first or "(no text on this page)")
