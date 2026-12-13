# -*- coding: utf-8 -*-
"""Sizing factors stated in the attached documents, for the spreadsheet query.

The query writer sees only the question, while days of cover and cases per pallet are usually written in the tender.
A local model reads the lines that mention them; code keeps a factor only if the quoted sentence really is in the file
and holds that number. Two different values for one factor are reported, never silently picked between."""
import re

_WANTS = re.compile(r"(?i)\b(?:proposal|pallets?|space|sizing|size|capacity)\b")
_LINE = re.compile(r"(?i)pallet|stock|inventory|cover|cases?\b|\bdays\b|financial year|\bFY\b|volume")
MAX_CHARS = 24000

PROMPT = ("The lines below come from a tender. List only the factors needed to size a warehouse that are STATED in them: "
          "days of stock cover, cases per pallet (one line per product, naming the product in FACTOR), days in a year, the period "
          "the volumes are for.\n"
          "One line each, exactly:\nFACTOR | NUMBER | the sentence or row it is stated in, copied word for word\n"
          "Do not work anything out. Do not add a factor that is not written. If none, write NONE.\n\n{text}")


def wanted(question):
    return bool(_WANTS.search(question))


def _flat(s):
    return " ".join(str(s).split()).lower()


def relevant_lines(text):
    lines = text.split("\n")
    keep = set()
    for i, line in enumerate(lines):
        if _LINE.search(line):
            keep.update(range(max(0, i - 1), min(len(lines), i + 2)))
    return "\n".join(lines[i] for i in sorted(keep) if lines[i].strip())[:MAX_CHARS]


def verified(reply, text):
    """[(factor, number, quote)] from the model's reply whose quote is in the text and holds the number."""
    out, source = [], _flat(text)
    for line in (reply or "").split("\n"):
        parts = [p.strip().strip('"*- ') for p in line.split("|", 2)]
        if len(parts) != 3:
            continue
        factor, number, quote = parts
        number = number.replace(",", "")
        if not re.fullmatch(r"\d+(?:\.\d+)?|(?:FY ?)?\d{4}[-/]\d{2,4}", number):
            continue
        if len(quote) < 8 or _flat(quote) not in source:
            continue
        if not re.search(r"(?<![\d.])%s(?![\d])" % re.escape(number), quote.replace(",", "")):
            continue
        if (_key(factor), number, _flat(quote)) not in [(_key(f), n, _flat(q)) for f, n, q in out]:
            out.append((factor, number, " ".join(quote.split())[:200]))
    return out


def _key(factor):
    """'Cases per pallet (ORSL)' and 'cases per pallet ORSL' are the same factor."""
    return " ".join(sorted(re.findall(r"[a-z0-9]+", factor.lower())))


def find(documents, generate):
    """documents: [(name, text)]. Returns [(factor, number, quote, file name)]."""
    found = []
    for name, text in documents:
        part = relevant_lines(text)
        if part:
            found += [f + (name,) for f in verified(generate(PROMPT.format(text=part)), text)]
    return found


def for_query(question, found):
    """(question with the verified factors, clashes). Where a file gives two values, the one it states more often is
    used and reported. A tie is not settled by code: if it is a pallet factor, no pallet factor is passed on, so that
    nothing is computed on a partial set."""
    seen = {}
    for factor, number, quote, _ in found:
        seen.setdefault(_key(factor), {}).setdefault(number, set()).add(_flat(quote))
    chosen, clashes, tied, done = {}, [], False, set()
    for factor, number, _, _ in found:
        k = _key(factor)
        if k in done:
            continue
        done.add(k)
        counts = sorted(((len(q), n) for n, q in seen[k].items()), reverse=True)
        if len(counts) > 1:
            every = " and ".join(sorted(seen[k]))
            if counts[0][0] > counts[1][0]:
                clashes.append("%s: the documents say %s. %s is stated most often and was used" % (factor, every, counts[0][1]))
            else:
                clashes.append("%s: the documents say %s. Neither was used" % (factor, every))
                tied = tied or "pallet" in k
                continue
        chosen[k] = (factor, counts[0][1])
    clear = ["%s: %s" % (f, n) for k, (f, n) in chosen.items() if not (tied and "pallet" in k)]
    if tied:
        clashes.append("No pallet figures were calculated, because a pallet factor is unsettled")
    if not clear:
        return question, clashes
    return (question + "\nFactors stated in the attached documents (use these for the calculation, and no others):\n- "
            + "\n- ".join(clear)), clashes


_PER_PALLET = re.compile(r"(?i)(\d{1,4})\s*(?:cases?|cs|cartons?)\s*(?:per|/|a|on a|in a)\s*(?:one\s+)?pallet")

_PALLET_HOLDS = re.compile(r"(?i)\b(?:cases?|cartons?)\s*(?:per|/)\s*pallet\s*(?:=|:|of|is)\s*(\d{1,4})")


def other_values(documents, found):
    """Cases-per-pallet figures written in the documents that are not among the factors used. Plain text search, so
    that a second value the model did not list is still put in front of the reader."""
    used = {n for f, n, _, _ in found if "pallet" in f.lower()}
    extra = []
    for name, text in documents:
        for m in list(_PER_PALLET.finditer(text)) + list(_PALLET_HOLDS.finditer(text)):
            if used and m.group(1) not in used:
                extra.append((m.group(1), name))
    return ["%s also mentions %s cases per pallet, which was not used" % (name, n) for n, name in dict.fromkeys(extra)]


def period_line(question, spans, found):
    """When a days-of-cover sizing names no year anywhere, the latest full April-March year the data covers.
    spans: [(first date, last date)] of the demand tables. Returns (line for the query, note) or (None, None)."""
    if re.search(r"\b20\d\d\b", question) or not any("cover" in f.lower() or "days" in f.lower() for f, _, _, _ in found):
        return None, None
    best = None
    for first, last in spans:
        for year in range(last.year, first.year - 1, -1):          # financial year starting 1 April of `year`
            if (first.year, first.month) <= (year, 4) and (last.year, last.month) >= (year + 1, 3):
                best = max(best or year, year)
                break
    if best is None:
        return None, None
    days = 366 if (best + 1) % 4 == 0 else 365
    return ("Period to use: 1 April %d to 31 March %d, which is %d days." % (best, best + 1, days),
            "CHECK THIS. No period was stated, so the latest full financial year in the data was used: April %d to March %d."
            % (best, best + 1))


def notes(found, clashes):
    out = ["Sizing factor taken from %s: %s = %s. Its words: \"%s\"" % (src, f, n, q) for f, n, q, src in found]
    out += ["CHECK THIS. %s." % c for c in clashes]
    return out
