# -*- coding: utf-8 -*-
"""Spreadsheets too large to send whole: the model writes one SELECT, DuckDB computes it over every row, and the
result travels to the Business Copilot gateway with its query as a source. The database cannot read or write files."""
import os
import re

import pandas as pd

from chatui.utils import sheet_tools

MAX_RESULT_ROWS = 200
_CACHE = {}                      # (path, mtime) -> [(sheet, frame)]
_SUB_TERMS = ["line", "qty", "value", "quantity", "amount", "pcs", "no."]


class TableError(Exception):
    pass


def _frame(raw):
    raw = sheet_tools.trim_to_table(raw)
    if raw.empty or len(raw) < 2:
        return None
    row0 = [str(x).strip().lower() if pd.notna(x) else "" for x in raw.iloc[0]]
    row1 = [str(x).strip().lower() if pd.notna(x) else "" for x in raw.iloc[1]]
    if any(any(t in cell for t in _SUB_TERMS) for cell in row1 if cell):     # two heading rows
        names, group = [], ""
        for i, top in enumerate(row0):
            group = top or group
            sub = row1[i]
            names.append(group + "_" + sub if group and sub else group or sub or "col_%d" % i)
        df = raw.iloc[2:].copy()
    else:
        names = [top or "col_%d" % i for i, top in enumerate(row0)]
        df = raw.iloc[1:].copy()
    seen, clean = {}, []
    for c in names:
        name = re.sub(r"[^0-9A-Za-z_]+", "_", str(c)).strip("_") or "col"
        n = seen.get(name, 0)
        seen[name] = n + 1
        clean.append(name if n == 0 else "%s_%d" % (name, n + 1))
    df.columns = clean
    return sheet_tools.coerce_numeric(sheet_tools.melt_date_columns(df))


def _sheets(path):
    key = (path, os.stat(path).st_mtime_ns)
    if key not in _CACHE:
        out = []
        engine = "calamine" if path.lower().endswith(".xlsb") else None
        for sheet, raw in pd.read_excel(path, sheet_name=None, header=None, engine=engine).items():
            df = _frame(raw)
            if df is not None:
                out.append((str(sheet), df))
        _CACHE[key] = out
    return _CACHE[key]


def _holds(con, table, desc):
    """What the date and category columns contain, so the query is not written blind."""
    out = []
    for d in desc:
        col, kind = d[0], d[1]
        if kind.startswith(("DATE", "TIMESTAMP")):
            low, high = con.execute('SELECT MIN("%s"), MAX("%s") FROM "%s"' % (col, col, table)).fetchone()
            out.append("%s runs from %s to %s" % (col, str(low)[:10], str(high)[:10]))
        elif kind == "VARCHAR":
            values = [r[0] for r in con.execute('SELECT DISTINCT "%s" FROM "%s" WHERE "%s" IS NOT NULL LIMIT 26'
                                                % (col, table, col)).fetchall()]
            if 0 < len(values) <= 25:
                out.append("values in %s: %s" % (col, ", ".join('"%s"' % str(v)[:40] for v in values)))
    return out[:12]


def demand_spans(paths):
    """[(first date, last date)] for each date column of the sales, dispatch or outward tables."""
    spans = []
    for path in paths:
        for sheet, df in _sheets(path):
            if not _DEMAND.search(sheet + " " + os.path.basename(path)) or _RECEIPTS.search(sheet):
                continue
            for col in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].notna().any():
                    spans.append((df[col].min(), df[col].max()))
    return spans


def load(paths, question=""):
    """A locked in-memory database and its description."""
    import duckdb
    con = duckdb.connect(":memory:", config={"enable_external_access": False})
    schema, rows = [], 0
    found = [("file_%d_%s" % (i, re.sub(r"[^0-9A-Za-z_]+", "_", sheet).strip("_") or "sheet"), path, sheet, df)
             for i, path in enumerate(paths) for sheet, df in _sheets(path)]
    use = set(offered([(t, os.path.basename(p)) for t, p, _, _ in found], question))
    for table, path, sheet, df in found:
        if table not in use:
            continue
        con.register(table, df)
        desc = con.execute('DESCRIBE "%s"' % table).fetchall()
        schema.append("Table: %s (Source: %s | Sheet: %s | %d rows)" % (table, os.path.basename(path), sheet, len(df)))
        schema += ["  - %s (%s)" % (d[0], d[1]) for d in desc]
        schema += ["  " + h for h in _holds(con, table, desc)]
        sample = df.head(3).astype(str).values.tolist()
        schema.append("  first rows: %s" % sample)
        rows += len(df)
    if not rows:
        raise TableError("no table with data was found in the spreadsheet(s)")
    return con, "\n".join(schema), rows


PROMPT = ("You are an expert SQL analyst.\nSchema:\n{schema}\n\nQuestion: {question}\n\n"
          "Write ONE DuckDB SELECT query that computes the figures needed to answer this.\n"
          "- Use CAST(col AS DECIMAL(18,2)) for money columns.\n"
          "- A date column may contain text such as 'OPENING': use TRY_CAST(date AS DATE) and filter out nulls when grouping by date.\n"
          "- Table names already contain the month or sheet name.\n"
          "- Group by every column that is not aggregated, and aggregate: never return raw rows.\n"
          "- Stock to be held for a number of days of cover = demand in the period (sales, dispatch or outward quantity, "
          "not receipts or inward) x days of cover / days in the period. Use a sales, dispatch or outward table for it even "
          "if the question names none. Work from SUM totals; never AVG over transaction lines.\n"
          "- Formula: pallets to hold = SUM over categories of (demand of that category in the period * days of cover / "
          "days in the period / cases per pallet of that category). Every one of these factors must appear in the query.\n"
          "- Pallets or space per site: one row per site, with the total across categories in one column (convert each "
          "category first, then SUM).\n"
          "- When you total transaction rows without filtering to a period, add MIN and MAX of the date as columns, so "
          "the period covered is stated.\n"
          "- A financial year written 2018-19 runs from 1 April 2018 to 31 March 2019. Filter to the period asked for.\n"
          "- Prefer one summary table that already has the columns needed over joining tables. Never join two tables of "
          "transaction lines.\n"
          "- Use only the factors the question states. Never assume cases per pallet, days of cover, rates or prices; if "
          "one is not stated, return the totals without it. Do not output text columns of your own.\n"
          "- Output only the SQL. No markdown.\n{error}")


def clean_sql(reply):
    sql = re.sub(r"(?s)<think>.*?</think>", "", reply or "")
    sql = re.sub(r"```(?:sql)?", "", sql).strip()
    sql = re.sub(r"(?m)^\s*--.*$", "", sql).strip().rstrip(";").strip()
    if not re.match(r"(?i)(select|with)\b", sql) or ";" in sql:
        raise TableError("only one SELECT statement is allowed")
    return sql


def reads_a_table(sql, con):
    """A SELECT of typed-in text or numbers would otherwise pass as a figure 'calculated from the files'."""
    names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)                       # a table named inside a text value is not read
    return any(re.search(r'(?i)\b(?:from|join)\s+"?%s(?![0-9A-Za-z_])' % re.escape(n), sql) for n in names)


_PLAIN_NUMBERS = {0.0, 1.0, 12.0, 100.0}       # counting, months in a year, percent


def unstated_numbers(sql, question):
    """Numbers typed into the query that the question never gave: assumed factors. Dates, years, rounding places and
    number formats are not factors."""
    body = re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"", " ", sql)
    body = re.sub(r"(?i)\b(?:decimal|numeric)\s*\([^)]*\)", " ", body)
    body = re.sub(r"(?i)\blimit\s+\d+", " ", body)
    body = re.sub(r",\s*[0-6]\s*\)", ")", body)                          # ROUND(x, 2)
    given = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", question))}
    extra = []
    for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", body):
        v = float(n)
        if v not in given and v not in _PLAIN_NUMBERS and not (v.is_integer() and 1900 <= v <= 2100) and n not in extra:
            extra.append(n)
    return extra


_COVER = re.compile(r"(?i)\b(?:stock|inventory)[ -]cover\b|\bdays?\b[^.?]{0,20}\b(?:of )?(?:cover|stock|inventory)\b")
_RECEIPTS = re.compile(r"(?i)inward|receipt|(?<![a-z])grn(?![a-z])")
_DEMAND = re.compile(r"(?i)outward|sales|dispatch|despatch")


def offered(names, question):
    """The (table name, file name) pairs the query may use. Stock for days of cover is worked from demand, so what came
    in is not offered when what went out is there, unless the question asks about receipts."""
    if not _COVER.search(question) or _RECEIPTS.search(question):
        return [n for n, _ in names]
    def receipts(table, source):
        both = table + " " + source
        return bool(_RECEIPTS.search(table) or (_RECEIPTS.search(source) and not _DEMAND.search(table)))
    demand = any(_DEMAND.search(t + " " + f) and not receipts(t, f) for t, f in names)
    return [t for t, f in names if not (demand and receipts(t, f))]


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if v != v else str(int(v)) if v.is_integer() else str(round(v, 2))
    return str(v).replace("|", "/")


def calculate(paths, question, generate):
    """generate(prompt) -> model text. Returns {text, sql, rows, truncated, tables}; raises TableError."""
    con, schema, rows = load(paths, question)
    error, sql = "", ""
    for attempt in (1, 2, 3):
        try:
            sql = ""
            sql = clean_sql(generate(PROMPT.format(schema=schema, question=question, error=error)))
            if not reads_a_table(sql, con):
                raise TableError("the query reads none of the tables, so it calculates nothing from the files")
            extra = unstated_numbers(sql, question)
            if extra:
                raise TableError("the query uses %s, which the question does not state. Use only stated factors"
                                 % ", ".join(extra))
            cur = con.execute(sql)
            heads = [d[0] for d in cur.description]
            result = cur.fetchmany(MAX_RESULT_ROWS + 1)
            if not result:
                raise TableError("the query returned no rows")
            break
        except Exception as exc:
            print("[Tables] attempt %d failed: %s" % (attempt, str(exc)[:200]))
            error = ("Your previous query:\n%s\nfailed: %s. Write a corrected query. If a column does not exist in that "
                     "table, use only the columns listed for it." % (sql[:1500], str(exc)[:300]))
    else:
        raise TableError("no working query could be built over %s rows. Name the column headings you mean, or ask a "
                         "narrower question" % format(rows, ","))
    truncated = len(result) > MAX_RESULT_ROWS
    lines = [" | ".join(heads)] + [" | ".join(_cell(v) for v in r) for r in result[:MAX_RESULT_ROWS]]
    return {"text": "\n".join(lines), "sql": " ".join(sql.split()), "rows": rows, "truncated": truncated,
            "heads": heads, "cells": [[_cell(v) for v in r] for r in result[:MAX_RESULT_ROWS]]}
