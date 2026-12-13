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
        for sheet, raw in pd.read_excel(path, sheet_name=None, header=None).items():
            df = _frame(raw)
            if df is not None:
                out.append((str(sheet), df))
        _CACHE[key] = out
    return _CACHE[key]


def load(paths):
    """A locked in-memory database and its description."""
    import duckdb
    con = duckdb.connect(":memory:", config={"enable_external_access": False})
    schema, rows = [], 0
    for i, path in enumerate(paths):
        for sheet, df in _sheets(path):
            table = "file_%d_%s" % (i, re.sub(r"[^0-9A-Za-z_]+", "_", sheet).strip("_") or "sheet")
            con.register(table, df)
            desc = con.execute('DESCRIBE "%s"' % table).fetchall()
            schema.append("Table: %s (Source: %s | Sheet: %s | %d rows)" % (table, os.path.basename(path), sheet, len(df)))
            schema += ["  - %s (%s)" % (d[0], d[1]) for d in desc]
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
          "- Output only the SQL. No markdown.\n{error}")


def clean_sql(reply):
    sql = re.sub(r"(?s)<think>.*?</think>", "", reply or "")
    sql = re.sub(r"```(?:sql)?", "", sql).strip()
    sql = re.sub(r"(?m)^\s*--.*$", "", sql).strip().rstrip(";").strip()
    if not re.match(r"(?i)(select|with)\b", sql) or ";" in sql:
        raise TableError("only one SELECT statement is allowed")
    return sql


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if v != v else str(int(v)) if v.is_integer() else str(round(v, 2))
    return str(v).replace("|", "/")


def calculate(paths, question, generate):
    """generate(prompt) -> model text. Returns {text, sql, rows, truncated, tables}; raises TableError."""
    con, schema, rows = load(paths)
    error = ""
    for attempt in (1, 2):
        try:
            sql = clean_sql(generate(PROMPT.format(schema=schema, question=question, error=error)))
            cur = con.execute(sql)
            heads = [d[0] for d in cur.description]
            result = cur.fetchmany(MAX_RESULT_ROWS + 1)
            if not result:
                raise TableError("the query returned no rows")
            break
        except Exception as exc:
            print("[Tables] attempt %d failed: %s" % (attempt, str(exc)[:200]))
            error = "Your previous query failed: %s. Fix it." % str(exc)[:300]
    else:
        raise TableError("no working query could be built over %s rows. Name the column headings you mean, or ask a "
                         "narrower question" % format(rows, ","))
    truncated = len(result) > MAX_RESULT_ROWS
    lines = [" | ".join(heads)] + [" | ".join(_cell(v) for v in r) for r in result[:MAX_RESULT_ROWS]]
    return {"text": "\n".join(lines), "sql": " ".join(sql.split()), "rows": rows, "truncated": truncated}
