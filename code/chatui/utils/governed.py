# -*- coding: utf-8 -*-
"""Every answer the user sees comes from the Business Copilot gateway, which runs the same checks as the chat app.

The Workbench only gathers material: the whole text of the attached files and, for spreadsheets too large to send, a
calculated result with its query. If the gateway cannot be reached the user gets an error. There is no other way to an
answer: nothing here generates one locally."""
import base64
import json
import os
import re
import threading

import requests

from chatui.utils import database, factors, hosted, readers, tables

GATEWAY = os.environ.get("BC_GATEWAY_URL", "http://host.docker.internal:8090").rstrip("/")
OLLAMA = "http://%s:%s" % (os.environ.get("LOCAL_LLM_HOST", "host.docker.internal"), os.environ.get("LOCAL_LLM_PORT", "11434"))
READ_TIMEOUT = 3600              # long files have taken 9-18 minutes; a single step may be silent for a while
LARGE_SHEET_CHARS = 150000       # a spreadsheet longer than this is calculated, not sent whole
ONE_AT_A_TIME = threading.Lock() # one GPU
_FILE_WORDS = re.compile(r"\b(?:documents?|files?|attach\w*|upload\w*|spread ?sheets?|sheets?|rfp|rfq|agreement|contract|"
                         r"tender|proposal|report|data|summari[sz]e|summary)\b", re.I)


class GatewayError(Exception):
    """Shown to the user as it is written."""


def token():
    value = os.environ.get("BC_GATEWAY_TOKEN", "").strip()
    if not value:
        raise GatewayError("The checking service token is not set. Add the secret BC_GATEWAY_TOKEN in AI Workbench "
                           "(Project > Environment > Secrets) and restart the project. No answer was produced.")
    return value


def local_generate(model, prompt, num_predict, temperature=0.0):
    """For routing and SQL only: this text is never shown as an answer."""
    r = requests.post(OLLAMA + "/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False, "think": False,
                            "options": {"temperature": temperature, "num_predict": num_predict}}, timeout=900)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def route(model, question, paths):
    """'chat' (no files), 'docs' (files) or 'data' (files and figures). When in doubt the files are sent."""
    if not paths:
        return "chat"
    names = [os.path.basename(p) for p in paths]
    stems = {w for n in names for w in re.findall(r"[a-z]{4,}", os.path.splitext(n)[0].lower())}
    low = question.lower()
    mentions = bool(_FILE_WORDS.search(low)) or any(re.search(r"\b%s\b" % w, low) for w in stems)
    prompt = ("You are a router. The user has attached these files: %s.\nPick one word for the question:\n"
              "data = needs numbers, totals, calculations or comparisons from the files\n"
              "docs = about the content of the files\n"
              "chat = clearly nothing to do with the files (general knowledge, small talk)\n\n"
              "Question: %s\nWord:" % (", ".join(names), question[:2000]))
    try:
        answer = local_generate(model, prompt, 6).lower()
    except Exception as exc:
        print("[Router] classifier failed (%s); the files will be sent" % exc)
        return "docs"
    choice = next((w for w in ("data", "docs", "chat") if w in answer), "docs")
    if choice == "chat" and mentions:
        choice = "docs"
    print("[Router] → %s" % choice)
    return choice


def _source(n, name, text):
    name = re.sub(r'[<>"\r\n]+', " ", name)
    text = re.sub(r"(?i)<(/?)(source|context)\b", r"‹\1\2", text)       # a file must not close the wrapper
    return '<source id="%d" name="%s">\n%s\n</source>' % (n, name, text)


def gather(model, question, paths, choice, progress, computed=None):
    """[(name, text)] for the files, and notes about anything not sent. Raises rather than send part of a file."""
    documents, large, notes = [], [], []
    if choice == "chat":
        if paths:
            notes.append("The attached files were not used: the question was judged to be unrelated to them.")
        return documents, notes
    for path in paths:
        name = os.path.basename(path)
        progress("Reading %s" % name)
        try:
            text = database.text_of(path)
        except Exception as exc:
            raise GatewayError("%s could not be read (%s). No answer was produced; remove it or attach it again."
                               % (name, str(exc)[:200]))
        if os.path.splitext(name)[1].lower() in readers.EXCEL and len(text) > LARGE_SHEET_CHARS:
            large.append(path)
        else:
            documents.append((name, text))
    if large:
        names = ", ".join(os.path.basename(p) for p in large)
        ask = question
        if documents and factors.wanted(question):
            progress("Looking for sizing factors in the documents")
            try:
                found = factors.find(documents, lambda p: local_generate(model, p, 800))
                ask, clashes = factors.for_query(question, found)
                notes += factors.notes(found, clashes + factors.other_values(documents, found))
                line, warning = factors.period_line(question, tables.demand_spans(large), found)
                if line:
                    ask += "\n" + line
                    notes.append(warning)
            except Exception as exc:
                print("[Factors] could not be read from the documents (%s)" % exc)
        progress("Calculating from %s" % names)
        try:
            result = tables.calculate(large, ask, lambda p: local_generate(model, p, 1500))
        except Exception as exc:
            if choice == "data":
                raise GatewayError("The figures could not be calculated from %s (%s). No answer was produced."
                                   % (names, str(exc)[:200]))
            notes.append("Not used: %s. These spreadsheets are too large to read whole and no calculation could be "
                         "built from them for this question." % names)
        else:
            text = ("Calculated by code from %s (%s rows), which are too large to send whole, with this query:\n%s\n\n%s"
                    % (names, format(result["rows"], ","), result["sql"], result["text"]))
            if result["truncated"]:
                text += "\n\nONLY THE FIRST %d RESULT ROWS ARE SHOWN; the result is longer." % tables.MAX_RESULT_ROWS
                notes.append("The calculated result was longer than %d rows; only the first %d were used."
                             % (tables.MAX_RESULT_ROWS, tables.MAX_RESULT_ROWS))
            documents.append(("calculated from %s (computed by code)" % names, text))
            if computed is not None and factors.wanted(question) and not result["truncated"]:
                computed.append((result["heads"], result["cells"]))
            notes.append("Spreadsheet calculation: code ran this query over %s rows of %s. Check that it asks what you "
                         "meant: `%s`" % (format(result["rows"], ","), names, result["sql"].replace("`", "'")))
    return documents, notes


# The gateway looks for these first words. The handover text must reach it unchanged.
HANDOVER = ("Summarise and hand over: write a handover document of this whole conversation for someone who has not read "
            "it, under these headings: Summary; Decisions made; Open items; Next steps; Key figures and where each came "
            "from. Use only what is in this conversation. Write \"none\" under a heading with nothing to report.")


def is_external(question):
    """A pasted external answer (External Support Protocol). It goes to the gateway with nothing of ours attached."""
    return bool(re.match(r"\s*EXT-", question or "", re.I))


def history_answer(assistant):
    """An earlier answer as the gateway must see it again, or None for a progress line or an error message. A released
    answer may start with our own warning; it still belongs to the chat (it can hold a request ID)."""
    if not isinstance(assistant, str) or not assistant.strip() or assistant.startswith("\u23f3"):
        return None
    if not assistant.startswith("\u26a0"):
        return assistant
    head, sep, rest = assistant.partition("\n\n")
    released = "**Trust receipt**" in rest or re.search(r"EXT-\d{4}-\d{2}-[A-Z0-9]{2}", rest)
    return rest if sep and released else None


def build_messages(question, history, documents, pictures):
    messages = []
    for turn in history or []:
        user, assistant = (list(turn) + [None, None])[:2]
        if hosted.is_hosted_turn(assistant):
            continue                                     # unchecked figures must not become a source
        if isinstance(user, str) and user.strip():
            messages.append({"role": "user", "content": user})
        if history_answer(assistant):
            messages.append({"role": "assistant", "content": history_answer(assistant)})
    content = question
    if documents:
        content = "<context>\n%s\n</context>\n%s" % ("\n".join(_source(n, *d) for n, d in enumerate(documents, 1)), question)
    latest = {"role": "user", "content": content}
    if pictures:
        latest["images"] = []
        for path in pictures:
            with open(path, "rb") as f:
                latest["images"].append(base64.b64encode(f.read()).decode("ascii"))
    return messages + [latest]


def ask_gateway(model, messages):
    """Yields ('note', text) while the gateway works, then ('answer', text). Raises GatewayError."""
    headers = {"Authorization": "Bearer " + token()}
    content, governed = [], False
    try:
        with requests.post(GATEWAY + "/api/chat", headers=headers, stream=True, timeout=(10, READ_TIMEOUT),
                           json={"model": model, "messages": messages, "stream": True}) as r:
            if r.status_code == 401:
                raise GatewayError("The checking service refused the token. Check the BC_GATEWAY_TOKEN secret. No answer was produced.")
            if r.status_code != 200:
                raise GatewayError("The checking service returned error %d. No answer was produced." % r.status_code)
            for line in r.iter_lines():
                if not line:
                    continue
                item = json.loads(line.decode("utf-8"))
                message = item.get("message") or {}
                if message.get("thinking"):
                    yield "note", message["thinking"].strip()
                if message.get("content"):
                    content.append(message["content"])
                if item.get("done"):
                    governed = bool((item.get("business_copilot") or {}).get("governed"))
    except GatewayError:
        raise
    except requests.ConnectionError:
        raise GatewayError("The Business Copilot checking service cannot be reached. Start the Copilot stack and ask "
                           "again. No answer was produced: nothing is answered without the checks.")
    except (requests.RequestException, ValueError) as exc:
        raise GatewayError("The checking service stopped before finishing (%s). No answer was produced." % type(exc).__name__)
    if not governed or not content:
        raise GatewayError("The checking service did not return a finished, checked answer. No answer was produced.")
    yield "answer", "".join(content)


def safe_markdown(text):
    """Only pictures served by this machine may load: a remote image address would send data out by being shown."""
    local = r"(?:https?://(?:127\.0\.0\.1|localhost)[:/]|data:)"
    text = re.sub(r"!\[([^\]]*)\]\((?!%s)([^)]*)\)" % local, r"[picture not loaded: `\2`]", text)
    return re.sub(r"(?i)<(?=\s*/?\s*(?:img|iframe|script|link|video|audio|source|object|embed|style|svg|meta|form|input)\b)",
                  "&lt;", text)


def untraced_warning(text):
    """The receipt counts numbers it could not trace. That must be seen before the answer, not after it."""
    found = re.search(r"- Numbers: \d+ checked.*?(\d+) not traceable", text)
    if not found or not int(found.group(1)):
        return ""
    return ("\u26a0 **Do not send this as it stands: %s number(s) in it could not be traced to your files or to a "
            "calculation.** See the trust receipt at the end.\n\n" % found.group(1))


MAX_TABLE_ROWS = 40


def with_computed_table(text, computed):
    """The long-document writer can leave out figures that code calculated (seen: two sites of three). Code puts the
    whole result into the answer, above the trust receipt. A refused or fixed reply gets no table."""
    at = text.rfind("**Trust receipt**")
    if at < 0 or "I could not produce a verified answer" in text or "This is a fixed reply written by code" in text:
        return text
    blocks = []
    for heads, rows in computed:
        if not rows or len(rows) > MAX_TABLE_ROWS:
            continue
        line = lambda cells: "| %s |" % " | ".join(c.replace("\n", " ") or " " for c in cells)
        blocks.append("\n".join([line([h.replace("_", " ") for h in heads]), line(["---"] * len(heads))]
                                + [line(r) for r in rows]))
    if not blocks:
        return text
    head = text[:at].rstrip()
    if head.endswith("---"):
        head, at = head[:-3].rstrip(), text.rfind("---", 0, at)
    return ("%s\n\n### Calculated figures (added by code, not written by the AI)\n\n%s\n\n"
            "If the text above leaves out or differs from a figure in this table, use the table. The query that produced "
            "it is shown under \"Added by the Workbench\"; check that it asks what you meant.\n\n%s"
            % (head, "\n\n".join(blocks), text[at:]))


_FILE_ASK = re.compile(r"^\W*(?:(?:can|could) you |please |now |and )?(?:(?:give|send) me |download |save |export |convert |make |i (?:want|need) )?"
                       r"(?:(?:this|that|it|the answer) )?(?:(?:as|in|into|to) )?(?:(?:a|an) )?"
                       r"(?:word|pdf|excel|powerpoint|pptx|csv|zip|html|markdown|eml|text)(?: (?:file|document|copy|draft))?(?: please)?\W*$", re.I)


def is_file_request(question):
    """"Give me that as PowerPoint": the gateway makes the file from the answer already in the chat, so no library file
    is read and no router call is made. Strict on purpose: anything more than the request takes the usual path."""
    return bool(_FILE_ASK.match(str(question or "")))


def is_handover(question):
    return str(question or "").lstrip().startswith("Summarise and hand over:")


def external_ids(question):
    """Request IDs that head a line, as the gateway splits a paste."""
    return len(re.findall(r"(?im)^[ \t]*EXT-\d{4}-\d{2}-[A-Za-z0-9]{2}", question or ""))


def is_running(reply):
    """A reply still being written."""
    return str(reply or "").startswith("\u23f3")


def answer(model, question, history=None, pictures=None, extra_notes=(), answer_files=()):
    """The whole path for one question. Yields ('note', text) then ('answer', text). Raises GatewayError."""
    token()                                              # fail before doing minutes of work
    with ONE_AT_A_TIME:
        notes_live, computed, notes = [], [], []
        if is_external(question):                        # only what the user attached as the answer; nothing of ours
            documents, extra_notes, pictures = list(answer_files), (), None
        elif is_handover(question) or (history and is_file_request(question)):    # the conversation only, no library files
            documents = []
        else:
            paths = database.library()
            choice = route(model, question, paths)
            documents, notes = gather(model, question, paths, choice, notes_live.append, computed)
        for note in notes_live:
            yield "note", note
        for kind, text in ask_gateway(model, build_messages(question, history, documents, pictures)):
            if kind == "answer":
                text = with_computed_table(text, computed)
                notes = notes + list(extra_notes)
                if "[Scanned page " in str(documents):
                    notes.append("Scanned pages were read by machine. A value can be placed against the wrong label or in a "
                                 "blank field, and comparing figures does not show this: check forms and tables against the page.")
                if notes:
                    text += "\n\n**Added by the Workbench (by code):**\n" + "\n".join("- " + n for n in notes)
                text = safe_markdown(untraced_warning(text) + text)
            yield kind, text
