# -*- coding: utf-8 -*-
"""Hosted mode: NVIDIA API Endpoints, with optional Tavily web search. Chosen by the user; local is the default.

Each role has its own model: the Router picks web search or the model alone, the Retrieval Grader drops web pages that
do not bear on the question, the Generator writes, the Hallucination Grader compares the answer with the pages, and the
Answer Grader asks whether the question was answered. A failed grade gets one more attempt. Grades are model opinions.

What leaves this machine: the typed question, earlier hosted turns of this chat, and (if web search is ticked) the
question to Tavily. Never files, the library, or local-mode turns, which may quote documents. Hosted answers are NOT
checked by Business Copilot and are labelled as such."""
import datetime
import re
from urllib.parse import urlparse

import requests

from chatui.utils import airgap

NVIDIA = "https://integrate.api.nvidia.com/v1"
TAVILY = "https://api.tavily.com/search"
LABEL = "🌐 **NOT CHECKED. Answered by NVIDIA's hosted service"      # also how hosted turns are recognised
HISTORY_TURNS = 6
OFFICIAL = ["rbi.org.in", "gov.in", "nic.in"]      # searched first: rates and rules change, third-party pages lag


class HostedError(Exception):
    """Shown to the user as it is written."""


def is_hosted_turn(assistant):
    return isinstance(assistant, str) and assistant.startswith(LABEL)


def _key(name):
    value = airgap.cloud_key(name)
    if not value:
        raise HostedError("The secret %s is not set. Add it in AI Workbench (Project > Environment > Secrets) and "
                          "restart the project. Nothing was sent." % name)
    return value


def _call(method, url, what, **kwargs):
    try:
        with airgap.hosted():
            r = requests.request(method, url, allow_redirects=False, **kwargs)
    except requests.RequestException as exc:
        raise HostedError("%s could not be reached (%s). No answer was produced." % (what, type(exc).__name__))
    if r.status_code in (401, 403):
        raise HostedError("%s refused the API key (error %d). Create a new key and replace the secret in AI Workbench. "
                          "No answer was produced." % (what, r.status_code))
    if r.status_code in (404, 410):
        raise HostedError("%s no longer offers this model (error %d). Pick another under Models > Generator > API "
                          "Endpoints. No answer was produced." % (what, r.status_code))
    if r.status_code != 200:
        raise HostedError("%s returned error %d. No answer was produced." % (what, r.status_code))
    try:
        return r.json()
    except ValueError:
        raise HostedError("%s sent a reply that could not be read. No answer was produced." % what)


def models():
    """Chat model ids offered by NVIDIA, or [] if the list cannot be had."""
    try:
        data = _call("GET", NVIDIA + "/models", "NVIDIA", timeout=15,
                     headers={"Authorization": "Bearer " + _key("NVIDIA_API_KEY")})
    except (HostedError, airgap.AirGapError):
        return []
    skip = ("embed", "rerank", "retriever", "parse", "guard", "safety", "reward", "clip", "tts", "asr", "ocr")
    return sorted(m["id"] for m in data.get("data", []) if not any(s in m["id"].lower() for s in skip))


def _thinking_off(model):
    mid = model.lower()
    if "deepseek" in mid:
        return {"reasoning_effort": "none"}
    if "nemotron" in mid:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def _chat(model, messages, max_tokens, temperature):
    data = _call("POST", NVIDIA + "/chat/completions", "NVIDIA", timeout=(15, 600),
                 headers={"Authorization": "Bearer " + _key("NVIDIA_API_KEY")},
                 json=dict({"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages},
                           **_thinking_off(model)))
    try:
        text = (data["choices"][0]["message"]["content"] or "").strip()
        cut = data["choices"][0].get("finish_reason") == "length"
    except (KeyError, IndexError, TypeError):
        text, cut = "", False
    if not text:
        raise HostedError("NVIDIA returned an empty answer from %s. Pick another model for that role." % model)
    return text, cut


def _grade(model, prompt, key="score"):
    """One word from a grader's JSON, or None if it could not be had. A grader never counts as passed by default."""
    try:
        text, _ = _chat(model, [{"role": "user", "content": prompt}], 300, 0)
    except HostedError as exc:
        print("[Grader] %s failed: %s" % (model, exc))
        return None
    found = re.findall(r'"%s"\s*:\s*"(\w+)"' % key, text)
    return found[-1].lower() if found else None


def _fill(template, **values):
    """Plain replacement: page text and answers may contain braces."""
    for name, value in values.items():
        template = template.replace("{%s}" % name, value)
    return template


def is_official(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in OFFICIAL)


def _tavily(question, **extra):
    found = _call("POST", TAVILY, "Tavily web search", timeout=60,
                  json=dict({"api_key": _key("TAVILY_API_KEY"), "query": question}, **extra))
    return [(x.get("url", ""), x.get("content", "")) for x in found.get("results") or []]


def dated(question, today=None):
    """The search words. Without a year the search tends to return old pages, so today's month is added."""
    if re.search(r"\b(19|20)\d\d\b", question):
        return question[:400]
    return "%s %s" % (question[:380], (today or datetime.date.today()).strftime("%B %Y"))


def _search(question):
    """Official sites first, then the open web; no page twice."""
    question = dated(question)
    try:
        first = [r for r in _tavily(question, max_results=3, include_domains=OFFICIAL) if is_official(r[0])]
    except HostedError as exc:
        print("[Search] official-site search failed: %s" % exc)
        first = []
    found, seen = [], set()
    for url, text in first + _tavily(question, max_results=4):
        if url.split("#")[0] not in seen:
            seen.add(url.split("#")[0])
            found.append((url, text))
    return found


def _pages(results):
    return "\n\n".join("[%d] %s%s\n%s" % (n, url, " (official source)" if is_official(url) else "", text)
                       for n, (url, text) in enumerate(results, 1))


MAX_FILE_CHARS = 120000


def run(question, models, prompts, history=None, web=False, files=()):
    """Yields ('note', text) as each role works, then ('answer', labelled text). Raises HostedError.
    models and prompts are dicts keyed router, retrieval, generator, hallucination, answer."""
    files = list(files or [])
    files_block = "\n\n".join('<file name="%s">\n%s\n</file>' % (n.replace('"', "'"), t) for n, t in files)
    if len(files_block) > MAX_FILE_CHARS:
        raise HostedError("The files hold %s characters, more than hosted mode takes (%s). Nothing was sent; use Local "
                          "mode." % (format(len(files_block), ","), format(MAX_FILE_CHARS, ",")))
    if files:
        web = False                                  # file contents must never reach a search engine
    _key("NVIDIA_API_KEY")
    if web:
        _key("TAVILY_API_KEY")
    past = []
    for turn in (history or []):
        user, assistant = (list(turn) + [None, None])[:2]
        if isinstance(user, str) and is_hosted_turn(assistant):
            body = assistant.split("\n\n", 1)[-1].split("\n\n---\n", 1)[0]
            past += [{"role": "user", "content": user}, {"role": "assistant", "content": body}]
    past = past[-2 * HISTORY_TURNS:]
    trail, results = [], []

    def note(role, text):
        trail.append("%s (%s): %s" % (role, models[role.split()[0].lower()].split("/")[-1], text))
        return "note", "%s: %s" % (role, text)

    def look_up():
        yield "note", "Searching the web"
        found = _search(question)
        if not found:
            yield note("Router", "the web search found nothing")
            return
        yield "note", "Retrieval Grader is reading %d pages" % len(found)
        grades = [_grade(models["retrieval"], _fill(prompts["retrieval"], document=text, question=question))
                  for _, text in found]
        kept = [r for r, g in zip(found, grades) if g != "no"]       # only a clear "no" drops a page
        unread = sum(1 for g in grades if g not in ("yes", "no"))
        if not kept:
            kept = found[:1]
            yield note("Retrieval Grader", "no page passed; the top one was kept")
        else:
            yield note("Retrieval Grader", "kept %d of %d pages%s" % (len(kept), len(found),
                       ", %d of them not graded" % unread if unread else ""))
        results.extend(kept)

    if web:
        yield "note", "Router is deciding"
        choice = _grade(models["router"], _fill(prompts["router"], question=question[:2000]), "datasource")
        if choice == "model":
            yield note("Router", "no web search needed")
        else:
            yield note("Router", "web search" if choice == "web_search" else "gave no clear choice, so searched")
            yield from look_up()

    again = ""
    for attempt in (1, 2):
        content = question
        if files_block:
            content = ("Answer from the attached files. If they do not say, state that.\n\n%s\n\nQuestion: %s"
                       % (files_block, question))
        if results:
            content = "Today's date is %s.\n\n%s" % (datetime.date.today().isoformat(),
                                                      _fill(prompts["generator"], context=_pages(results), question=question))
        yield "note", "Generator is writing%s" % (" again" if attempt == 2 else "")
        text, cut = _chat(models["generator"], past + [{"role": "user", "content": content + again}], 4096, 0.2)
        grounded = None
        if results or files_block:
            yield "note", "Hallucination Grader is comparing the answer with the %s" % ("pages" if results else "files")
            grounded = _grade(models["hallucination"], _fill(prompts["hallucination"],
                                                             documents=_pages(results) if results else files_block, generation=text))
        yield "note", "Answer Grader is checking the question was answered"
        useful = _grade(models["answer"], _fill(prompts["answer"], question=question, generation=text))
        if attempt == 2 or (grounded != "no" and useful != "no"):
            break
        yield note("Answer Grader" if useful == "no" else "Hallucination Grader", "failed the first attempt; trying once more")
        again = ("\n\nAn earlier attempt %s. Correct that." %
                 ("did not answer the question" if useful == "no" else "contradicted the web pages"))
        if useful == "no" and web and not results:
            yield from look_up()

    words = {"yes": "passed", "no": "FAILED", None: "could not run"}
    if results or files_block:
        note("Hallucination Grader", words.get(grounded, "gave no clear verdict"))
    else:
        trail.append("Hallucination Grader: nothing to compare with (no web pages)")
    note("Answer Grader", words.get(useful, "gave no clear verdict"))

    label = "%s (%s)%s. Your question%s left this machine.**" % (LABEL, models["generator"], " with Tavily web search" if results else "",
                                                             " and %d file(s)" % len(files) if files else "")
    if grounded == "no" or useful == "no":
        text = "⚠ **A grader still rejected this answer after a second attempt. Do not rely on it.**\n\n" + text
    if cut:
        text += "\n\n_The answer was cut off at the length limit._"
    footer = "**What each role did (model opinions, not Business Copilot checks):**\n" + "\n".join("- " + t for t in trail)
    if files:
        footer += "\n\n**Files whose text was sent to NVIDIA:** " + ", ".join(n for n, _ in files)
    if results:
        footer += "\n\n**Web pages used:**\n" + "\n".join("- " + url + (" (official)" if is_official(url) else "")
                                                             for url, _ in results)
        if not any(is_official(url) for url, _ in results):
            footer += "\n\nNo official page was found: check rates and rules at their official source."
    yield "answer", label + "\n\n" + text + "\n\n---\n" + footer
