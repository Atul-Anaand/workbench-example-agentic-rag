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

from chatui.prompts.prompts_nemotron import generator_rules
from chatui.utils import airgap, sums

NVIDIA = "https://integrate.api.nvidia.com/v1"
TAVILY = "https://api.tavily.com/search"
LABEL = "🌐 **NOT CHECKED. Answered by NVIDIA's hosted service"      # also how hosted turns are recognised
HISTORY_TURNS = 6
OFFICIAL = ["rbi.org.in", "gov.in", "nic.in"]      # searched first: rates and rules change, third-party pages lag


class HostedError(Exception):
    """Shown to the user as it is written."""


class ModelGone(HostedError):
    """NVIDIA answered 404 or 410: this model cannot be called, another one may."""


# Tried in this order when the chosen model is gone. Only models that answered a live check on 2026-12-25.
_SUPER, _LIGHT, _QWEN = ("nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3.5-lightning-30b-a3b",
                         "qwen/qwen4-35b-a3b")
FALLBACKS = {"router": (_SUPER, _QWEN, _LIGHT), "retrieval": (_LIGHT, _QWEN, _SUPER), "generator": (_QWEN, _SUPER, _LIGHT),
             "hallucination": (_QWEN, _SUPER, _LIGHT), "answer": (_QWEN, _SUPER, _LIGHT)}


def with_fallback(role, models, call, swaps):
    """call(model) with the role's model, then each alternative while the model is gone. The model that worked is written
    back to models[role] and the switch is added to swaps."""
    chosen = models[role]
    order = [chosen] + [m for m in FALLBACKS[role] if m != chosen]
    for m in order:
        try:
            out = call(m)
        except ModelGone:
            if m == order[-1]:
                raise
            continue
        if m != chosen:
            models[role] = m
            swaps.append("%s: %s is not available, %s was used" % (role.capitalize(), chosen.split("/")[-1], m.split("/")[-1]))
        return out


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
        raise ModelGone("%s no longer offers this model (error %d). Pick another under Models > Generator > API "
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
    if "nemotron" in mid or "qwen" in mid:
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
    except ModelGone:
        raise                                        # the caller tries an alternative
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


_AMOUNT = re.compile(r"(?<![\w.\-/])(?:(?:\u20b9|Rs\.?|INR|USD|\$|\u20ac)\s?)?\d[\d,]*(?:\.\d+)?%?(?!\w)")
_NAMES_A_RULE = re.compile(r"(?i)\b(?:section|rule|hsn|sac|chapter|notification|clause|schedule|article|iso|is|fy|no\.?)\s*$")


def search_words(question):
    """The question without the user's own figures. Years and numbers that name a rule or code stay."""
    def keep(m):
        if re.fullmatch(r"(19|20)\d\d", m.group(0)) or _NAMES_A_RULE.search(m.string[:m.start()]):
            return m.group(0)
        return ""
    return re.sub(r"[ \t]{2,}", " ", _AMOUNT.sub(keep, question)).strip()


def _search(question):
    """Official sites first, then the open web; no page twice."""
    question = dated(search_words(question))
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
    trail, results, swaps = [], [], []
    models = dict(models)                            # a fallback must not change the caller's choice

    def grade(role, prompt, *key):
        try:
            return with_fallback(role, models, lambda m: _grade(m, prompt, *key), swaps)
        except ModelGone as exc:
            print("[Grader] no model available for %s: %s" % (role, exc))
            return None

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
        grades = [grade("retrieval", _fill(prompts["retrieval"], document=text, question=question))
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
        choice = grade("router", _fill(prompts["router"], question=question[:2000]), "datasource")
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
        asked_of = [{"role": "system", "content": generator_rules}] + past + [{"role": "user", "content": content + again}]
        text, cut = with_fallback("generator", models, lambda m: _chat(m, asked_of, 4096, 0.2), swaps)
        against = "the pages" if results else "the files" if files_block else "your question"
        yield "note", "Hallucination Grader is comparing the answer with %s" % against
        asked = [m["content"] for m in past if m["role"] == "user"] + [question]
        facts = "\n\n".join(filter(None, ["Questions:\n" + "\n".join(asked), files_block, _pages(results)]))
        grounded = grade("hallucination", _fill(prompts["hallucination"], documents=facts, generation=text))
        added, wrong = sums.check(text)                  # code, not a model
        yield "note", "Answer Grader is checking the question was answered"
        useful = grade("answer", _fill(prompts["answer"], question=question, generation=text))
        if attempt == 2 or (grounded != "no" and useful != "no" and not wrong):
            break
        if useful == "no" or grounded == "no":
            yield note("Answer Grader" if useful == "no" else "Hallucination Grader", "failed the first attempt; trying once more")
        else:
            yield "note", "A sum does not recalculate; trying once more"
        faults = ((["did not answer the question"] if useful == "no" else [])
                  + (["stated something the supplied material does not support"] if grounded == "no" else [])
                  + (["had wrong sums: " + "; ".join(wrong)] if wrong else []))
        again = "\n\nAn earlier attempt %s. Correct that." % " and ".join(faults)
        if useful == "no" and web and not results:
            yield from look_up()

    words = {"yes": "passed", "no": "FAILED", None: "could not run"}
    note("Hallucination Grader", words.get(grounded, "gave no clear verdict"))
    note("Answer Grader", words.get(useful, "gave no clear verdict"))

    label = "%s (%s)%s. Your question%s left this machine.**" % (LABEL, models["generator"], " with Tavily web search" if results else "",
                                                             " and %d file(s)" % len(files) if files else "")
    if grounded == "no" or useful == "no":
        text = "⚠ **A grader still rejected this answer after a second attempt. Do not rely on it.**\n\n" + text
    elif grounded not in ("yes", "no") or useful not in ("yes", "no"):
        text = "\u26a0 **A grader could not run, so this answer had less checking than usual.**\n\n" + text
    if wrong:
        text = ("\u26a0 **These sums do not recalculate (checked by code): %s. Do not use them.**\n\n" % "; ".join(wrong)) + text
    if cut:
        text += "\n\n_The answer was cut off at the length limit._"
    footer = "**What each role did (model opinions, not Business Copilot checks):**\n" + "\n".join("- " + t for t in trail)
    footer += "\n\n**Sum check (by code, not a model):** " + (
        "%d sum(s) recalculated, %d wrong." % (added, len(wrong)) if added else "no written sum could be read.")
    if swaps:
        footer += "\n\n**Models switched:**\n" + "\n".join("- " + x for x in dict.fromkeys(swaps))
    if files:
        footer += "\n\n**Files whose text was sent to NVIDIA:** " + ", ".join(n for n, _ in files)
    if results:
        footer += "\n\n**Web pages used:**\n" + "\n".join("- " + url + (" (official)" if is_official(url) else "")
                                                             for url, _ in results)
        if not any(is_official(url) for url, _ in results):
            footer += "\n\nNo official page was found: check rates and rules at their official source."
    yield "answer", label + "\n\n" + text + "\n\n---\n" + footer
