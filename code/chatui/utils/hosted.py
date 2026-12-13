# -*- coding: utf-8 -*-
"""Hosted mode: NVIDIA API Endpoints, with optional Tavily web search. Chosen by the user; local is the default.

What leaves this machine: the typed question, earlier hosted turns of this chat, and (if web search is ticked) the
question to Tavily. Never files, the library, or local-mode turns, which may quote documents. Hosted answers are NOT
checked by Business Copilot and are labelled as such."""
import requests

from chatui.utils import airgap

NVIDIA = "https://integrate.api.nvidia.com/v1"
TAVILY = "https://api.tavily.com/search"
LABEL = "🌐 **NOT CHECKED. Answered by NVIDIA's hosted service"      # also how hosted turns are recognised
HISTORY_TURNS = 6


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
        with airgap.hosted():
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


def answer(model, question, history=None, web=False):
    """The labelled hosted answer. Raises HostedError. The network opens only inside this call."""
    nvidia_key = _key("NVIDIA_API_KEY")
    tavily_key = _key("TAVILY_API_KEY") if web else None
    messages = []
    for turn in (history or []):
        user, assistant = (list(turn) + [None, None])[:2]
        if isinstance(user, str) and is_hosted_turn(assistant):
            body = assistant.split("\n\n", 1)[-1]
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": body}]
    messages = messages[-2 * HISTORY_TURNS:]
    content, sources = question, []
    with airgap.hosted():
        if web:
            found = _call("POST", TAVILY, "Tavily web search", timeout=60,
                          json={"api_key": tavily_key, "query": question[:400], "max_results": 3})
            results = found.get("results") or []
            if not results:
                raise HostedError("The web search found nothing. Untick web search to ask the model alone.")
            sources = [x.get("url", "") for x in results]
            content = ("Web search results:\n\n%s\n\nAnswer the question using these results. Say so if they do not "
                       "answer it.\n\nQuestion: %s" % ("\n\n".join("[%d] %s\n%s" % (n, x.get("url", ""), x.get("content", ""))
                                                             for n, x in enumerate(results, 1)), question))
        data = _call("POST", NVIDIA + "/chat/completions", "NVIDIA", timeout=(15, 600),
                     headers={"Authorization": "Bearer " + nvidia_key},
                     json=dict({"model": model, "temperature": 0.2, "max_tokens": 4096,
                                "messages": messages + [{"role": "user", "content": content}]}, **_thinking_off(model)))
    try:
        text = (data["choices"][0]["message"]["content"] or "").strip()
        cut = data["choices"][0].get("finish_reason") == "length"
    except (KeyError, IndexError, TypeError):
        text, cut = "", False
    if not text:
        raise HostedError("NVIDIA returned an empty answer. No answer was produced; try another model.")
    label = "%s (%s)%s. Your question left this machine.**" % (LABEL, model, " with Tavily web search" if web else "")
    if cut:
        text += "\n\n_The answer was cut off at the length limit._"
    if sources:
        text += "\n\n**Web pages given to the model:**\n" + "\n".join("- " + u for u in sources)
    return label + "\n\n" + text
