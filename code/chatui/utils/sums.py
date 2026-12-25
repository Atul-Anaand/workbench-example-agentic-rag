# -*- coding: utf-8 -*-
"""Recalculates the sums an answer shows. Code, not a model: used in hosted mode, where no Business Copilot check runs.

It reads "a op b = c" working, on one line. It does not judge whether the right figures were used, and it skips what it
cannot read (words between operators, mixed units such as lakh and crore)."""
import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_SCALE = re.compile(r"(?i)\b(?:lakhs?|crores?|cr|million|mn|billion|bn|thousand)\b|\d\s?[kKmM]\b")
_UNIT = r"(?:[A-Za-z][A-Za-z'\-]*(?:\s*/\s*[A-Za-z][A-Za-z\-]*)?)"
_UNITS = re.compile(r"(?<=[\d)%])(?:[ \t]*" + _UNIT + r")+(?=[ \t]*(?:[+\-*/=\u2248)(]|[.,;:!?](?:\s|$)|$|\|))")
_END = re.compile(r"[\d.()+\-*/% \t]+$")
_START = re.compile(r"^[\d.()+\-*/% \t]+")


def _value(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _value(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_value(node.left), _value(node.right))
    raise ValueError("not plain arithmetic")


def _calc(text):
    """(value, is a percentage) or None."""
    text = text.strip().rstrip(".+-*/( \t")
    while text.count("(") > text.count(")") and text.startswith("("):
        text = text[1:]
    percent = text.endswith("%")
    text = re.sub(r"(\d(?:[\d.]*))\s*%", r"(\1/100)", text) if re.search(r"[+\-*/]", text) else text.rstrip("%")
    try:
        return _value(ast.parse(text.strip(), mode="eval").body), percent
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, MemoryError):
        return None


def _plain(line):
    line = re.sub(r"\*\*|__|`|\\[()\[\]]|\$\$", " ", line)
    line = line.replace("\\times", "*").replace("\\div", "/").replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    line = re.sub(r"(?<=\d),(?=\d)", "", line)
    line = re.sub(r"(?:\u20b9|\$|\u20ac|\bRs\.?|\bINR\b|\bUSD\b)\s*(?=[\d(])", "", line)
    line = re.sub(r"(?<=[\d)])\s+[xX]\s+(?=[\d(])", " * ", line)
    line = re.sub(r"(?<=\d)(?:[ \t]*" + _UNIT + r")+(?=[ \t]+[xX][ \t]+[\d(])", "", line)
    line = re.sub(r"(?<=[\w)])\s+[xX]\s+(?=[\d(])", " * ", line)
    line = re.sub(r"(?<=\d)-(?=[A-Za-z])", " ", line)
    return _UNITS.sub("", line)


def check(text):
    """(number of sums recalculated, ["1840 / 96 = 21.5 (it is 19.17)", ...])."""
    checked, wrong = 0, []
    for raw in (text or "").split("\n"):
        if ("=" not in raw and "\u2248" not in raw) or _SCALE.search(raw):
            continue
        parts = re.split(r"\s*(?:=|\u2248)\s*", _plain(raw))
        for left, right in zip(parts, parts[1:]):
            a_text = _END.search(left)
            b_text = _START.search(right)
            if not a_text or not b_text:
                continue
            a_text, b_text = a_text.group(0).strip(), b_text.group(0).strip().rstrip(".")
            if not re.search(r"\d\)*\s*%?\s*[+\-*/]\s*[(\-]*\s*\d", a_text + " ; " + b_text):
                continue                                     # "x = 5" is a statement, not a sum
            a, b = _calc(a_text), _calc(b_text)
            if a is None or b is None:
                continue
            checked += 1
            shown = re.fullmatch(r"-?\d+(?:\.(\d+))?\s*%?", b_text)
            slack = 0.5 * 10 ** -len(shown.group(1) or "") if shown else 0.005 * abs(a[0])
            fits = [a[0]] + ([a[0] * 100] if b[1] else []) + ([a[0] / 100] if a[1] else [])
            if all(abs(v - b[0]) > slack + 1e-9 + 0.0005 * abs(v) for v in fits):
                wrong.append("%s = %s (it is %s)" % (a_text, b_text, ("%.4f" % (a[0] * (100 if b[1] else 1))).rstrip("0").rstrip(".")))
    return checked, wrong
