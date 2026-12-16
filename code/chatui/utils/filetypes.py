# -*- coding: utf-8 -*-
"""A coloured badge per file type, in the colours people know from office software (red PDF, blue Word, green Excel,
orange PowerPoint). Where this PC has an icon for the type it is shown (see filetype_icons); otherwise a plain HTML badge. Nothing is
downloaded."""
import html
import os

from chatui.utils.filetype_icons import ICONS

_KINDS = [
    ("#c62828", "PDF document", (".pdf",)),
    ("#1f4e9c", "Word document", (".docx", ".doc", ".odt")),
    ("#1b6e3c", "Spreadsheet", (".xlsx", ".xls", ".xlsm", ".xlsb", ".ods", ".csv")),
    ("#c4500f", "Presentation", (".pptx", ".ppt", ".odp")),
    ("#0b63a8", "Email", (".msg", ".eml")),
    ("#7a5a00", "Archive", (".zip",)),
    ("#5e35b1", "Picture", (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")),
    ("#00695c", "Audio", (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus")),
    ("#8a3b12", "Web page", (".html", ".htm")),
    ("#4a5560", "Text", (".txt", ".md", ".json")),
]


def badge(name):
    ext = os.path.splitext(name)[1].lower()
    colour, kind = next(((c, k) for c, k, exts in _KINDS if ext in exts), ("#4a5560", "File"))
    icon = ICONS.get(ext.lstrip("."))
    if icon:
        return ('<img src="data:image/png;base64,%s" alt="%s" title="%s" width="22" height="22" '
                'style="display:inline-block;vertical-align:middle;margin:0 6px 0 0">' % (icon, kind, kind))
    return ('<span title="%s" style="display:inline-block;min-width:3.6em;padding:2px 5px;margin-right:6px;'
            'border-radius:3px 9px 3px 3px;background:%s;color:#fff;font:700 11px/16px sans-serif;text-align:center">%s</span>'
            % (kind, colour, html.escape(ext.lstrip(".").upper()[:4] or "FILE")))


def strip(paths):
    """What is waiting in the message box: the message box itself shows documents as blank, unnamed tiles."""
    return "".join('<span style="display:inline-block;margin:2px 14px 2px 0">%s%s</span>'
                   % (badge(os.path.basename(p)), html.escape(os.path.basename(p))) for p in paths)


def panel(paths):
    """The attached files, one badge and name each. Empty when nothing is attached."""
    if not paths:
        return ""
    items = "".join('<span style="display:inline-block;margin:2px 14px 2px 0">%s%s</span>'
                    % (badge(os.path.basename(p)), html.escape(os.path.basename(p))) for p in paths)
    return "<div><strong>Files in context (%d):</strong><br>%s</div>" % (len(paths), items)
