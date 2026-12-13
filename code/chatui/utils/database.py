# -*- coding: utf-8 -*-
"""The attached files: the originals live in /project/uploads and their whole text is read by chatui.utils.readers.

There is no vector store any more: the Business Copilot gateway gets the whole text of every file, because its checks
only know what they are sent. A file that cannot be read is refused at upload and shown to the user."""
import os
import shutil

from chatui.utils import readers

UPLOAD_DIR = os.environ.get("AGENTIC_UPLOAD_DIR", "/project/uploads")

# (file name, reason) for every file the last upload could not read; the UI reports these.
LOAD_FAILURES = []
_CACHE = {}                      # path -> ((mtime, size), text)


def _reason(exc):
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200] or type(exc).__name__


def text_of(path):
    stat = os.stat(path)
    key = (stat.st_mtime_ns, stat.st_size)
    if path not in _CACHE or _CACHE[path][0] != key:
        _CACHE[path] = (key, readers.read_text(path))
    return _CACHE[path][1]


def upload_files(file_paths):
    """Copy each readable file into the library. Returns the names added."""
    LOAD_FAILURES.clear()
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    added = []
    for f in file_paths or []:
        source = f if isinstance(f, str) else getattr(f, "path", None) or getattr(f, "name", str(f))
        name = os.path.basename(source)
        dest = os.path.join(UPLOAD_DIR, name)
        try:
            if name.startswith("."):
                raise ValueError("hidden files are not accepted")
            text = readers.read_text(source)
            shutil.copy(source, dest)
            stat = os.stat(dest)
            _CACHE[dest] = ((stat.st_mtime_ns, stat.st_size), text)
            added.append(name)
            print("[Documents] ✓ Read %s (%s characters)" % (name, format(len(text), ",")))
        except Exception as exc:
            LOAD_FAILURES.append((name, _reason(exc)))
            if os.path.exists(dest):              # a same-named older copy must not stand in for the new file
                os.remove(dest)
            print("[Documents] ✗ Could not read %s: %s" % (name, _reason(exc)))
    return added


def library():
    """Paths of the attached files, in name order."""
    try:
        return [os.path.join(UPLOAD_DIR, n) for n in sorted(os.listdir(UPLOAD_DIR))
                if not n.startswith(".") and os.path.isfile(os.path.join(UPLOAD_DIR, n))]
    except FileNotFoundError:
        return []


def clear():
    removed = 0
    for path in library():
        os.remove(path)
        removed += 1
    _CACHE.clear()
    print("[Documents] ✓ Context cleared — %d file(s) removed" % removed)
