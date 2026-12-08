#!/usr/bin/env bash
# Fails if any Python file under code/chatui does not compile.
# Added after a broken converse.py was committed and stopped the chat app from starting.
set -e
cd "$(git rev-parse --show-toplevel)"
fail=0
while IFS= read -r f; do
  python3 -m py_compile "$f" 2>/tmp/compile_err.txt || { echo "SYNTAX ERROR in $f"; cat /tmp/compile_err.txt; fail=1; }
done < <(find code/chatui -name '*.py' -not -path '*/__pycache__/*')
[ "$fail" = 0 ] && echo "compile check OK" || exit 1
