#!/usr/bin/env bash
# Build the 3D page into one file without dependencies: build.sh OUTPUT.html
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
PYTHONDONTWRITEBYTECODE=1 python3 "$here/data.py" | python3 -c '
import sys
page, mark = open(sys.argv[1]).read(), "/*DATA*/null"
assert page.count(mark) == 1
open(sys.argv[2], "w").write(page.replace(mark, sys.stdin.read().strip()))' "$here/page.html" "${1:?output file}"
