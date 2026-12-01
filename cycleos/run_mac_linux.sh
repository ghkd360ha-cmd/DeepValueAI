#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "python3 가 필요합니다."; exit 1; }
[ -x .venv/bin/python ] || python3 -m venv .venv
. .venv/bin/activate
python -m pip install -q -r requirements.txt
if [ -n "${ECOS_API_KEY:-}" ]; then python -m cycleos.sources.build; fi
python -m streamlit run app.py
