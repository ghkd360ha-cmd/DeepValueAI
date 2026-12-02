#!/usr/bin/env bash
# CycleOS monthly update (Mac/Linux): KRX inbox -> data refresh -> snapshot -> one-page summary
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
. .venv/bin/activate
python -m pip install -r requirements.txt -q
python -m cycleos.monthly "$@"
echo "Results are in reports/<date>/summary.md"
