#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,12), "Use Python 3.11 or 3.12"'
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == x86_64 ]]; then
  echo "Intel Mac detected (or terminal under Rosetta). Stop: this dependency set targets Apple Silicon or Linux/NVIDIA."
  exit 1
fi
"$PYTHON" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -q
python -m feltdiffusion.doctor
