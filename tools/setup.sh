#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
if [ -d .venv ]; then echo '.venv exists; use source env.sh'; exit 0; fi
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
