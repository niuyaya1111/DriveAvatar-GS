#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source env.sh
sha256sum -c tools/weights.sha256
python src/street.py 00 03 05
for s in 00 03 05; do
  for variant in base dense plus; do python src/fit.py "$s" "$variant" 1200; done
done
python src/fusion.py 00 03 05
python - <<'PY'
import zipfile
from fusion import evaluate
with zipfile.ZipFile('data/semantic.zip') as z:
    for s in ['00','03','05']: evaluate(s,z,'dense')
PY
python src/sim.py
python src/detect.py
python src/real.py
python src/check.py
python src/show.py
