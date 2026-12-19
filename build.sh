set -eu
python -m pip install -r requirements-demo.txt
python build_live.py
cd web
npm ci --no-audit --no-fund
npm run build
