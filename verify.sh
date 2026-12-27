#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== PC-003184 DETERMINISTIC VERIFICATION ==="
echo "[1/5] Pure-stdlib errata ledger validation"
python3 -B src/literature_audit.py

echo "[2/5] Verify committed certified data schemas and quantitative invariants"
python3 -B src/tamper_tests.py --validate-only

echo "[3/5] Check Python bytecode and clean repo hygiene"
PYC_COUNT="$(find . -name '*.pyc' -o -name '__pycache__' | wc -l | tr -d ' ')"
echo "PYC_COUNT=${PYC_COUNT}"
test "${PYC_COUNT}" -eq 0

echo "[4/5] Optional full C++17 rebuild check (if g++ available)"
if command -v g++ >/dev/null 2>&1; then
  TMPBIN="$(mktemp /tmp/pc3184_vortex.XXXXXX)"
  TMPJSON="$(mktemp /tmp/pc3184_out.XXXXXX.json)"
  trap 'rm -f "$TMPBIN" "$TMPJSON"' EXIT
  g++ -O2 -std=c++17 -Wall -Wextra -o "$TMPBIN" src/ah_vortex_gw_solver.cpp
  "$TMPBIN" "$TMPJSON" >/dev/null
  diff -u data/vortex_gw_results.json "$TMPJSON"
  echo "CPP_REPLAY_BYTE_IDENTICAL=OK"
else
  echo "CPP_REPLAY_SKIPPED=no_gpp"
fi

echo "[5/5] Run 18 adversarial tamper tests"
python3 -B src/tamper_tests.py

echo "=== VERIFY_STATUS=PASS ==="
