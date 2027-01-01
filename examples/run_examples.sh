#!/usr/bin/env bash
# One-click self-verifying runner for OpenPEEC v7.2.0 open-source IHP SG13G2 examples.
set -euo pipefail

EX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EX_DIR/.." && pwd)"

if [ -n "${OPENPEEC_BIN:-}" ]; then
    OPENPEEC_CMD=("$OPENPEEC_BIN")
elif command -v openpeec >/dev/null 2>&1; then
    OPENPEEC_CMD=(openpeec)
else
    export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
    OPENPEEC_CMD=(python3 -m openpeec)
fi

if [ -n "${1:-}" ]; then
    OUT_DIR="$1"
elif [ -d /dev/shm ] && [ -w /dev/shm ]; then
    OUT_DIR="/dev/shm/openpeec_examples_$(id -un)_$$"
else
    OUT_DIR="${TMPDIR:-/tmp}/openpeec_examples_$$"
fi
mkdir -p "$OUT_DIR"

echo "=== [1/4] OpenPEEC Doctor ==="
"${OPENPEEC_CMD[@]}" doctor

echo ""
echo "=== [2/4] Precheck: inductor_50g.gds ==="
"${OPENPEEC_CMD[@]}" check "$EX_DIR/inductor_50g.gds" --proc "$EX_DIR/ihp_sg13g2.proc"

echo ""
echo "=== [3/4] Broadband Solve (1-50 GHz AFS): inductor_50g.gds ==="
"${OPENPEEC_CMD[@]}" run "$EX_DIR/inductor_50g.gds" \
    --proc "$EX_DIR/ihp_sg13g2.proc" \
    --freq 1:50:1 \
    --out "$OUT_DIR/inductor_50g.s2p" \
    --emx-ref "$EX_DIR/inductor_50g_emx_ref.s2p"

echo ""
echo "=== [4/4] Solve (0.1-20 GHz): mim_280f.gds ==="
"${OPENPEEC_CMD[@]}" run "$EX_DIR/mim_280f.gds" \
    --proc "$EX_DIR/ihp_sg13g2.proc" \
    --freq 0.1,1,5,10,20 \
    --out "$OUT_DIR/mim_280f.s1p" \
    --emx-ref "$EX_DIR/mim_280f_emx_ref.s1p"

echo ""
echo "[DONE] Example outputs written to: $OUT_DIR"
