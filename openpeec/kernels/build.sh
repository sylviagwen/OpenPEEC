#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
ARCH="$(uname -m)"

# Detect glibc major.minor to choose prebuilt ABI bucket
GLIBC_VER="$(ldd --version 2>&1 | awk 'NR==1 {print $NF}')"
GLIBC_MIN="$(echo "$GLIBC_VER" | awk -F. '{print ($2 ~ /^[0-9]+$/) ? $2 : 17}')"
if [ "${GLIBC_MIN:-17}" -ge 28 ]; then
    ABI_TAG="el8_${ARCH}"
else
    ABI_TAG="el7_${ARCH}"
fi

# Choose C++17 on GCC >= 7, C++11 on GCC 4.8.5 (CentOS 7)
CXX_MAJ="$($CXX -dumpversion | awk -F. '{print $1}')"
if [ "${CXX_MAJ:-4}" -ge 7 ]; then
    STD_FLAG="-std=c++17"
else
    STD_FLAG="-std=c++11"
fi

OUT_DIR="${1:-$DIR/prebuilt/$ABI_TAG}"
mkdir -p "$OUT_DIR"
FLAGS="-O3 -ffp-contract=off -fopenmp -shared -fPIC $STD_FLAG"

CXX_VER="$($CXX --version 2>&1 | awk 'NR==1')"
echo "[build] Host=$(hostname) | ABI=$ABI_TAG (glibc $GLIBC_VER) | CXX=$CXX_VER | $STD_FLAG"
for k in _fast_green _fast_kernels _haca_core _fmm_p2p; do
    echo "[build] Compiling ${k}.so -> $OUT_DIR/${k}.so"
    $CXX $FLAGS "$DIR/${k}.cpp" -o "$OUT_DIR/${k}.so"
done
echo "[build] All 4 OpenPEEC v0.7.5 C++/OpenMP kernels compiled successfully."
