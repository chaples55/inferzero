#!/usr/bin/env bash
# Builds and runs the Linux CPU-only JSON, HTTP and API compatibility tests.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX="${CXX:-g++}"
command -v "$CXX" >/dev/null || { echo "run_cpu_tests.sh: $CXX not found" >&2; exit 1; }

ARCH=(-mavx2 -mfma -mf16c)
if [ -n "${INFERZERO_MARCH:-}" ]; then
  ARCH=(-march="$INFERZERO_MARCH")
elif [ -r /proc/cpuinfo ] &&
     ! { grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && grep -qw f16c /proc/cpuinfo; }; then
  ARCH=(-march=native)
fi
FLAGS=(-std=c++20 -O2 "${ARCH[@]}" -fopenmp -rdynamic -include src/cpu_check.h -include src/log.h
       -I third_party -pthread)
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

for test in json http api_compat nanbeige spark tp_rules; do
  echo "run_cpu_tests.sh: build test_$test"
  "$CXX" "${FLAGS[@]}" "tests/test_$test.cpp" -o "$TMP_DIR/test_$test" -ldl
done

"$TMP_DIR/test_json"
"$TMP_DIR/test_api_compat"
"$TMP_DIR/test_nanbeige"
"$TMP_DIR/test_spark"
"$TMP_DIR/test_tp_rules"
"$TMP_DIR/test_http" "$((20000 + $$ % 40000))"
