#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${LOWDIM_TEST_BUILD:?Set LOWDIM_TEST_BUILD to a scratch output directory}"
mkdir -p "$LOWDIM_TEST_BUILD"
includes=()
if [[ -n ${BOOST_INCLUDEDIR:-} ]]; then includes+=("-I$BOOST_INCLUDEDIR"); fi
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -fno-fast-math "${includes[@]}" "$here/check.cpp" -o "$LOWDIM_TEST_BUILD/check"
"$LOWDIM_TEST_BUILD/check"
