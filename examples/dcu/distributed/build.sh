#!/usr/bin/env bash
set -eo pipefail
: "${ROCM_PATH:?Load DTK}" "${lib:?Set lib to the LibDDLA source directory}"
cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -pthread -DOMPI_SKIP_MPICXX -D__HIP_PLATFORM_AMD__ -DDDLA_USE_CCL -DDDLA_USE_HIP)
if [[ -n "${GCC_TOOLCHAIN:-}" ]];then flags+=("--gcc-toolchain=$GCC_TOOLCHAIN");fi
"$ROCM_PATH/llvm/bin/clang++" "${flags[@]}" -fPIC -shared bridge.cpp \
    -I"$lib/src/include" -I"$lib/build/include" -I"$ROCM_PATH/include" $(mpicxx --showme:compile) \
    -L"$lib/build/src" -lddla -L"$ROCM_PATH/lib" -lamdhip64 $(mpicxx --showme:link) -o libitgrid.so
ldd libitgrid.so
