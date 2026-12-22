#!/usr/bin/env bash
set -eo pipefail
: "${ROCM_PATH:?Load DTK}"
cd "$(dirname "$0")"
cxx="$ROCM_PATH/llvm/bin/clang++"
flags=(-O3 -std=c++17 -fPIC)
if [[ -n "${GCC_TOOLCHAIN:-}" ]]; then
    flags+=("--gcc-toolchain=$GCC_TOOLCHAIN")
fi
defines=(-D__HIP_PLATFORM_AMD__ -I"$ROCM_PATH/include")
libs=(-L"$ROCM_PATH/lib" -lamdhip64 -lrocblas)
if [[ "${WITH_DDLA:-0}" == 1 ]]; then
    : "${lib:?Set lib to the LibDDLA source tree with build/src/libddla.so}"
    read -r -a mpi_cflags <<< "$(mpicxx --showme:compile)"
    read -r -a mpi_link <<< "$(mpicxx --showme:link)"
    defines+=(-DWITH_DDLA -DOMPI_SKIP_MPICXX -DDDLA_USE_CCL -DDDLA_USE_HIP
              -I"$lib/src/include" -I"$lib/build/include" "${mpi_cflags[@]}")
    libs+=(-L"$lib/build/src" -lddla "${mpi_link[@]}")
fi
"$cxx" "${flags[@]}" -D__HIP_PLATFORM_AMD__ --rocm-path="$ROCM_PATH" --offload-arch="${GPU_ARCH:-gfx906}" \
    -x hip -c maps.hip -o maps.o
"$cxx" "${flags[@]}" -pthread "${defines[@]}" bridge.cpp maps.o -shared \
    -o libitddla.so "${libs[@]}"
links=$(ldd libitddla.so)
printf '%s\n' "$links"
if grep -q 'not found' <<< "$links"; then
    exit 1
fi
