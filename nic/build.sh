#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=$1
cuda=$2
mpi=$3
lib=$4
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
test ! -e "$out/tests"
export TMPDIR="$out" CUDA_CACHE_PATH="$out/cache"
export PATH="$cuda/bin:$mpi/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$lib:$mpi/lib:$cuda/lib64"
unset LD_PRELOAD CPATH LIBRARY_PATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
unset MAKEFLAGS MFLAGS GNUMAKEFLAGS MAKEFILES BUILDDIR CXX CC NVCC NCCL_HOME
python3 -I nic/prepare.py "$out/tests"
src=$out/tests/src
ln -s "$lib/libnccl.so.2.12.12" "$src/libnccl.so"
common=(-O2 -std=c++14 -DOMPI_SKIP_MPICXX=1 -DNCCL_NVTX_H_ -I"$mpi/include" -I"$cuda/include" -I"$src")
g++ "${common[@]}" -I"$PWD/vendor/msccl/include" -MMD -MF "$out/headers.d" -c nic/layout.cc -o "$out/layout.o"
g++ "${common[@]}" -c nic/phase.cc -o "$out/phase.o"
make -j2 -C "$src" MPI=1 MPI_HOME="$mpi" CUDA_HOME="$cuda" \
  NVCUFLAGS="-O3 -std=c++14 -gencode=arch=compute_80,code=sm_80 -I$src -I$PWD/nic -I$mpi/include -DMPI_SUPPORT -DOMPI_SKIP_MPICXX=1" \
  NVLDFLAGS="$out/phase.o $out/layout.o -L$src -lnccl -L$mpi/lib -lmpi -L$cuda/lib64 -lcudart -ldl -lpthread -lrt" \
  ../build/all_gather_perf ../build/all_reduce_perf
mkdir "$out/bin"
for bin in "$out"/tests/build/*_perf; do
  cp "$bin" "$out/bin/"
  ldd "$bin" | grep -E 'libnccl|libmpi|libcudart|not found'
  sha256sum "$bin"
done
