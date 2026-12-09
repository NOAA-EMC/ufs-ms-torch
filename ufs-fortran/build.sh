#!/bin/bash
# Build ufs_model (UFS atmosphere with the MPAS dynamical core) that matches ufs-ms-torch.
#
#   ufs-fortran/build.sh SRC BUILD [cmake options]   fetch the sources into SRC, apply patches/, build in BUILD
#   ufs-fortran/build.sh --fetch-only SRC            fetch and patch only
#
# The compilers and libraries (MPI, ESMF, FMS, NetCDF, PnetCDF, PIO, NCEPLIBS) come from the environment, as for
# any UFS build: set CC, CXX, FC and CMAKE_PREFIX_PATH (and ESMFMKFILE), or load a spack-stack environment.
set -euo pipefail

# path in the source tree | repository | commit
PINS="
.                                                     https://github.com/ufs-community/ufs-weather-model    058c7dd230e515175364650b6c86ace1e4254572
CMakeModules                                          https://github.com/noaa-emc/CMakeModules              69049ec0c26b3160c3dbe1980b2feb78470a37a6
UFSATM                                                https://github.com/NOAA-EMC/ufsatm                    215b648f7eba0cd4a9157d95440b06c29a20389e
UFSATM/ccpp/framework                                 https://github.com/NCAR/ccpp-framework                4005db4eec70c4c65099571657e5629f42c6e97a
UFSATM/ccpp/physics                                   https://github.com/ufs-community/ccpp-physics         5ef5adc0c0d8be32dab92dccb987870b1fca79ce
UFSATM/ccpp/physics/physics/MP/TEMPO/tempo_v3         https://github.com/NCAR/TEMPO                         2856696dc2598923be433228c121267bad52a1b4
UFSATM/ccpp/physics/physics/Radiation/RRTMGP/rte-rrtmgp https://github.com/NCAR/rte-rrtmgp                  41c5fcd950fed09b8afe186dede266824eca7fd3
UFSATM/ccpp/physics/physics/CONV/C3                    https://github.com/ufs-community/c3                   24fd7fc0483930abbeb5fff0cceea26511250e25
UFSATM/ccpp/physics/physics/SFC_Layer/MYNN/MYNN       https://github.com/NCAR/MYNN-SFC                      cce9a5fc4479749f489be24020e5c06c3e4202d4
UFSATM/mpas/MPAS-Model                                https://github.com/ufs-community/MPAS-Model           16c8c4ca62e339569a975bd0bcd831a8b0d0eba8
"
# patches/<name> applies to the repository at this path
PATCHED="ufs-weather-model:. ufsatm:UFSATM ccpp-physics:UFSATM/ccpp/physics TEMPO:UFSATM/ccpp/physics/physics/MP/TEMPO/tempo_v3 rte-rrtmgp:UFSATM/ccpp/physics/physics/Radiation/RRTMGP/rte-rrtmgp MPAS-Model:UFSATM/mpas/MPAS-Model"

fetch_only=0
if [ "${1:-}" = --fetch-only ]; then fetch_only=1; shift; fi
[ $# -ge $((2 - fetch_only)) ] || { sed -n '4,8p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
src=$1; shift
[ $fetch_only = 1 ] || { build=$1; shift; }

if [ ! -e "$src/.fetched" ]; then
  echo "$PINS" | while read -r path url commit; do
    [ -n "$path" ] || continue
    mkdir -p "$src/$path"
    git -C "$src/$path" init -q
    git -C "$src/$path" fetch -q --depth 1 "$url" "$commit"
    git -C "$src/$path" checkout -q FETCH_HEAD
  done
  for entry in $PATCHED; do
    name=${entry%%:*}; path=${entry#*:}
    for p in "$here"/patches/"$name"/*.patch; do
      [ -e "$p" ] || continue
      GIT_COMMITTER_NAME=build GIT_COMMITTER_EMAIL=build@localhost git -C "$src/$path" am -q "$p"
    done
  done
  touch "$src/.fetched"
fi
[ $fetch_only = 1 ] && exit 0

cmake -S "$src" -B "$build" -DAPP=ATMMPAS -DCCPP_SUITES=MPAS_GFS_v17_target -DMPAS_DOUBLE_PRECISION=ON \
  -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$build" -j "${BUILD_JOBS:-8}"
echo "built $build/ufs_model"
