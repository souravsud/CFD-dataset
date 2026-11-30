#!/bin/bash
# blockMesh + checkMesh for one variant: ./mesh_variant.sh A1
cd "$(dirname "$0")/runs/$1" || exit 1
. ../../foam_env.sh
blockMesh > log.blockMesh 2>&1 && checkMesh > log.checkMesh 2>&1
