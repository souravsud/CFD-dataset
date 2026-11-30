#!/bin/bash
# Decompose (latest time only), solve and reconstruct one variant:
#   nohup ./solve_variant.sh A1 &
# One rank per physical core (no SMT); rank count from decomposeParDict.
# For a run that is already decomposed use resume_variant.sh instead
# (decomposePar -force would wipe its processor dirs).
cd "$(dirname "$0")/runs/$1" || exit 1
. ../../foam_env.sh
NP=$(awk '/^numberOfSubdomains/{gsub(";","");print $2}' system/decomposeParDict)
decomposePar -force -latestTime > log.decomposePar 2>&1 || exit 1
LOG=log.simpleFoam.resume_$(date +%Y%m%d_%H%M)
mpirun -np "$NP" --map-by core --bind-to core --report-bindings \
    simpleFoam -parallel > "$LOG" 2>&1 || exit 1
reconstructPar -latestTime > log.reconstructPar 2>&1 || exit 1
rm -rf processor*
postProcess -func writeCellCentres -latestTime > log.writeCellCentres 2>&1
