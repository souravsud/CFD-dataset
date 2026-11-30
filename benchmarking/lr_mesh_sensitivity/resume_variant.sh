#!/bin/bash
# Resume an already-decomposed variant from its latest time (no decomposePar):
#   nohup ./resume_variant.sh A3 &
# One rank per physical core (no SMT); rank count from decomposeParDict.
cd "$(dirname "$0")/runs/$1" || exit 1
. ../../foam_env.sh
NP=$(awk '/^numberOfSubdomains/{gsub(";","");print $2}' system/decomposeParDict)
LOG=log.simpleFoam.resume_$(date +%Y%m%d_%H%M)
mpirun -np "$NP" --map-by core --bind-to core --report-bindings \
    simpleFoam -parallel > "$LOG" 2>&1 || exit 1
reconstructPar -latestTime > log.reconstructPar 2>&1 || exit 1
rm -rf processor*
postProcess -func writeCellCentres -latestTime > log.writeCellCentres 2>&1
