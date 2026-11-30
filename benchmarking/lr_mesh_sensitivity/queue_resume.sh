#!/bin/bash
# Run variants serially after an optional running job finishes:
#   nohup ./queue_resume.sh <wait_pid|-> A1 A2 > queue.log 2>&1 &
# Each variant still decomposed on its old rank count is reconstructed at its
# latest processor time, re-decomposed to NP ranks, then resumed with
# resume_variant.sh. Old processor dirs are kept in _np<old>_backup/.
cd "$(dirname "$0")" || exit 1
NP=12
WAIT=$1; shift
if [ "$WAIT" != "-" ]; then
    echo "$(date '+%F %T') waiting for PID $WAIT"
    while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
fi
for V in "$@"; do
    echo "$(date '+%F %T') === $V"
    (
        set -e
        cd "runs/$V"
        . ../../foam_env.sh
        OLD=$(awk '/^numberOfSubdomains/{gsub(";","");print $2}' system/decomposeParDict)
        if [ "$OLD" != "$NP" ]; then
            T=$(ls -d processor0/[0-9]* | xargs -n1 basename | sort -g | tail -1)
            echo "reconstruct $V at time $T (np $OLD -> $NP)"
            reconstructPar -time "$T" > "log.reconstructPar.$T" 2>&1
            [ -f "$T/U" ] && [ -f "$T/p" ] && [ -f "$T/epsilon" ]
            mkdir -p "_np${OLD}_backup"
            mv processor* "_np${OLD}_backup/"
            [ -f log.simpleFoam ] && mv log.simpleFoam "log.simpleFoam.np${OLD}"
            sed -i "s/^numberOfSubdomains .*/numberOfSubdomains $NP;/" system/decomposeParDict
            sed -i 's/^writeInterval   5000;/writeInterval   1000;/' system/controlDict
            decomposePar -force -time "$T" > "log.decomposePar.np$NP" 2>&1
        fi
    ) || { echo "$(date '+%F %T') $V prep FAILED, skipping"; continue; }
    ./resume_variant.sh "$V" && echo "$(date '+%F %T') $V done" \
        || echo "$(date '+%F %T') $V solve FAILED (exit $?)"
done
echo "$(date '+%F %T') queue finished"
