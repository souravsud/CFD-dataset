#!/bin/bash
# Run fresh/mapped variants one after another: nohup ./run_serial.sh A1_fromA3 B2 B3 > serial.log 2>&1 &
cd "$(dirname "$0")" || exit 1
for V in "$@"; do
    echo "$(date '+%F %T') === $V"
    ./solve_variant.sh "$V" && echo "$(date '+%F %T') $V done" || echo "$(date '+%F %T') $V FAILED"
done
echo "$(date '+%F %T') all finished"
