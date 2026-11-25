#!/bin/bash
# One machine on its own (any scheduler, or none): the MPI validation with RANKS ranks on localhost, which imitates
# several nodes on one machine (each rank has its own process, its share of the cores or its GPU, and exchanges its
# cells through MPI). Used by htcondor_node_check.sub as an ordinary job; also runnable by hand:
#
#   bash scripts/cluster/node_check.sh mpi-cpu 4 --toy
#   bash scripts/cluster/node_check.sh mpi-gpu 2 --data /path/to/TNG50-4 --snap 25
set -euo pipefail
SETTING=${1:-mpi-cpu}; RANKS=${2:-2}; shift 2 || true
ARGS=("$@"); [ ${#ARGS[@]} -eq 0 ] && ARGS=(--toy)
ENV=${ENV:-sjx-core}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
HERE=$(cd "$(dirname "$0")" && pwd)
echo "node $(hostname): $SETTING on $RANKS local ranks"
[ "$SETTING" = mpi-gpu ] && export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec mpirun -n "$RANKS" --oversubscribe --bind-to none -x XLA_PYTHON_CLIENT_PREALLOCATE -x PATH \
    python "$HERE/validate_parallel.py" --setting "$SETTING" "${ARGS[@]}"
