#!/bin/bash
# The program every MPI rank runs under HTCondor (htcondor_mpi.sub, via openmpiscript; htcondor_node_check.sub, via
# node_check.sh): activate the environment, then the validation. Arguments: SETTING [DATA ARGS...].
# Adapt ENV (and the conda location) to the execute machines.
set -euo pipefail
ENV=${ENV:-sjx-core}
SETTING=$1; shift
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1
[ "$SETTING" = mpi-gpu ] && export XLA_PYTHON_CLIENT_PREALLOCATE=false
HERE=$(cd "$(dirname "$0")" && pwd)
exec python "$HERE/validate_parallel.py" --setting "$SETTING" "$@"
