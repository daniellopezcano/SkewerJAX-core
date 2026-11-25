#!/bin/bash
# SkewerJAX MPI validation on several GPU nodes (SLURM): setting "mpi-gpu", one rank per GPU, compared with one process
# (on rank 0's GPU) in the same job (scripts/cluster/validate_parallel.py; docs/testing.md, "On a cluster").
#
#   sbatch scripts/cluster/slurm_mpi_gpu.sbatch                                    # synthetic input (no data needed)
#   DATA_ARGS="--data /path/to/TNG50-4 --snap 25" sbatch scripts/cluster/slurm_mpi_gpu.sbatch
#
# --gpus-per-task=1 makes SLURM give every rank one GPU (CUDA_VISIBLE_DEVICES), which configure_parallel("mpi-gpu")
# keeps; without it, configure_parallel picks the GPU of the local rank among the node's. Set --ntasks-per-node to the
# GPUs per node and --cpus-per-task to the node's cores / its GPUs. Adapt the partition, account, REPO, ENV and --mpi.
#SBATCH --job-name=sjx-validate-gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=sjx-validate-gpu-%j.out
##SBATCH --partition=...
##SBATCH --account=...
set -euo pipefail
REPO=${REPO:-$HOME/SkewerJAX-core}
ENV=${ENV:-sjx-core}
DATA_ARGS=${DATA_ARGS:---toy}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # JAX would otherwise reserve 75% of each GPU at start
echo "job $SLURM_JOB_ID: $SLURM_NNODES nodes ($SLURM_JOB_NODELIST), $SLURM_NTASKS ranks, one GPU each"
srun --mpi=pmix --cpu-bind=none python "$REPO/scripts/cluster/validate_parallel.py" \
    --setting mpi-gpu $DATA_ARGS --threads "$SLURM_CPUS_PER_TASK" --json "sjx-validate-gpu-$SLURM_JOB_ID.json"
