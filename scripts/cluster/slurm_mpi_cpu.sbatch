#!/bin/bash
# SkewerJAX MPI validation on several CPU nodes (SLURM): setting "mpi-cpu", every rank on its share of a node's cores,
# compared with one process in the same job (scripts/cluster/validate_parallel.py; docs/testing.md, "On a cluster").
#
#   sbatch scripts/cluster/slurm_mpi_cpu.sbatch                                    # synthetic input (no data needed)
#   DATA_ARGS="--data /path/to/TNG50-4 --snap 25" sbatch scripts/cluster/slurm_mpi_cpu.sbatch
#
# Adapt: the partition / account lines, REPO and ENV, and --mpi to the PMI your cluster's SLURM uses (pmix or pmi2:
# `srun --mpi=list`). mpi4py must be built against an MPI that this srun can start (the cluster's MPI is the safest:
# `pip install --no-binary=mpi4py mpi4py` after `module load openmpi`; conda-forge's openmpi works with --mpi=pmix
# on many clusters). One rank per node is the usual choice on CPU nodes; two per node also tests the ranks sharing one.
#SBATCH --job-name=sjx-validate-cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=sjx-validate-cpu-%j.out
##SBATCH --partition=...
##SBATCH --account=...
set -euo pipefail
REPO=${REPO:-$HOME/SkewerJAX-core}          # this repository on the cluster
ENV=${ENV:-sjx-core}                        # its conda environment (environment.yml, with mpi4py)
DATA_ARGS=${DATA_ARGS:---toy}               # or "--data <simulation folder> --snap <n>"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1                    # SkewerJAX sets its own threads per rank (configure_parallel)
echo "job $SLURM_JOB_ID: $SLURM_NNODES nodes ($SLURM_JOB_NODELIST), $SLURM_NTASKS ranks, $SLURM_CPUS_PER_TASK cores each"
srun --mpi=pmix --cpu-bind=none python "$REPO/scripts/cluster/validate_parallel.py" \
    --setting mpi-cpu $DATA_ARGS --threads "$SLURM_CPUS_PER_TASK" --json "sjx-validate-cpu-$SLURM_JOB_ID.json"
