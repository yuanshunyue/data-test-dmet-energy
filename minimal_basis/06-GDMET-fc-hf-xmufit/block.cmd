#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
###SBATCH -q debug
#SBATCH --cpus-per-task=16
#SBATCH --time=12:30:00
#SBATCH --reservation=changroup_standingres
#SBATCH --mem=480G

ulimit -t unlimited
pwd
date

source /central/home/syuan/.bashrc
export TMPDIR=/central/scratch/syuan
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mamba activate pyscf-v2.7.0
mamba info
mamba list
export PYTHONPATH=/central/groups/changroup/members/syuan/20240529-test-libdmet2/202502_beta_eff/fftisdf-main:/central/groups/changroup/members/syuan/20240529-test-libdmet2/202502_beta_eff/libdmet2-20250207:/central/groups/changroup/members/syuan/20240529-test-libdmet2/202502_beta_eff/fftisdf-for-dmet/src/scripts

echo "PYTHONPATH: $PYTHONPATH"
srun -n 1 --cpu-bind=cores -c 16 python CCO-GDMET.py
echo "finished"

