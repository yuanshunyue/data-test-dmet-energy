#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
###SBATCH -q debug
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --reservation=changroup_standingres
###SBATCH --mem=480G
###SBATCH --nodelist=hpc-81-37

ulimit -t unlimited
pwd
date

mamba info
mamba list

source /central/home/syuan/.bashrc
export TMPDIR=/central/scratch/syuan
export OMP_NUM_THREADS=16

export PYTHONPATH=/central/groups/changroup/members/syuan/20240529-test-libdmet2/202502_beta_eff/libdmet2-20250207

echo "PYTHONPATH: $PYTHONPATH"
srun -n 1 --cpu-bind=cores -c 16 python CCO-GDMET.py
echo "finished"

