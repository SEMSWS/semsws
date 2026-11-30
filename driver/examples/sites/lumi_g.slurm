#!/bin/bash
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:20:00
#SBATCH --account=YOUR_PROJECT
# LUMI-G: 8 GCDs a node; 4 shots x 2 GCDs at once.
cat > doctor_run.yaml <<YAML
run:
  binary: semsws
  scheduler: slurm
  ranks_per_shot: 2
  shots_per_job: 4
  device_kind: hip
YAML
semsws-driver doctor --config doctor_run.yaml --workdir doctor_lumi --probe --bench
