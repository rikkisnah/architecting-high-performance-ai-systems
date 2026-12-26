#!/bin/bash
# Chapter 11B, "Job Scheduling: Placement, Fair Share, and Preemption"
# Section: "Gang scheduling and topology-aware placement" > "Placing the job with Slurm"
# Note: Not runnable as is: keeps the chapter's <yy.mm> and <other flags from Chapter 8> placeholders.
#SBATCH --job-name=llm-pretrain
#SBATCH --account=pretrain
#SBATCH --partition=hgx
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --switches=1@2:00:00
#SBATCH --time=2-00:00:00

head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun --container-image=nvcr.io#nvidia/pytorch:<yy.mm>-py3 \
     --container-mounts=/lustre:/lustre \
  torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=$head:29500 \
    pretrain_gpt.py --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 2 <other flags from Chapter 8>
