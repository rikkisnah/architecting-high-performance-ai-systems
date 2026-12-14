# #ai-assisted with Claude (Anthropic) with human supervision
"""NCCL all_reduce on ONE GPU with debug logging, to learn how to read the log.

Run (ranks algo): world size 1 is the default; 2 runs two ranks sharing the GPU
(unsupported by NCCL, needs NCCL_MULTI_RANK_GPU_ENABLE=1) so NCCL must plan.
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,ENV \
  NCCL_DEBUG_FILE=/tmp/nccl.%h.%p.log python nccl_log.py 2 Ring
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world_size, algo):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    if algo:
        os.environ["NCCL_ALGO"] = algo            # must be set before init_process_group
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            device_id=torch.device("cuda:0"))
    x = torch.ones(1 << 24, device="cuda")        # 64 MiB of fp32
    dist.all_reduce(x)
    torch.cuda.synchronize()
    print(f"rank {rank}: all_reduce ok, x[0] = {x[0].item()}, NCCL_ALGO = {algo}", flush=True)
    dist.destroy_process_group()


def main():
    world_size = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    algo = sys.argv[2] if len(sys.argv) > 2 else None
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"    # only matters for world_size > 1
    mp.spawn(worker, args=(world_size, algo), nprocs=world_size)


if __name__ == "__main__":
    main()
