#!/usr/bin/env python3
"""
Quick multi-GPU PyTorch sanity test for Slurm.

Run with torchrun, e.g.:
  torchrun --standalone --nproc_per_node=4 train.py
"""

import os
import time

import torch
import torch.distributed as dist


def setup_distributed() -> tuple[int, int, int]:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPUs.")

    rank, local_rank, world_size = setup_distributed()

    device = torch.device(f"cuda:{local_rank}")
    gpu_name = torch.cuda.get_device_name(local_rank)

    # Small per-rank tensor and a global all-reduce check.
    tensor = torch.tensor([rank + 1.0], device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    expected = world_size * (world_size + 1) / 2
    ok = torch.isclose(tensor.cpu(), torch.tensor([expected])).item()

    print(
        f"[rank {rank}/{world_size}] local_rank={local_rank} "
        f"device={gpu_name} all_reduce_sum={tensor.item():.1f} "
        f"expected={expected:.1f} pass={ok}",
        flush=True,
    )

    # Keep all ranks alive briefly so logs are easy to read.
    dist.barrier()
    time.sleep(1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
