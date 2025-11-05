"""
TORCH_CUDA_ARCH_LIST=10.0 pip install -v --no-build-isolation . && \
PYTHONPATH=../ python test.py
PYTHONPATH=../ torchrun --standalone --nproc-per-node=2 test.py
"""

import json
import argparse
import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from collections import defaultdict
import gb200_moe_sol  # Registers kernels
from gb200_moe_sol.benchmark_fn import benchmark_fn
from functools import lru_cache
kernels = torch.ops.gb200_moe_sol

AVAILABLE_TEST_TYPES = [
    "D2D",
    "H2D_cuMemHostAlloc",
    "H2D_cuMemMap",
    "D2H_cuMemHostAlloc",
    "D2H_cuMemMap",
    "Nvl2D",
    "D2Nvl",
]
argparser = argparse.ArgumentParser()
argparser.add_argument(
    "test_type",
    type=str,
    help=f"""Memory transfer type in X2Y format, where X is the source and Y is the destination. \
X and Y can be one of the following: D (device), H (host), Nvl (NVL). \
For H2D and D2H, the method of allocation for the CPU tensor must be specified, for instance: H2D_cuMemHostAlloc or D2H_cuMemMap. \
Available options: {', '.join(AVAILABLE_TEST_TYPES)}
""")
args = argparser.parse_args()
assert args.test_type in AVAILABLE_TEST_TYPES, f"Unknown test type: {args.test_type}"

rank = int(os.environ.get("RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "1"))
torch.cuda.set_device(f"cuda:{rank}")

peer_buf = None
if world_size > 1:
    dist.init_process_group("nccl")

    prev_rank = (rank - 1 + world_size) % world_size
    next_rank = (rank + 1) % world_size

    # SYMMETRIC MEMORY SETUP
    # Allocate a tensor (16GB)
    t = symm_mem.empty(2**34, device="cuda", dtype=torch.uint8)

    # Establish symmetric memory and obtain the handle
    hdl = symm_mem.rendezvous(t, dist.group.WORLD)
    peer_buf = hdl.get_buffer(next_rank, t.shape, t.dtype)


@lru_cache
def alloc_cpu(method: str) -> torch.Tensor:
    return kernels.alloc_on_cpu_addressable_by_gpu(2**34, method=method)
def alloc_src_dst(KB_per_copy, device):
    if device == "D2D":
        src = torch.randint(0, 128, [NUM_SRCS, KB_per_copy * 1024], device="cuda", dtype=torch.uint8)
        dst = torch.empty_like(src)
    elif device.split("_")[0] in ["H2D", "D2H"]:
        num_elems = NUM_SRCS * KB_per_copy * 1024
        cpu_buf = alloc_cpu(method=device.split("_")[1])
        src = cpu_buf[:num_elems].reshape([NUM_SRCS, KB_per_copy * 1024])
        src.copy_(torch.randint(0, 128, src.shape, device=src.device, dtype=torch.uint8))
        src = src.reshape([NUM_SRCS, KB_per_copy * 1024])
        dst = torch.empty_like(src)
        if device == "D2H":
            src, dst = dst, src
    elif device in ["Nvl2D", "D2Nvl"]:
        num_elems = NUM_SRCS * KB_per_copy * 1024
        assert peer_buf is not None, "Symmetric memory not initialized"
        src = peer_buf[:num_elems].reshape([NUM_SRCS, KB_per_copy * 1024])
        dst = torch.randint(0, 128, [NUM_SRCS, KB_per_copy * 1024], device="cuda", dtype=torch.uint8)
        if device == "D2Nvl":
            src, dst = dst, src
    else:
        assert False, f"Unknown device: {device}"
    
    return src, dst

l2_buf = torch.empty([128, 1024, 1024], device="cuda", dtype=torch.uint8)
clear_l2 = lambda: l2_buf.fill_(1)
NUM_SRCS = 64
bench_times = defaultdict(list)

if "Nvl" in args.test_type:
    METHODS = [
        "device_memcpy",
        "simple_128cta",
        "simple_64cta",
        "host_memcpy",
        "tma_4cta",
        "tma_8cta",
        "tma_16cta",
        "tma_32cta",
    ]
elif "2H_" in args.test_type or args.test_type.startswith("H2"):
    METHODS = [
        "host_memcpy",
        "tma_2cta",
        "tma_4cta",
        "tma_8cta",
    ]
else:
    METHODS = [
        "host_memcpy",
        "device_memcpy",
        "tma_16cta",
        "tma_32cta",
        "tma_64cta",
    ]
bench_times["name"] = args.test_type
for KB_per_copy in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
    bench_times["KB_per_copy"].append(KB_per_copy)
    for method in METHODS:
        src, dst = alloc_src_dst(KB_per_copy, args.test_type)

        kernel_method = method
        ctas, threads_per_cta = 4, 4
        if method.startswith("tma"):
            threads_per_cta = 1024
            kernel_method = "tma"
        if method.startswith("simple"):
            threads_per_cta = 1024
            src = src.reshape([512, -1])
            dst = dst.reshape([512, -1])
            kernel_method = "simple"
        if method.endswith("cta"):
            # Format is `xxx_<num_ctas>cta`
            # extract the number of ctas with a regex
            ctas = int(method.split("_")[-1].split("cta")[0])
            kernel_method = "tma"
        if method == "host_memcpy":
            def func():
                for i in range(NUM_SRCS):
                    kernels.device_copy(dst[i:i+1], src[i:i+1], ctas, threads_per_cta, method=method)
        else:
            func = lambda: kernels.device_copy(dst, src, ctas, threads_per_cta, method=kernel_method)
        func()
        assert (dst == src).all().item(), f"{method} failed"
        kernel_launch_str = f"{kernel_method}<<<{ctas}, {threads_per_cta}>>>"
        if "host" in method:
            kernel_launch_str = f"{kernel_method}"
        bench_times[method].append(benchmark_fn(
            func,
            f"{kernel_launch_str:24}{str(list(src.shape)):20}",
            verbose=True,
            cudagraph=True,
            clear_l2=clear_l2,
            repeats=10,
            IO=src.numel() * {
                # read + write
                "D2D": 2,
                # only read OR write from CPU (ignore HBM bandwidth)
                "D2H": 1,
                "H2D": 1,
                # only read OR write, but remote rank is doing the same
                "Nvl2D": 2,
                "D2Nvl": 2,
            }[args.test_type.split("_")[0]],
        ))
if world_size > 1:
    dist.barrier()
if rank == 0:
    print(json.dumps(bench_times))
