# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

"""
PROFILING=1 ncu --force-overwrite \
    -o profile.ncu-rep --import-source yes\
    --section ComputeWorkloadAnalysis --section InstructionStats --section LaunchStats --section MemoryWorkloadAnalysis \
    --section Occupancy --section SchedulerStats --section SourceCounters --section SpeedOfLight_HierarchicalTensorRooflineChart \
    --section WarpStateStats --section SpeedOfLight_RooflineChart --section MemoryWorkloadAnalysis_Chart --section MemoryWorkloadAnalysis_Tables \
    -k regex:kgroup \
    python /home/dhaziza/work/DeepSeekRepro/transpose_to_kgroup.py
"""

import os
from collections.abc import Callable

import torch
import torch.distributed as dist


def benchmark_fn(
    fn: Callable,
    name: str | None = None,
    *,
    cudagraph: bool = False,
    torch_profiler: bool = False,
    warmup_repeats: int = 0,
    repeats: int = 10,
    verbose: bool = False,
    IO: list[torch.Tensor] | int | None = None,
    flops: int = 0,
    clear_l2: Callable | None = None,
) -> float:
    if name is None:
        name = fn.__name__
    # warmup
    fn()
    if "PROFILING" in os.environ:
        return 0.0

    if clear_l2 is not None:
        clear_l2_time = benchmark_fn(clear_l2, warmup_repeats=warmup_repeats, repeats=repeats, cudagraph=cudagraph)
        orig_fn = fn
        fn = lambda: (clear_l2(), orig_fn())
    else:
        clear_l2_time = 0.0

    if cudagraph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()

        def fn_graphed():
            g.replay()

        fn_graphed()
        fn = fn_graphed
    # loop
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    if dist.group.WORLD is not None:
        dist.barrier()
    torch.cuda.synchronize()
    if not cudagraph:
        torch.cuda._sleep(200_000_000)
    for _ in range(warmup_repeats):
        fn()
    ev_start.record()
    for _ in range(repeats):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    # (elapsed_time returns in `ms`)
    dt = (ev_start.elapsed_time(ev_end) - clear_l2_time) / (1000 * repeats)
    if verbose:
        if dt < 0.005:
            time_str = f"{int(dt * 10000000) / 10}us"
        elif dt < 5.0:
            time_str = f"{int(dt * 10000) / 10}ms"
        else:
            time_str = f"{int(dt * 10) / 10}s"
        IO_bytes = 0
        if isinstance(IO, list):
            IO_bytes = sum(
                x.numel() * x.dtype.itemsize for x in IO if isinstance(x, torch.Tensor)
            )
        elif isinstance(IO, int | float):
            IO_bytes = int(IO)
        if IO_bytes <= 0:
            bytes_per_s_str = ""
        else:
            bytes_per_s_str = f" [{int(IO_bytes / dt / (1024 ** 3))} GB/s]"
        if flops <= 0:
            flops_str = ""
        elif flops / dt >= 1e14:
            flops_str = f" [{int(flops / dt / (1000 ** 4))} TFlops]"
        else:
            flops_str = f" [{int(flops / dt / (1000 ** 3))} GFlops]"
        if dist.group.WORLD is not None:
            for rank in range(dist.get_world_size()):
                dist.barrier()
                if rank == dist.get_rank():
                    print(
                        f"[rank {rank}] {name}: {time_str}{flops_str}{bytes_per_s_str}"
                    )
        else:
            print(f"{name}: {time_str}{flops_str}{bytes_per_s_str}")
    # get a trace
    if torch_profiler:
        suffix_rank = ""
        if dist.group.WORLD is not None:
            suffix_rank = f".{dist.get_rank()}"
        name_safe = name.replace(" ", "_").replace("<", "").replace(">", "").replace("[", "").replace("]", "").replace(",", "_")
        profiler = torch.profiler.profile(
            on_trace_ready=lambda p: p.export_chrome_trace(
                f"traces/benchmark_{name_safe}{suffix_rank}.json.gz"
            ),
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
            with_flops=True,
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        )
        torch.cuda.synchronize()
        with profiler:
            pass  # warm up cupti
        if dist.group.WORLD:
            dist.barrier()
        with profiler:
            fn()
            torch.cuda.synchronize()
    return dt
