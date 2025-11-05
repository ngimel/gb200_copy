
## Build & Install

```bash
TORCH_CUDA_ARCH_LIST=10.0 pip install --no-build-isolation -v .
```

## Memory benchmarks
```bash
python benchmark_memory.py D2D
python benchmark_memory.py H2D_cuMemHostAlloc
torchrun --standalone --nproc-per-node=2 benchmark_memory.py Nvl2D
```
