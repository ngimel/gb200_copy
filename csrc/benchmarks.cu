#include <ATen/ceil_div.h>
#include <Python.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/driver_api.h>
#include <cuda/pipeline>
#include <cuda_runtime.h>
#include <torch/library.h>
#include <torch/types.h>
#include <cuda/barrier>
#include <cuda/ptx>
#include <cuda/std/array>
#include <nvml.h>


static struct PyModuleDef gb200_moe_sol_module = {
    PyModuleDef_HEAD_INIT, "gb200_moe_sol_cpp", NULL, -1, NULL};

PyMODINIT_FUNC PyInit_gb200_moe_sol_cpp(void) {
  return PyModule_Create(&gb200_moe_sol_module);
}

struct CopyArgs {
  uint8_t *dst;
  uint8_t const *src;
  int64_t size0;
  int64_t size1;
  int64_t dst_s0;
  int64_t src_s0;
};

__global__ void device_copy_k(CopyArgs const args) {
#pragma unroll
  for (int64_t pos0 = blockIdx.x; pos0 < args.size0; pos0 += gridDim.x) {
// load 16B per thread
#pragma unroll
    for (int64_t pos1 = threadIdx.x * 16; pos1 < args.size1;
         pos1 += blockDim.x * 16) {
      uint4 *dst_uint4 =
          reinterpret_cast<uint4 *>(args.dst + pos0 * args.dst_s0 + pos1);
      uint4 const *src_uint4 =
          reinterpret_cast<uint4 const *>(args.src + pos0 * args.src_s0 + pos1);
      __stcg(dst_uint4, __ldcg(src_uint4));
    }
  }
}

__global__ void device_copy_with_memcpy_k(CopyArgs const args) {
  int total_threads = blockDim.x * gridDim.x;
  int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
  for (int64_t pos0 = thread_id; pos0 < args.size0; pos0 += total_threads) {
    cudaError_t err = cudaErrorApiFailureBase;
    err = cudaMemcpyAsync(args.dst + pos0 * args.dst_s0,
                    args.src + pos0 * args.src_s0,
                    args.size1,
                    cudaMemcpyDeviceToDevice,
                    cudaStreamFireAndForget); // cudaStreamFireAndForget or cudaStreamTailLaunch ?
    if (err != cudaSuccess) {
      printf("CUDA kernel launch failed: %d: %s\n",int(err), cudaGetErrorString(err));
    }
  }
}

extern __shared__ void* _shmem[];

using barrier_t = cuda::barrier<cuda::thread_scope_block>;

struct TmaSharedMemory {
  // Let's use 128 KB of shmem
  static constexpr int kShmemBPerWarp = 4096;
  cuda::std::array<uint8_t, 32 * kShmemBPerWarp> staging;
  barrier_t barrier[32]; // 1 barrier per warp
};

__global__ void device_copy_tma_k(CopyArgs const args) {
  bool is_warp_leader = threadIdx.x % 32 == 0;
  if (!is_warp_leader) {
    return;
  }
  TmaSharedMemory& shmem = *reinterpret_cast<TmaSharedMemory*>(_shmem);
  const unsigned int current_warp_id = __shfl_sync(0xFFFFFFFF, threadIdx.x / 32, 0);
  const unsigned int num_warps = (blockDim.x + 31) / 32;
  barrier_t& barrier = shmem.barrier[current_warp_id];
  init(&barrier, 1);
  int B_per_warp = TmaSharedMemory::kShmemBPerWarp;
  uint8_t* sh_ptr = shmem.staging.data() + current_warp_id * B_per_warp;
  for (int64_t pos0 = blockIdx.x; pos0 < args.size0; pos0 += gridDim.x) {
    for (int64_t pos1 = current_warp_id * B_per_warp; pos1 < args.size1; pos1 += num_warps * B_per_warp) {
      uint8_t *dst = args.dst + pos0 * args.dst_s0 + pos1;
      uint8_t const* src = args.src + pos0 * args.src_s0 + pos1;
      // gmem --> smem
      cuda::device::memcpy_async_tx(sh_ptr, src, cuda::aligned_size_t<16>(B_per_warp), barrier);
      cuda::device::barrier_expect_tx(
          barrier,
          B_per_warp);
      barrier_t::arrival_token ready_token = barrier.arrive();
      barrier.wait(cuda::std::move(ready_token));
      // smem --> gmem
      cuda::ptx::cp_async_bulk(
          cuda::ptx::space_global,
          cuda::ptx::space_shared,
          dst,
          sh_ptr,
          B_per_warp);
      cuda::device::experimental::cp_async_bulk_commit_group();
      cuda::device::experimental::cp_async_bulk_wait_group_read<0>();
    }
  }
}

void device_copy(torch::Tensor dst, torch::Tensor src, int64_t num_cta,
                 int64_t num_threads, std::string method) {
  TORCH_CHECK(dst.is_cuda(), "Tensor must be on CUDA device");
  TORCH_CHECK(dst.stride(-1) == 1, "Tensor must be contiguous on last dim");
  TORCH_CHECK(dst.dtype() == torch::kUInt8, "Tensor must be int8");
  TORCH_CHECK(src.dtype() == torch::kUInt8, "Tensor must be int8");
  TORCH_CHECK(src.dim() == 2);
  TORCH_CHECK(dst.dim() == 2);
  TORCH_CHECK(dst.size(1) % 128 == 0); // align 128B

  CopyArgs args;
  args.dst = dst.data_ptr<uint8_t>();
  args.src = src.data_ptr<uint8_t>();
  args.size0 = dst.size(0);
  args.size1 = dst.size(1);
  args.dst_s0 = dst.stride(0);
  args.src_s0 = src.stride(0);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dst.device().index());
  if (method == "simple") {
    device_copy_k<<<num_cta, num_threads, 0, stream>>>(
        args);
  } else if (method == "device_memcpy") {
    device_copy_with_memcpy_k<<<num_cta, num_threads, 0,
                                stream>>>(args);
  } else if (method == "host_memcpy") {
    TORCH_CHECK(src.is_contiguous());
    TORCH_CHECK(dst.is_contiguous());
    cudaMemcpyAsync(args.dst,
                      args.src, args.size0 * args.size1,
                      cudaMemcpyDeviceToDevice,
                    stream);
  } else if (method == "tma") {
    TORCH_CHECK(args.size1 % TmaSharedMemory::kShmemBPerWarp == 0, "args.size1 (", args.size1, ") must be multiple of TmaSharedMemory::kShmemBPerWarp (", TmaSharedMemory::kShmemBPerWarp, ")");
    cudaFuncSetAttribute(
      device_copy_tma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TmaSharedMemory));
    device_copy_tma_k<<<num_cta, num_threads, sizeof(TmaSharedMemory),
                                stream>>>(args);
  } else {
    TORCH_CHECK(false, "Unknown method: ", method);
  }

  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess,
              "CUDA kernel launch failed: ", cudaGetErrorString(err));
}

#define __CUCHECK(stmt, cond_str)					\
	do {								\
		CUresult result = (stmt);				\
		if (CUDA_SUCCESS != result) {				\
			const char *err_str = NULL;			\
			cuGetErrorString(result, &err_str);		\
			TORCH_CHECK(false, "Assertion \"", cond_str, " != cudaSuccess\" failed at ", __FILE__, ":", __LINE__, " error=", result, "(", err_str, ")"); \
		}							\
        } while (0)

#define CUCHECK(stmt) __CUCHECK(stmt, #stmt)

#define NVML_ASSERT(x) do { \
    nvmlReturn_t nvmlResult = (x); \
    if ((nvmlResult) != NVML_SUCCESS) { \
        std::stringstream errmsg; \
        errmsg << "NVML_ERROR: [" << nvmlErrorString(nvmlResult) << "] in expression " << #x << " in " << __PRETTY_FUNCTION__ << "() : " << __FILE__ << ":" <<  __LINE__ << std::endl; \
        TORCH_CHECK(false, errmsg.str()); \
    }  \
} while ( 0 )

inline void setOptimalCpuAffinity(int cudaDeviceID) {
#ifdef _WIN32
    // NVML doesn't support setting affinity on Windows
    return;
#endif
    nvmlDevice_t device;
    CUuuid dev_uuid;

    std::stringstream s;
    std::unordered_set <unsigned char> dashPos {0, 4, 6, 8, 10};

    CUCHECK(cuDeviceGetUuid(&dev_uuid, cudaDeviceID));

    s << "GPU";
    for (int i = 0; i < 16; i++) {
        if (dashPos.count(i)) {
            s << '-';
        }
        s << std::hex << std::setfill('0') << std::setw(2) << (0xFF & (int)dev_uuid.bytes[i]);
    }

    NVML_ASSERT(nvmlDeviceGetHandleByUUID(s.str().c_str(), &device));
    nvmlReturn_t result = nvmlDeviceSetCpuAffinity(device);
    if (result != NVML_ERROR_NOT_SUPPORTED) {
        NVML_ASSERT(result);
    }
}


torch::Tensor alloc_on_cpu_addressable_by_gpu(int64_t size, std::string method) {
  int targetDeviceId = torch::cuda::current_device();

  CUmemAllocationProp cpu_prop = {};
  cpu_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  cpu_prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  cpu_prop.location.id = 0; // set later to NUMA ID
  cpu_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

  CUmemAccessDesc accessDesc = {};
  accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  accessDesc.location.id = targetDeviceId;
  accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  size_t granularity = 0;
  CUCHECK(cuMemGetAllocationGranularity(&granularity, &cpu_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

  size_t aligned_size = ((size + granularity - 1) / granularity) * granularity;
  // printf("Allocating GPU memory: %lu bytes (aligned to %lu from %ld)\n", aligned_size, granularity, size);


  CUcontext targetCtx;

  // Before allocating host memory, set correct NUMA affinity
  setOptimalCpuAffinity(targetDeviceId);
  CUCHECK(cuDevicePrimaryCtxRetain(&targetCtx, targetDeviceId));
  CUCHECK(cuCtxSetCurrent(targetCtx));
  if (method == "cuMemHostAlloc") {

    void* cpu_ptr2 = nullptr;
    CUCHECK(cuMemHostAlloc(&cpu_ptr2, aligned_size, CU_MEMHOSTALLOC_PORTABLE));
    auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
    return torch::from_blob(reinterpret_cast<void*>(cpu_ptr2), {size}, options);
  }
  TORCH_CHECK(method == "cuMemMap");
  CUCHECK(cuDeviceGetAttribute(&cpu_prop.location.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, targetDeviceId));
  CUmemGenericAllocationHandle cpu_handle;
  CUCHECK(cuMemCreate(&cpu_handle, aligned_size, &cpu_prop, 0));

  // printf("Allocating CPU memory: %lu bytes\n", aligned_size);
  CUdeviceptr cpu_ptr = 0;
  CUCHECK(cuMemAddressReserve(&cpu_ptr, aligned_size, granularity, 0ULL /* hint */, 0ULL));
  CUCHECK(cuMemMap(cpu_ptr, aligned_size, 0, cpu_handle, 0ULL));
  CUCHECK(cuMemSetAccess(cpu_ptr, aligned_size, &accessDesc, 1));

  auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
  return torch::from_blob(reinterpret_cast<void*>(cpu_ptr), {size}, options);
}

TORCH_LIBRARY_FRAGMENT(gb200_moe_sol, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "gb200_moe_sol::device_copy(Tensor dst, Tensor src, "
      "int num_cta, int num_threads, str method) -> ()"));
  m.def(TORCH_SELECTIVE_SCHEMA("gb200_moe_sol::alloc_on_cpu_addressable_by_gpu(int size, str method) -> Tensor"));
  m.impl(TORCH_SELECTIVE_NAME("gb200_moe_sol::alloc_on_cpu_addressable_by_gpu"),
         TORCH_FN(alloc_on_cpu_addressable_by_gpu));
}

TORCH_LIBRARY_IMPL(gb200_moe_sol, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME("gb200_moe_sol::device_copy"),
         TORCH_FN(device_copy));
}
