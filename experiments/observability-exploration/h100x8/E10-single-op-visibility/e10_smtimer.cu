// E10 side test: is %globaltimer the same clock on every SM of one GPU?
// One block per SM (gridDim = number of SMs, cooperative launch). In round k the block whose index is k % gridDim is the
// releaser: it waits until every block has arrived at the round, reads its timer, stores it, and then sets the round flag.
// Every other block spins on the flag with a relaxed load and reads its timer when it sees it.
// rec[(round * gridDim + block) * 2 + 0] = physical SM id, [1] = timer read (releaser: before its flag store; others: after they saw it).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
namespace cg = cooperative_groups;
#define CU_CHECK(x) TORCH_CHECK((x) == cudaSuccess, "CUDA error: ", cudaGetErrorString(cudaGetLastError()))
__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int ld_rlx(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx(int* p, int v) { asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ int smid() { int s; asm("mov.u32 %0, %smid;" : "=r"(s)); return s; }

__global__ void smtimer_kernel(int* flag, int rounds, long long* rec) {
    if (threadIdx.x != 0) return;   // one thread per block; the grid sync below still needs every thread? no: cg grid sync requires all threads -> handled by early-return being disallowed, so use thread 0 only via gridDim*1 threads
    const int nb = gridDim.x, b = blockIdx.x;
    for (int k = 0; k < rounds; ++k) {
        cg::this_grid().sync();
        const int rel = k % nb;
        long long t;
        if (b == rel) {
            // give the others time to reach their spin loop
            const uint64_t t0 = gtimer(); while (gtimer() - t0 < 3000) {}
            t = static_cast<long long>(gtimer()); st_rlx(flag, k + 1);
        } else {
            while (ld_rlx(flag) != k + 1) {}
            t = static_cast<long long>(gtimer());
        }
        rec[(static_cast<long long>(k) * nb + b) * 2 + 0] = smid(); rec[(static_cast<long long>(k) * nb + b) * 2 + 1] = t;
    }
}

torch::Tensor smtimer(int blocks, int rounds) {
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto rec = torch::zeros({static_cast<long long>(rounds) * blocks * 2}, opts);
    auto flag = torch::zeros({32}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    int* fp = flag.data_ptr<int>(); long long* rp = reinterpret_cast<long long*>(rec.data_ptr<int64_t>());
    void* args[] = {&fp, &rounds, &rp};
    CU_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(smtimer_kernel), dim3(blocks), dim3(1), args, 0, at::cuda::getCurrentCUDAStream()));
    CU_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
    return rec;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("smtimer", &smtimer); }
