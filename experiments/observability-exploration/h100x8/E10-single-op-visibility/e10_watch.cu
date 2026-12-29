// E10: receiver-side watcher for single-operation visibility timing.
// Three kernels: poison (write a sentinel into a list of 4-byte words), watch (one lane per word: spin with a relaxed
// system-scope load until the word leaves the sentinel, then read %globaltimer), calib (a local writer and a local watcher
// on the same GPU: measures how late the watcher's loop sees a change it did not cause).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

#define CU_CHECK(x) TORCH_CHECK((x) == cudaSuccess, "CUDA error: ", cudaGetErrorString(cudaGetLastError()))

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int ld_rlx_sys(const int* p) { int v; asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx_sys(int* p, int v) { asm volatile("st.relaxed.sys.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

__global__ void poison_kernel(const int64_t* addrs, int n, int v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st_rlx_sys(reinterpret_cast<int*>(addrs[i]), v);
}

// t_vis[i] = globaltimer right after the first load that returned a value != poison; -1 if the word never changed within timeout_ns.
// t_start[i] = globaltimer when this lane began polling (to prove the watcher was already polling when the store landed).
__global__ void watch_kernel(const int64_t* addrs, int n, int poison, long long timeout_ns, long long* t_start, long long* t_vis, int* seen) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int* w = reinterpret_cast<const int*>(addrs[i]);
    const uint64_t t0 = gtimer(); t_start[i] = static_cast<long long>(t0);
    int v;
    for (unsigned k = 0;; ++k) {
        v = ld_rlx_sys(w);
        if (v != poison) break;
        if ((k & 1023u) == 0u && static_cast<long long>(gtimer() - t0) > timeout_ns) { t_vis[i] = -1; seen[i] = poison; return; }
    }
    t_vis[i] = static_cast<long long>(gtimer()); seen[i] = v;
}

// Block 0 lane 0 watches `word` with the same loop as watch_kernel; block 1 lane 0 writes i into it after a 2 us pause.
// rec[2i] = writer's timer right before its store, rec[2i+1] = watcher's timer right after it saw the value.
__global__ void calib_kernel(int* word, int iters, long long* rec) {
    if (threadIdx.x != 0) return;
    if (blockIdx.x == 0) {
        for (int i = 1; i <= iters; ++i) { while (ld_rlx_sys(word) != i) {} rec[i * 2 + 1] = static_cast<long long>(gtimer()); }
    } else {
        for (int i = 1; i <= iters; ++i) {
            const uint64_t t0 = gtimer(); while (gtimer() - t0 < 2000) {}
            rec[i * 2] = static_cast<long long>(gtimer()); st_rlx_sys(word, i);
        }
    }
}

void poison(torch::Tensor addrs, int v) {
    const int n = addrs.numel();
    poison_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(addrs.data_ptr<int64_t>(), n, v);
    CU_CHECK(cudaGetLastError());
}

void watch(torch::Tensor addrs, int poison_v, int64_t timeout_ns, torch::Tensor t_start, torch::Tensor t_vis, torch::Tensor seen) {
    const int n = addrs.numel();
    watch_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(addrs.data_ptr<int64_t>(), n, poison_v, timeout_ns,
        reinterpret_cast<long long*>(t_start.data_ptr<int64_t>()), reinterpret_cast<long long*>(t_vis.data_ptr<int64_t>()), seen.data_ptr<int>());
    CU_CHECK(cudaGetLastError());
}

torch::Tensor calib(int iters) {
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto rec = torch::zeros({(iters + 1) * 2}, opts);
    auto word = torch::zeros({32}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    calib_kernel<<<2, 32, 0, at::cuda::getCurrentCUDAStream()>>>(word.data_ptr<int>(), iters, reinterpret_cast<long long*>(rec.data_ptr<int64_t>()));
    CU_CHECK(cudaGetLastError());
    CU_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
    return rec;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("poison", &poison);
    m.def("watch", &watch);
    m.def("calib", &calib);
}
