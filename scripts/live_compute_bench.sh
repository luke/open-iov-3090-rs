#!/usr/bin/env bash
# Multi-VM CUDA/cuBLAS Compute & GDDR6X Bandwidth Scaling Benchmark
# Measures 1-VM, 2-VM concurrent, and 4-VM concurrent scaling on open-iov-lab-rs (RTX 3090 GA102):
#   1. GDDR6X Device-to-Device Memory Bandwidth (GB/s) on 256 MiB buffers
#   2. FP32 SGEMM (4096 x 4096 x 4096) via cuBLAS (TFLOP/s)
#   3. FP16 Tensor Core HGEMM (4096 x 4096 x 4096) via cuBLAS (TFLOP/s)
set -euo pipefail

VMDIR="${VMDIR:-/tmp/vgpu-rs-vm}"
KEY="${KEY:-$VMDIR/id_ed25519}"
SSH_OPTS=(-n -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)

vm_ssh() {
  local idx="$1"
  shift
  ssh "${SSH_OPTS[@]}" -p "$((2290 + idx))" root@127.0.0.1 "$@"
}

BENCH_SRC=$(cat <<'CUDA_EOF'
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void ck(cudaError_t e, const char *m) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s: %s\n", m, cudaGetErrorString(e)); exit(2); }
}
static void ckb(cublasStatus_t s, const char *m) {
    if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %s: %d\n", m, (int)s); exit(3); }
}

__global__ void stream_copy(float4 * __restrict__ dst, const float4 * __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

int main(int argc, char **argv) {
    int vm_id = argc > 1 ? atoi(argv[1]) : 1;
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    // 1. GDDR6X Streaming Bandwidth (256 MiB read + 256 MiB write = 512 MiB per pass, 40 passes)
    size_t bw_bytes = 256ULL * 1024ULL * 1024ULL;
    size_t bw_n = bw_bytes / sizeof(float4);
    float4 *d_src = NULL, *d_dst = NULL;
    ck(cudaMalloc(&d_src, bw_bytes), "malloc src");
    ck(cudaMalloc(&d_dst, bw_bytes), "malloc dst");
    ck(cudaMemset(d_src, 0x3f, bw_bytes), "memset src");
    int t = 256, b = (int)((bw_n + t - 1) / t);
    stream_copy<<<b, t>>>(d_dst, d_src, bw_n);
    ck(cudaDeviceSynchronize(), "warmup bw");

    const int bw_iters = 40;
    ck(cudaEventRecord(ev0), "bw start");
    for (int i = 0; i < bw_iters; i++) {
        stream_copy<<<b, t>>>(d_dst, d_src, bw_n);
    }
    ck(cudaEventRecord(ev1), "bw stop");
    ck(cudaEventSynchronize(ev1), "bw sync");
    float bw_ms = 0.0f;
    ck(cudaEventElapsedTime(&bw_ms, ev0, ev1), "bw elapsed");
    double bw_gbs = (2.0 * (double)bw_bytes * (double)bw_iters) / ((double)bw_ms * 1e6);
    cudaFree(d_src);
    cudaFree(d_dst);

    // 2. cuBLAS FP32 SGEMM (4096 x 4096 x 4096, 12 iters)
    cublasHandle_t handle;
    ckb(cublasCreate(&handle), "cublasCreate");
    const int N = 4096;
    size_t mat_f32 = (size_t)N * N * sizeof(float);
    float *dA = NULL, *dB = NULL, *dC = NULL;
    ck(cudaMalloc(&dA, mat_f32), "malloc A32");
    ck(cudaMalloc(&dB, mat_f32), "malloc B32");
    ck(cudaMalloc(&dC, mat_f32), "malloc C32");
    ck(cudaMemset(dA, 0x3c, mat_f32), "memset A32");
    ck(cudaMemset(dB, 0x3c, mat_f32), "memset B32");
    ck(cudaMemset(dC, 0, mat_f32), "memset C32");
    float alpha = 1.0f, beta = 0.0f;
    ckb(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "sgemm warm");
    ck(cudaDeviceSynchronize(), "sgemm warm sync");

    const int sgemm_iters = 12;
    ck(cudaEventRecord(ev0), "sgemm start");
    for (int i = 0; i < sgemm_iters; i++) {
        ckb(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "sgemm");
    }
    ck(cudaEventRecord(ev1), "sgemm stop");
    ck(cudaEventSynchronize(ev1), "sgemm sync");
    float sgemm_ms = 0.0f;
    ck(cudaEventElapsedTime(&sgemm_ms, ev0, ev1), "sgemm elapsed");
    double sgemm_tflops = (2.0 * (double)N * (double)N * (double)N * (double)sgemm_iters) / ((double)sgemm_ms * 1e9);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);

    // 3. cuBLAS FP16 Tensor Core HGEMM (4096 x 4096 x 4096, 40 iters)
    ckb(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH), "tensor math");
    size_t mat_f16 = (size_t)N * N * sizeof(__half);
    __half *hA = NULL, *hB = NULL, *hC = NULL;
    ck(cudaMalloc(&hA, mat_f16), "malloc A16");
    ck(cudaMalloc(&hB, mat_f16), "malloc B16");
    ck(cudaMalloc(&hC, mat_f16), "malloc C16");
    ck(cudaMemset(hA, 0x3c, mat_f16), "memset A16");
    ck(cudaMemset(hB, 0x3c, mat_f16), "memset B16");
    ck(cudaMemset(hC, 0, mat_f16), "memset C16");
    __half halpha = __float2half(1.0f), hbeta = __float2half(0.0f);
    ckb(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &halpha,
                     hA, CUDA_R_16F, N, hB, CUDA_R_16F, N, &hbeta, hC, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "hgemm warm");
    ck(cudaDeviceSynchronize(), "hgemm warm sync");

    const int hgemm_iters = 40;
    ck(cudaEventRecord(ev0), "hgemm start");
    for (int i = 0; i < hgemm_iters; i++) {
        ckb(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &halpha,
                         hA, CUDA_R_16F, N, hB, CUDA_R_16F, N, &hbeta, hC, CUDA_R_16F, N,
                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "hgemm");
    }
    ck(cudaEventRecord(ev1), "hgemm stop");
    ck(cudaEventSynchronize(ev1), "hgemm sync");
    float hgemm_ms = 0.0f;
    ck(cudaEventElapsedTime(&hgemm_ms, ev0, ev1), "hgemm elapsed");
    double hgemm_tflops = (2.0 * (double)N * (double)N * (double)N * (double)hgemm_iters) / ((double)hgemm_ms * 1e9);

    cudaFree(hA); cudaFree(hB); cudaFree(hC);
    cublasDestroy(handle);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    printf("VM%d BW=%.1f_GB/s FP32=%.2f_TFLOPS FP16_TC=%.2f_TFLOPS (bw_ms=%.1f sgemm_ms=%.1f hgemm_ms=%.1f)\n",
           vm_id, bw_gbs, sgemm_tflops, hgemm_tflops, bw_ms, sgemm_ms, hgemm_ms);
    return 0;
}
CUDA_EOF
)

echo "=== Compiling /usr/local/bin/gpu_compute_bench inside vm1..vm4 ==="
for i in 1 2 3 4; do
  ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    -p "$((2290 + i))" root@127.0.0.1 \
    "cat > /usr/local/bin/gpu_compute_bench.cu && nvcc -O3 -arch=sm_86 /usr/local/bin/gpu_compute_bench.cu -lcublas -o /usr/local/bin/gpu_compute_bench && sync" \
    <<< "$BENCH_SRC" &
done
wait

run_tier() {
  local label="$1"
  shift
  local vms=("$@")
  echo ""
  echo "=== $label — CUDA/cuBLAS (VMs: ${vms[*]}) ==="
  local pids=()
  for v in "${vms[@]}"; do
    vm_ssh "$v" "/usr/local/bin/gpu_compute_bench $v" > "/tmp/bench_vm${v}.out" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for v in "${vms[@]}"; do
    echo "  $(cat "/tmp/bench_vm${v}.out")"
  done

  echo "=== $label — OpenGL 4.6 gl3d (VMs: ${vms[*]}) ==="
  pids=()
  for v in "${vms[@]}"; do
    vm_ssh "$v" "/opt/vgpu-demos/gl3d /tmp/bench_gl_${v}.ppm | grep -E 'FPS=|GL_ERR'" > "/tmp/bench_gl_vm${v}.out" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  for v in "${vms[@]}"; do
    echo "  VM${v} $(cat "/tmp/bench_gl_vm${v}.out")"
  done
}

run_tier "1-VM vGPU (pci-4g)" 1
run_tier "2-VM Concurrent vGPU (pci-4g x2)" 1 2
run_tier "4-VM Concurrent vGPU (pci-4g x4)" 1 2 3 4
