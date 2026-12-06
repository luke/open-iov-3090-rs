#!/usr/bin/env bash
# 6-Metric Direct-VFIO vs vgpu_rs Micro+Macro Performance Profiler
# Measures:
#   1. Empty CUDA kernel launch latency (us/launch over 2000 launches)
#   2. CUDA H2D & D2H pinned host<->device DMA bandwidth (GB/s, 64 MiB x 20)
#   3. CUDA cudaMalloc+cudaFree+touch latency (ms/cycle, 64 MiB x 10)
#   4. GDDR6X D2D bandwidth (GB/s), cuBLAS FP32 (TFLOP/s), FP16 TC (TFLOP/s)
#   5. CUDA matrixMul (1024x1024) latency (ms) via /opt/vgpu-demos/cuda_suite
#   6. OpenGL 4.6 gl3d sustained frame rate (FPS, 300 frames via /opt/vgpu-demos/gl3d)
set -euo pipefail

PORT="${1:-2291}"
LABEL="${2:-VM1}"
VMDIR="${VMDIR:-/tmp/vgpu-rs-vm}"
KEY="${KEY:-$VMDIR/id_ed25519}"
SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)

SRC=$(cat <<'CUDA_EOF'
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void ck(cudaError_t e, const char *m) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA err %s: %s\n", m, cudaGetErrorString(e)); exit(2); }
}
static void ckb(cublasStatus_t s, const char *m) {
    if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %s: %d\n", m, (int)s); exit(3); }
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

__global__ void empty_kernel(void) {}

__global__ void touch_first(uint32_t *p, uint32_t v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *p = v;
}

__global__ void stream_copy(float4 * __restrict__ dst, const float4 * __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

int main(int argc, char **argv) {
    const char *label = argc > 1 ? argv[1] : "GPU";
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    // Warm up context
    empty_kernel<<<1, 1>>>();
    ck(cudaDeviceSynchronize(), "warm");

    // 1a. Batched empty kernel launch latency (2000 launches, single sync)
    const int k_iters = 2000;
    double t0 = now_ms();
    for (int i = 0; i < k_iters; i++) empty_kernel<<<1, 1>>>();
    ck(cudaDeviceSynchronize(), "batch sync");
    double batch_us = (now_ms() - t0) * 1e3 / (double)k_iters;

    // 1b. Sync-per-launch roundtrip latency (200 launches, sync each)
    const int s_iters = 200;
    t0 = now_ms();
    for (int i = 0; i < s_iters; i++) {
        empty_kernel<<<1, 1>>>();
        ck(cudaDeviceSynchronize(), "rt sync");
    }
    double rt_us = (now_ms() - t0) * 1e3 / (double)s_iters;

    // 2. Pinned H2D / D2H DMA bandwidth (64 MiB x 20)
    size_t xfer_bytes = 64ULL * 1024ULL * 1024ULL;
    void *h_pin = NULL, *d_xfer = NULL;
    ck(cudaMallocHost(&h_pin, xfer_bytes), "mallocHost");
    ck(cudaMalloc(&d_xfer, xfer_bytes), "malloc d_xfer");
    ck(cudaMemcpy(d_xfer, h_pin, xfer_bytes, cudaMemcpyHostToDevice), "warm h2d");
    ck(cudaMemcpy(h_pin, d_xfer, xfer_bytes, cudaMemcpyDeviceToHost), "warm d2h");
    ck(cudaDeviceSynchronize(), "warm xfer sync");

    const int x_iters = 20;
    t0 = now_ms();
    for (int i = 0; i < x_iters; i++) ck(cudaMemcpy(d_xfer, h_pin, xfer_bytes, cudaMemcpyHostToDevice), "h2d");
    ck(cudaDeviceSynchronize(), "h2d sync");
    double h2d_gbs = ((double)xfer_bytes * x_iters) / ((now_ms() - t0) * 1e6);

    t0 = now_ms();
    for (int i = 0; i < x_iters; i++) ck(cudaMemcpy(h_pin, d_xfer, xfer_bytes, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaDeviceSynchronize(), "d2h sync");
    double d2h_gbs = ((double)xfer_bytes * x_iters) / ((now_ms() - t0) * 1e6);
    cudaFree(d_xfer);
    cudaFreeHost(h_pin);

    // 3. Alloc + Touch + Free cycle latency (64 MiB x 10)
    const int a_iters = 10;
    t0 = now_ms();
    for (int i = 0; i < a_iters; i++) {
        uint32_t *p = NULL;
        ck(cudaMalloc(&p, xfer_bytes), "alloc cycle");
        touch_first<<<1, 1>>>(p, (uint32_t)i);
        ck(cudaDeviceSynchronize(), "touch sync");
        ck(cudaFree(p), "free cycle");
    }
    double alloc_ms = (now_ms() - t0) / (double)a_iters;

    // 4. GDDR6X D2D bandwidth (256 MiB x 200)
    size_t bw_bytes = 256ULL * 1024ULL * 1024ULL;
    size_t bw_n = bw_bytes / sizeof(float4);
    float4 *d_src = NULL, *d_dst = NULL;
    ck(cudaMalloc(&d_src, bw_bytes), "malloc src");
    ck(cudaMalloc(&d_dst, bw_bytes), "malloc dst");
    ck(cudaMemset(d_src, 0x3f, bw_bytes), "memset src");
    int t = 256, b = (int)((bw_n + t - 1) / t);
    stream_copy<<<b, t>>>(d_dst, d_src, bw_n);
    ck(cudaDeviceSynchronize(), "warm bw");
    const int bw_iters = 200;
    ck(cudaEventRecord(ev0), "bw0");
    for (int i = 0; i < bw_iters; i++) stream_copy<<<b, t>>>(d_dst, d_src, bw_n);
    ck(cudaEventRecord(ev1), "bw1");
    ck(cudaEventSynchronize(ev1), "bw sync");
    float bw_ms = 0.0f;
    ck(cudaEventElapsedTime(&bw_ms, ev0, ev1), "bw ms");
    double bw_gbs = (2.0 * (double)bw_bytes * bw_iters) / ((double)bw_ms * 1e6);
    cudaFree(d_src); cudaFree(d_dst);

    // 5. cuBLAS FP32 + FP16 TC (4096^3)
    cublasHandle_t h;
    ckb(cublasCreate(&h), "cublas");
    const int N = 4096;
    float *dA = NULL, *dB = NULL, *dC = NULL, alpha = 1.0f, beta = 0.0f;
    size_t f32 = (size_t)N * N * sizeof(float);
    ck(cudaMalloc(&dA, f32), "A32"); ck(cudaMalloc(&dB, f32), "B32"); ck(cudaMalloc(&dC, f32), "C32");
    ck(cudaMemset(dA, 0x3c, f32), "mA32"); ck(cudaMemset(dB, 0x3c, f32), "mB32"); ck(cudaMemset(dC, 0, f32), "mC32");
    ckb(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "w32");
    ck(cudaDeviceSynchronize(), "w32s");
    const int s32 = 40;
    ck(cudaEventRecord(ev0), "s0");
    for (int i = 0; i < s32; i++) ckb(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N), "s32");
    ck(cudaEventRecord(ev1), "s1"); ck(cudaEventSynchronize(ev1), "s1s");
    float s32_ms = 0.0f; ck(cudaEventElapsedTime(&s32_ms, ev0, ev1), "s32ms");
    double fp32_tf = (2.0 * N * N * N * (double)s32) / ((double)s32_ms * 1e9);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);

    ckb(cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH), "tc");
    __half *hA = NULL, *hB = NULL, *hC = NULL, ha = __float2half(1.0f), hb = __float2half(0.0f);
    size_t f16 = (size_t)N * N * sizeof(__half);
    ck(cudaMalloc(&hA, f16), "A16"); ck(cudaMalloc(&hB, f16), "B16"); ck(cudaMalloc(&hC, f16), "C16");
    ck(cudaMemset(hA, 0x3c, f16), "mA16"); ck(cudaMemset(hB, 0x3c, f16), "mB16"); ck(cudaMemset(hC, 0, f16), "mC16");
    ckb(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &ha, hA, CUDA_R_16F, N, hB, CUDA_R_16F, N, &hb, hC, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "w16");
    ck(cudaDeviceSynchronize(), "w16s");
    const int s16 = 160;
    ck(cudaEventRecord(ev0), "h0");
    for (int i = 0; i < s16; i++) ckb(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &ha, hA, CUDA_R_16F, N, hB, CUDA_R_16F, N, &hb, hC, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "s16");
    ck(cudaEventRecord(ev1), "h1"); ck(cudaEventSynchronize(ev1), "h1s");
    float s16_ms = 0.0f; ck(cudaEventElapsedTime(&s16_ms, ev0, ev1), "s16ms");
    double fp16_tf = (2.0 * N * N * N * (double)s16) / ((double)s16_ms * 1e9);
    cudaFree(hA); cudaFree(hB); cudaFree(hC);
    cublasDestroy(h); cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    printf("PROFILE[%s] launch_batch=%.2f_us launch_rt=%.2f_us H2D=%.2f_GB/s D2H=%.2f_GB/s alloc64M=%.2f_ms D2D=%.1f_GB/s FP32=%.2f_TF FP16_TC=%.2f_TF\n",
           label, batch_us, rt_us, h2d_gbs, d2h_gbs, alloc_ms, bw_gbs, fp32_tf, fp16_tf);
    return 0;
}
CUDA_EOF
)

ssh "${SSH_OPTS[@]}" -p "$PORT" root@127.0.0.1 \
  "cat > /usr/local/bin/perf_profile.cu && nvcc -O3 -arch=sm_86 /usr/local/bin/perf_profile.cu -lcublas -o /usr/local/bin/perf_profile && sync" \
  <<< "$SRC"

ssh -n "${SSH_OPTS[@]}" -p "$PORT" root@127.0.0.1 "/usr/local/bin/perf_profile '$LABEL'"
ssh -n "${SSH_OPTS[@]}" -p "$PORT" root@127.0.0.1 \
  "sed 's/int frames = 30/int frames = 300/' /opt/vgpu-demos/gl3d.c > /tmp/gl3d_300.c && gcc -O2 /tmp/gl3d_300.c -lEGL -lGL -lm -o /tmp/gl3d_300 && /tmp/gl3d_300 /tmp/gl3d_300.ppm | grep -E 'FPS=|GL_ERR'"
ssh -n "${SSH_OPTS[@]}" -p "$PORT" root@127.0.0.1 "/opt/vgpu-demos/cuda_suite | grep -E 'vectorAdd|matrixMul'"
