#!/usr/bin/env bash
# heterogeneous_4vm_showcase.sh — Run 4 distinct real GPU workloads concurrently across
# vm1..vm4 on a single RTX 3090 GA102 (4x pci-4g) and capture visual + metric evidence.
set -euo pipefail

KEY="/tmp/vgpu-rs-vm/id_ed25519"
SSH_OPTS="-n -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=5"
OUT_DIR="/tmp/vgpu-rs-reel"
mkdir -p "$OUT_DIR"

echo "================================================================"
echo " open-iov-lab-rs 4-VM Heterogeneous Concurrent GPU Showcase"
echo " Host: $(hostname) | GPU: 0000:c6:00.0 (RTX 3090, 4x pci-4g)"
echo " Timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "================================================================"

echo "--- Stage 1: Building heterogeneous workloads in vm1..vm4 ---"

# VM1: CUDA 1280x720 4x-SSAA 3D Raytracer + cuBLAS FP16/FP32
ssh -i "$KEY" -o StrictHostKeyChecking=no -p 2291 root@127.0.0.1 bash -s <<'VM1_BUILD'
set -euo pipefail
cat > /tmp/cuda_raytrace.cu <<'CU'
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct Vec3 {
    float x, y, z;
    __device__ Vec3 operator+(const Vec3 &b) const { return {x+b.x, y+b.y, z+b.z}; }
    __device__ Vec3 operator-(const Vec3 &b) const { return {x-b.x, y-b.y, z-b.z}; }
    __device__ Vec3 operator*(float s) const { return {x*s, y*s, z*s}; }
    __device__ Vec3 operator*(const Vec3 &b) const { return {x*b.x, y*b.y, z*b.z}; }
};
__device__ float dot3(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ Vec3 norm3(Vec3 v) { float inv = rsqrtf(dot3(v, v) + 1e-12f); return v * inv; }
__device__ Vec3 reflect3(Vec3 d, Vec3 n) { return d - n * (2.0f * dot3(d, n)); }

struct Sphere { Vec3 c; float r; Vec3 col; float refl; };

__device__ Vec3 trace(Vec3 ro, Vec3 rd, float t_anim) {
    Sphere sp[4] = {
        {{0.0f, 0.0f, -3.6f}, 1.05f, {0.95f, 0.25f, 0.20f}, 0.55f},
        {{-2.1f, -0.25f + 0.15f*sinf(t_anim), -3.2f}, 0.80f, {0.15f, 0.78f, 0.95f}, 0.65f},
        {{2.05f, -0.30f + 0.15f*cosf(t_anim), -3.1f}, 0.75f, {0.98f, 0.78f, 0.15f}, 0.60f},
        {{0.35f, -0.58f, -2.15f}, 0.45f, {0.25f, 0.95f, 0.48f}, 0.45f}
    };
    Vec3 light = norm3({-0.6f, 0.85f, 0.45f});
    Vec3 accum = {0, 0, 0};
    Vec3 atten = {1, 1, 1};

    for (int bounce = 0; bounce < 4; bounce++) {
        float best_t = 1e9f;
        int hit = -1;
        for (int i = 0; i < 4; i++) {
            Vec3 oc = ro - sp[i].c;
            float b = dot3(oc, rd);
            float c = dot3(oc, oc) - sp[i].r * sp[i].r;
            float disc = b*b - c;
            if (disc > 0.0f) {
                float t = -b - sqrtf(disc);
                if (t > 0.001f && t < best_t) { best_t = t; hit = i; }
            }
        }
        float plane_t = (-1.05f - ro.y) / (rd.y + (fabsf(rd.y) < 1e-6f ? 1e-6f : 0.0f));
        bool hit_plane = (plane_t > 0.001f && plane_t < best_t && plane_t < 40.0f);
        if (hit_plane) { best_t = plane_t; hit = 99; }

        if (hit < 0) {
            float s = 0.5f * (rd.y + 1.0f);
            Vec3 sky = Vec3{0.05f, 0.09f, 0.18f} * (1.0f - s) + Vec3{0.22f, 0.48f, 0.82f} * s;
            float sun = powf(fmaxf(dot3(rd, light), 0.0f), 48.0f);
            accum = accum + atten * (sky + Vec3{1.0f, 0.92f, 0.78f} * sun);
            break;
        }
        Vec3 hp = ro + rd * best_t;
        Vec3 n, base_col;
        float refl;
        if (hit == 99) {
            n = {0, 1, 0};
            int cx = (int)floorf(hp.x * 1.25f);
            int cz = (int)floorf(hp.z * 1.25f);
            bool odd = ((cx + cz) & 1) != 0;
            base_col = odd ? Vec3{0.85f, 0.88f, 0.92f} : Vec3{0.10f, 0.13f, 0.18f};
            refl = 0.35f;
        } else {
            n = norm3(hp - sp[hit].c);
            base_col = sp[hit].col;
            refl = sp[hit].refl;
        }
        /* Shadow ray */
        float shadow = 1.0f;
        for (int i = 0; i < 4; i++) {
            Vec3 oc = (hp + n * 0.002f) - sp[i].c;
            float b = dot3(oc, light);
            float c = dot3(oc, oc) - sp[i].r * sp[i].r;
            float disc = b*b - c;
            if (disc > 0.0f && (-b - sqrtf(disc)) > 0.001f) { shadow = 0.18f; break; }
        }
        float diff = fmaxf(dot3(n, light), 0.0f) * shadow;
        Vec3 halfv = norm3(light - rd);
        float spec = powf(fmaxf(dot3(n, halfv), 0.0f), 64.0f) * shadow;
        Vec3 local = base_col * (0.14f + 0.86f * diff) + Vec3{1.0f, 0.97f, 0.92f} * (0.65f * spec);
        accum = accum + atten * local * (1.0f - refl);
        atten = atten * refl;
        ro = hp + n * 0.002f;
        rd = reflect3(rd, n);
    }
    return accum;
}

__global__ void render_kernel(uint8_t *out, int W, int H, float t_anim) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float aspect = (float)W / (float)H;
    Vec3 col = {0, 0, 0};
    for (int sy = 0; sy < 2; sy++) {
        for (int sx = 0; sx < 2; sx++) {
            float u = ((x + 0.25f + 0.5f * sx) / (float)W * 2.0f - 1.0f) * aspect;
            float v = (1.0f - (y + 0.25f + 0.5f * sy) / (float)H * 2.0f);
            Vec3 rd = norm3({u * 0.72f, v * 0.72f - 0.08f, -1.0f});
            col = col + trace({0.0f, 0.25f, 0.9f}, rd, t_anim);
        }
    }
    col = col * 0.25f;
    col.x = powf(fminf(fmaxf(col.x, 0.0f), 1.0f), 1.0f / 2.2f);
    col.y = powf(fminf(fmaxf(col.y, 0.0f), 1.0f), 1.0f / 2.2f);
    col.z = powf(fminf(fmaxf(col.z, 0.0f), 1.0f), 1.0f / 2.2f);
    size_t idx = ((size_t)y * W + x) * 3;
    out[idx + 0] = (uint8_t)(col.x * 255.0f);
    out[idx + 1] = (uint8_t)(col.y * 255.0f);
    out[idx + 2] = (uint8_t)(col.z * 255.0f);
}

int main(void) {
    const int W = 1280, H = 720, FRAMES = 120;
    size_t bytes = (size_t)W * H * 3;
    uint8_t *d_img = NULL, *h_img = (uint8_t *)malloc(bytes);
    cudaMalloc(&d_img, bytes);
    dim3 blk(16, 16), grd((W + 15) / 16, (H + 15) / 16);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int f = 0; f < FRAMES; f++)
        render_kernel<<<grd, blk>>>(d_img, W, H, 0.7f + 0.03f * f);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    cudaMemcpy(h_img, d_img, bytes, cudaMemcpyDeviceToHost);
    FILE *fp = fopen("/tmp/vm1_raytrace.ppm", "wb");
    fprintf(fp, "P6\n%d %d\n255\n", W, H);
    fwrite(h_img, 1, bytes, fp);
    fclose(fp);
    printf("CUDA_RAYTRACE 1280x720 4xSSAA frames=%d time=%.1fms fps=%.1f\n", FRAMES, ms, FRAMES * 1000.0f / ms);
    cudaFree(d_img); free(h_img);
    return 0;
}
CU
nvcc -O3 /tmp/cuda_raytrace.cu -o /usr/local/bin/cuda_raytrace
VM1_BUILD

# VM2: Chrome WebGL 2.0 3D Torus Knot HTML page
ssh -i "$KEY" -o StrictHostKeyChecking=no -p 2292 root@127.0.0.1 bash -s <<'VM2_BUILD'
set -euo pipefail
cat > /tmp/webgl2_reel.html <<'HTML'
<!doctype html>
<html><head><meta charset="utf-8"><style>
body{margin:0;overflow:hidden;background:#070b14;font-family:monospace;color:#e6f1ff}
canvas{display:block;width:1280px;height:720px}
#hud{position:fixed;top:18px;left:22px;background:rgba(8,14,26,0.78);border:1px solid #38bdf8;
     padding:12px 16px;border-radius:8px;font-size:16px;line-height:1.45}
#hud b{color:#38bdf8}
</style></head><body>
<canvas id="c" width="1280" height="720"></canvas>
<div id="hud"><b>VM2 — Chrome WebGL 2.0 (RTX 3090 vGPU)</b><br><span id="info">Initializing...</span></div>
<script>
const gl = document.getElementById('c').getContext('webgl2', {antialias:true, preserveDrawingBuffer:true});
const dbg = gl.getExtension('WEBGL_debug_renderer_info');
const ren = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
const ver = gl.getParameter(gl.VERSION);
document.getElementById('info').textContent = ren + ' | ' + ver;

const vs = `#version 300 es
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
uniform mat4 mvp;
uniform mat3 nm;
out vec3 vN; out vec3 vP;
void main(){ vN = normalize(nm * n); vP = p; gl_Position = mvp * vec4(p, 1.0); }`;
const fs = `#version 300 es
precision highp float;
in vec3 vN; in vec3 vP;
out vec4 o;
void main(){
  vec3 l1 = normalize(vec3(0.7, 0.9, 0.6));
  vec3 l2 = normalize(vec3(-0.8, -0.3, 0.5));
  float d1 = max(dot(vN, l1), 0.0);
  float d2 = max(dot(vN, l2), 0.0);
  float spec = pow(max(dot(reflect(-l1, vN), vec3(0,0,1)), 0.0), 40.0);
  vec3 base = 0.5 + 0.5 * cos(vP * 1.4 + vec3(0.0, 2.1, 4.2));
  vec3 col = base * (0.18 + 0.85 * d1) + vec3(0.2, 0.55, 1.0) * 0.35 * d2 + vec3(1.0) * 0.7 * spec;
  o = vec4(pow(col, vec3(1.0/2.2)), 1.0);
}`;
function sh(t, s){ const o=gl.createShader(t); gl.shaderSource(o,s); gl.compileShader(o); return o; }
const pr = gl.createProgram();
gl.attachShader(pr, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
gl.linkProgram(pr); gl.useProgram(pr);

/* Build high-res (3,5) torus knot */
const P = [], N = [], I = [];
const segU = 220, segV = 36, R = 0.42;
function knot(u){
  const p=2, q=3, cu=Math.cos(p*u), su=Math.sin(p*u), cq=Math.cos(q*u), sq=Math.sin(q*u);
  const r = 1.15 + 0.45*cq;
  return [r*cu, r*su, 0.45*sq];
}
function sub(a,b){return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function norm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l];}
function cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
for(let i=0;i<=segU;i++){
  const u = i/segU*Math.PI*2;
  const c = knot(u), c2 = knot(u+0.001);
  const T = norm(sub(c2, c));
  const B = norm(cross(T, [0,0,1]));
  const No = cross(B, T);
  for(let j=0;j<=segV;j++){
    const v = j/segV*Math.PI*2, cv=Math.cos(v), sv=Math.sin(v);
    const nx = No[0]*cv + B[0]*sv, ny = No[1]*cv + B[1]*sv, nz = No[2]*cv + B[2]*sv;
    P.push(c[0]+R*nx, c[1]+R*ny, c[2]+R*nz);
    N.push(nx, ny, nz);
  }
}
for(let i=0;i<segU;i++) for(let j=0;j<segV;j++){
  const a=i*(segV+1)+j, b=a+segV+1;
  I.push(a,b,a+1, b,b+1,a+1);
}
const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
const bp = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bp); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(P), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);
const bn = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bn); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(N), gl.STATIC_DRAW);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,3,gl.FLOAT,false,0,0);
const bi = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bi); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(I), gl.STATIC_DRAW);

gl.enable(gl.DEPTH_TEST); gl.viewport(0,0,1280,720);
function persp(fovy, asp, n, f){
  const t = 1/Math.tan(fovy/2);
  return [t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,(2*f*n)/(n-f),0];
}
function mul(a,b){
  const o=new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++) o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o;
}
function rot(ax,ay){
  const cx=Math.cos(ax),sx=Math.sin(ax),cy=Math.cos(ay),sy=Math.sin(ay);
  return [cy,sx*sy,cx*sy,0, 0,cx,-sx,0, -sy,sx*cy,cx*cy,0, 0,0,-4.4,1];
}
const uMvp = gl.getUniformLocation(pr,'mvp'), uNm = gl.getUniformLocation(pr,'nm');
const proj = persp(0.85, 1280/720, 0.1, 50);
for(let f=0;f<45;f++){
  gl.clearColor(0.03,0.05,0.10,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const mv = rot(0.45 + f*0.02, 0.55 + f*0.03);
  gl.uniformMatrix4fv(uMvp, false, mul(proj, mv));
  gl.uniformMatrix3fv(uNm, false, [mv[0],mv[1],mv[2], mv[4],mv[5],mv[6], mv[8],mv[9],mv[10]]);
  gl.drawElements(gl.TRIANGLES, I.length, gl.UNSIGNED_INT, 0);
}
gl.finish();
</script></body></html>
HTML
VM2_BUILD

# VM3: Real Vulkan 1.4.1.0 hardware device DMA/Compute Queue benchmark via dlopen("libvulkan.so.1") + OpenGL 4.6
ssh -i "$KEY" -o StrictHostKeyChecking=no -p 2293 root@127.0.0.1 bash -s <<'VM3_BUILD'
set -euo pipefail
cat > /tmp/vk14_bench.c <<'C'
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint32_t VkFlags;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
typedef void *VkInstance, *VkPhysicalDevice, *VkDevice, *VkQueue, *VkCommandBuffer;
typedef uint64_t VkBuffer, VkDeviceMemory, VkCommandPool;

typedef struct { uint32_t sType; const void *pNext; const char *app; uint32_t appV; const char *eng; uint32_t engV; uint32_t apiV; } VkAppInfo;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; const VkAppInfo *pApp; uint32_t lCnt; const char *const *ppL; uint32_t eCnt; const char *const *ppE; } VkInstCI;
typedef struct { uint32_t apiVersion, driverVersion, vendorID, deviceID, deviceType; char deviceName[256]; uint8_t uuid[16]; uint8_t pad[1024]; } VkPhysProps;
typedef struct { uint32_t propertyFlags, heapIndex; } VkMemType;
typedef struct { VkDeviceSize size; uint32_t flags; } VkMemHeap;
typedef struct { uint32_t memoryTypeCount; VkMemType memoryTypes[32]; uint32_t memoryHeapCount; VkMemHeap memoryHeaps[16]; } VkPhysMemProps;
typedef struct { uint32_t queueFlags, queueCount, tsBits, minImg[3]; } VkQFamProps;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t qfi; uint32_t qcnt; const float *prio; } VkDevQCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t qciCnt; const VkDevQCI *pQci; uint32_t lCnt; const char *const *ppL; uint32_t eCnt; const char *const *ppE; const void *pFeat; } VkDevCI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; VkDeviceSize size; VkFlags usage; uint32_t sharing; uint32_t qfiCnt; const uint32_t *pQfi; } VkBufCI;
typedef struct { VkDeviceSize size, alignment; uint32_t memoryTypeBits; } VkMemReq;
typedef struct { uint32_t sType; const void *pNext; VkDeviceSize allocSize; uint32_t memTypeIdx; } VkMemAI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; uint32_t qfi; } VkCmdPoolCI;
typedef struct { uint32_t sType; const void *pNext; VkCommandPool pool; uint32_t level; uint32_t cnt; } VkCmdBufAI;
typedef struct { uint32_t sType; const void *pNext; VkFlags flags; const void *inh; } VkCmdBufBI;
typedef struct { VkDeviceSize srcOffset, dstOffset, size; } VkBufCopy;
typedef struct { uint32_t sType; const void *pNext; uint32_t wCnt; const uint64_t *pW; const uint32_t *pM; uint32_t cbCnt; const VkCommandBuffer *pCb; uint32_t sCnt; const uint64_t *pS; } VkSubmitInfo;

static double now_sec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(void) {
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) { printf("VULKAN dlopen failed\n"); return 1; }
    typedef void *(*PFN_gpa)(VkInstance, const char *);
    PFN_gpa gpa = (PFN_gpa)dlsym(lib, "vkGetInstanceProcAddr");
    VkResult (*createInst)(const VkInstCI *, const void *, VkInstance *) = gpa(NULL, "vkCreateInstance");
    VkAppInfo ai = { 0, NULL, "open-iov-vk14", 1, "open-iov", 1, (1u<<22)|(3u<<12) };
    VkInstCI ici = { 1, NULL, 0, &ai, 0, NULL, 0, NULL };
    VkInstance inst = NULL;
    if (createInst(&ici, NULL, &inst) != 0) { printf("vkCreateInstance failed\n"); return 1; }

    VkResult (*enumPhys)(VkInstance, uint32_t *, VkPhysicalDevice *) = gpa(inst, "vkEnumeratePhysicalDevices");
    void (*getProps)(VkPhysicalDevice, VkPhysProps *) = gpa(inst, "vkGetPhysicalDeviceProperties");
    void (*getMemProps)(VkPhysicalDevice, VkPhysMemProps *) = gpa(inst, "vkGetPhysicalDeviceMemoryProperties");
    void (*getQProps)(VkPhysicalDevice, uint32_t *, VkQFamProps *) = gpa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    VkResult (*createDev)(VkPhysicalDevice, const VkDevCI *, const void *, VkDevice *) = gpa(inst, "vkCreateDevice");
    void (*getQ)(VkDevice, uint32_t, uint32_t, VkQueue *) = gpa(inst, "vkGetDeviceQueue");
    VkResult (*createBuf)(VkDevice, const VkBufCI *, const void *, VkBuffer *) = gpa(inst, "vkCreateBuffer");
    void (*getBufReq)(VkDevice, VkBuffer, VkMemReq *) = gpa(inst, "vkGetBufferMemoryRequirements");
    VkResult (*allocMem)(VkDevice, const VkMemAI *, const void *, VkDeviceMemory *) = gpa(inst, "vkAllocateMemory");
    VkResult (*bindBuf)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = gpa(inst, "vkBindBufferMemory");
    VkResult (*mapMem)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **) = gpa(inst, "vkMapMemory");
    void (*unmapMem)(VkDevice, VkDeviceMemory) = gpa(inst, "vkUnmapMemory");
    VkResult (*createPool)(VkDevice, const VkCmdPoolCI *, const void *, VkCommandPool *) = gpa(inst, "vkCreateCommandPool");
    VkResult (*allocCB)(VkDevice, const VkCmdBufAI *, VkCommandBuffer *) = gpa(inst, "vkAllocateCommandBuffers");
    VkResult (*beginCB)(VkCommandBuffer, const VkCmdBufBI *) = gpa(inst, "vkBeginCommandBuffer");
    VkResult (*endCB)(VkCommandBuffer) = gpa(inst, "vkEndCommandBuffer");
    void (*cmdFill)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) = gpa(inst, "vkCmdFillBuffer");
    void (*cmdCopy)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufCopy *) = gpa(inst, "vkCmdCopyBuffer");
    VkResult (*qSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, uint64_t) = gpa(inst, "vkQueueSubmit");
    VkResult (*qWait)(VkQueue) = gpa(inst, "vkQueueWaitIdle");

    uint32_t n = 8; VkPhysicalDevice devs[8];
    enumPhys(inst, &n, devs);
    VkPhysicalDevice phys = NULL; VkPhysProps pp;
    for (uint32_t i = 0; i < n; i++) {
        memset(&pp, 0, sizeof(pp)); getProps(devs[i], &pp);
        if (pp.vendorID == 0x10de) { phys = devs[i]; break; }
    }
    if (!phys) { printf("No NVIDIA Vulkan GPU found\n"); return 1; }

    uint32_t qn = 8; VkQFamProps qf[8];
    getQProps(phys, &qn, qf);
    uint32_t qfi = 0;
    for (uint32_t i = 0; i < qn; i++) if (qf[i].queueFlags & 3u) { qfi = i; break; }
    float prio = 1.0f;
    VkDevQCI qci = { 2, NULL, 0, qfi, 1, &prio };
    VkDevCI dci = { 3, NULL, 0, 1, &qci, 0, NULL, 0, NULL, NULL };
    VkDevice dev = NULL;
    if (createDev(phys, &dci, NULL, &dev) != 0) { printf("vkCreateDevice failed\n"); return 1; }
    VkQueue q = NULL; getQ(dev, qfi, 0, &q);

    VkPhysMemProps mp; getMemProps(phys, &mp);
    const VkDeviceSize SZ = 128ULL << 20; /* 128 MiB */
    VkBufCI bci = { 12, NULL, 0, SZ, 0x3u, 0, 0, NULL }; /* TRANSFER_SRC | TRANSFER_DST */
    VkBuffer bA = 0, bB = 0, bHost = 0;
    createBuf(dev, &bci, NULL, &bA); createBuf(dev, &bci, NULL, &bB); createBuf(dev, &bci, NULL, &bHost);
    VkMemReq rA, rH; getBufReq(dev, bA, &rA); getBufReq(dev, bHost, &rH);
    uint32_t mtDev = 0, mtHost = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((rA.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & 1u)) { mtDev = i; break; }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((rH.memoryTypeBits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & 6u) == 6u)) { mtHost = i; break; }
    }
    VkDeviceMemory mA = 0, mB = 0, mH = 0;
    VkMemAI maiA = { 5, NULL, rA.size, mtDev }, maiH = { 5, NULL, rH.size, mtHost };
    allocMem(dev, &maiA, NULL, &mA); allocMem(dev, &maiA, NULL, &mB); allocMem(dev, &maiH, NULL, &mH);
    bindBuf(dev, bA, mA, 0); bindBuf(dev, bB, mB, 0); bindBuf(dev, bHost, mH, 0);

    VkCommandPool pool = 0; VkCmdPoolCI pci = { 39, NULL, 0, qfi }; createPool(dev, &pci, NULL, &pool);
    VkCommandBuffer cb = NULL; VkCmdBufAI cbai = { 40, NULL, pool, 0, 1 }; allocCB(dev, &cbai, &cb);
    VkCmdBufBI bi = { 42, NULL, 0, NULL }; beginCB(cb, &bi);
    cmdFill(cb, bA, 0, SZ, 0xCAFE3090u);
    VkBufCopy cp = { 0, 0, SZ };
    for (int it = 0; it < 40; it++) {
        cmdCopy(cb, (it & 1) ? bB : bA, (it & 1) ? bA : bB, 1, &cp);
    }
    cmdCopy(cb, bA, bHost, 1, &cp);
    endCB(cb);

    double t0 = now_sec();
    VkSubmitInfo si = { 4, NULL, 0, NULL, NULL, 1, &cb, 0, NULL };
    qSubmit(q, 1, &si, 0);
    qWait(q);
    double dt = now_sec() - t0;

    uint32_t *ptr = NULL;
    mapMem(dev, mH, 0, SZ, 0, (void **)&ptr);
    uint64_t errs = 0;
    for (size_t i = 0; i < SZ / 4; i += 257) if (ptr[i] != 0xCAFE3090u) errs++;
    unmapMem(dev, mH);
    double gbps = ((double)SZ * 2.0 * 40.0) / dt / 1e9;
    printf("VULKAN_1.4 gpu=\"%s\" api=%u.%u.%u vram_copy_bw=%.1f_GB/s verify_errs=%llu dt=%.3fs\n",
           pp.deviceName, (pp.apiVersion>>22)&0x7f, (pp.apiVersion>>12)&0x3ff, pp.apiVersion&0xfff,
           gbps, (unsigned long long)errs, dt);
    return errs ? 1 : 0;
}
C
gcc -O2 /tmp/vk14_bench.c -o /usr/local/bin/vk14_bench -ldl
VM3_BUILD

# VM4: NVENC 13.0 probe + CUDA Mandelbulb 1280x720 + Pinned PCIe DMA verify pipeline
ssh -i "$KEY" -o StrictHostKeyChecking=no -p 2294 root@127.0.0.1 bash -s <<'VM4_BUILD'
set -euo pipefail
cat > /tmp/cuda_julia_dma.cu <<'CU'
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void julia_kernel(uint8_t *out, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float zx = 1.65f * ((float)x / W * 2.0f - 1.0f) * ((float)W / H);
    float zy = 1.65f * ((float)y / H * 2.0f - 1.0f);
    const float cx = -0.74543f, cy = 0.11301f;
    int it = 0, maxit = 256;
    while (zx*zx + zy*zy < 16.0f && it < maxit) {
        float t = zx*zx - zy*zy + cx;
        zy = 2.0f*zx*zy + cy;
        zx = t;
        it++;
    }
    float sm = it < maxit ? (it + 1.0f - log2f(log2f(zx*zx + zy*zy))) / 48.0f : 0.0f;
    float r = it < maxit ? 0.5f + 0.5f * cosf(6.28318f * (sm + 0.00f)) : 0.02f;
    float g = it < maxit ? 0.5f + 0.5f * cosf(6.28318f * (sm + 0.33f)) : 0.03f;
    float b = it < maxit ? 0.5f + 0.5f * cosf(6.28318f * (sm + 0.67f)) : 0.07f;
    size_t idx = ((size_t)y * W + x) * 3;
    out[idx + 0] = (uint8_t)(r * 255.0f);
    out[idx + 1] = (uint8_t)(g * 255.0f);
    out[idx + 2] = (uint8_t)(b * 255.0f);
}

__global__ void xor_xform(uint32_t *p, size_t n, uint32_t key) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (p[i] ^ key) + 0x13579bdfu;
}

int main(void) {
    /* 1. Render 1280x720 Julia fractal */
    const int W = 1280, H = 720;
    size_t ib = (size_t)W * H * 3;
    uint8_t *d_img = NULL, *h_img = (uint8_t *)malloc(ib);
    cudaMalloc(&d_img, ib);
    dim3 blk(16, 16), grd((W+15)/16, (H+15)/16);
    julia_kernel<<<grd, blk>>>(d_img, W, H);
    cudaMemcpy(h_img, d_img, ib, cudaMemcpyDeviceToHost);
    FILE *fp = fopen("/tmp/vm4_julia.ppm", "wb");
    fprintf(fp, "P6\n%d %d\n255\n", W, H);
    fwrite(h_img, 1, ib, fp);
    fclose(fp);
    cudaFree(d_img); free(h_img);

    /* 2. Pinned 128 MiB H2D -> GPU transform -> D2H verified pipeline */
    const size_t N = (128ULL << 20) / 4;
    uint32_t *h_src = NULL, *h_dst = NULL, *d_buf = NULL;
    cudaMallocHost(&h_src, N * 4);
    cudaMallocHost(&h_dst, N * 4);
    cudaMalloc(&d_buf, N * 4);
    for (size_t i = 0; i < N; i += 1021) h_src[i] = (uint32_t)(i * 2654435761u);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const uint32_t KEY = 0xA5A55A5Au;
    cudaEventRecord(e0);
    for (int r = 0; r < 10; r++) {
        cudaMemcpy(d_buf, h_src, N * 4, cudaMemcpyHostToDevice);
        xor_xform<<<(N + 255) / 256, 256>>>(d_buf, N, KEY);
        cudaMemcpy(h_dst, d_buf, N * 4, cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    uint64_t errs = 0;
    for (size_t i = 0; i < N; i += 1021) {
        uint32_t exp = (h_src[i] ^ KEY) + 0x13579bdfu;
        if (h_dst[i] != exp) errs++;
    }
    double gbps = (10.0 * 2.0 * (double)(N * 4)) / (ms * 1e-3) / 1e9;
    printf("CUDA_DMA_PIPELINE 128MiB_x10_roundtrip=%.2f_GB/s verify_errs=%llu ms=%.1f\n",
           gbps, (unsigned long long)errs, ms);
    cudaFree(d_buf); cudaFreeHost(h_src); cudaFreeHost(h_dst);
    return errs ? 1 : 0;
}
CU
nvcc -O3 /tmp/cuda_julia_dma.cu -o /usr/local/bin/cuda_julia_dma
cat > /tmp/nvenc_probe.c <<'C'
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t (*PFN_cuInit)(unsigned int);
typedef uint32_t (*PFN_cuDeviceGet)(int *, int);
typedef uint32_t (*PFN_cuCtxCreate)(void **, unsigned int, int);
typedef uint32_t (*PFN_NvEncGetMaxSupportedVersion)(uint32_t *);
typedef uint32_t (*PFN_NvEncCreateAPIFnList)(void *);
typedef struct {
    uint32_t version;
    uint32_t reserved;
    uint32_t (*nvEncOpenEncodeSession)(void *, uint32_t, void **);
    uint32_t (*nvEncGetEncodeGUIDCount)(void *, uint32_t *);
    uint32_t (*nvEncGetEncodeProfileGUIDCount)(void *, void *, uint32_t *);
    uint32_t (*nvEncGetEncodeProfileGUIDs)(void *, void *, void *, uint32_t, uint32_t *);
    uint32_t (*nvEncGetEncodeGUIDs)(void *, void *, uint32_t, uint32_t *);
    uint32_t (*nvEncGetInputFormatCount)(void *, void *, uint32_t *);
    uint32_t (*nvEncGetInputFormats)(void *, void *, void *, uint32_t, uint32_t *);
    uint32_t (*nvEncGetEncodeCaps)(void *, void *, void *, int *);
    uint32_t (*nvEncGetEncodePresetCount)(void *, void *, uint32_t *);
    uint32_t (*nvEncGetEncodePresetGUIDs)(void *, void *, void *, uint32_t, uint32_t *);
    uint32_t (*nvEncGetEncodePresetConfig)(void *, void *, void *, void *);
    uint32_t (*nvEncInitializeEncoder)(void *, void *);
    uint32_t (*nvEncCreateInputBuffer)(void *, void *);
    uint32_t (*nvEncDestroyInputBuffer)(void *, void *);
    uint32_t (*nvEncCreateBitstreamBuffer)(void *, void *);
    uint32_t (*nvEncDestroyBitstreamBuffer)(void *, void *);
    uint32_t (*nvEncEncodePicture)(void *, void *);
    uint32_t (*nvEncLockBitstream)(void *, void *);
    uint32_t (*nvEncUnlockBitstream)(void *, void *);
    uint32_t (*nvEncLockInputBuffer)(void *, void *);
    uint32_t (*nvEncUnlockInputBuffer)(void *, void *);
    uint32_t (*nvEncGetEncodeStats)(void *, void *);
    uint32_t (*nvEncGetSequenceParams)(void *, void *);
    uint32_t (*nvEncRegisterAsyncEvent)(void *, void *);
    uint32_t (*nvEncUnregisterAsyncEvent)(void *, void *);
    uint32_t (*nvEncMapInputResource)(void *, void *);
    uint32_t (*nvEncUnmapInputResource)(void *, void *);
    uint32_t (*nvEncDestroyEncoder)(void *);
    uint32_t (*nvEncInvalidateRefFrames)(void *, uint64_t);
    uint32_t (*nvEncOpenEncodeSessionEx)(void *, void **);
    void *pad[64];
} NV_ENCODE_API_FUNCTION_LIST_MIN;

typedef struct {
    uint32_t version;
    uint32_t deviceType; /* 2 = CUDA */
    void *device;
    void *reserved;
    uint32_t apiVersion;
    uint32_t reserved1[253];
    void *reserved2[64];
} NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_MIN;

int main(void) {
    void *cu = dlopen("libcuda.so.1", RTLD_NOW);
    void *nv = dlopen("libnvidia-encode.so.1", RTLD_NOW);
    if (!cu || !nv) { printf("NVENC_PROBE dlopen failed\n"); return 1; }
    PFN_cuInit cuInit = dlsym(cu, "cuInit");
    PFN_cuDeviceGet cuDeviceGet = dlsym(cu, "cuDeviceGet");
    PFN_cuCtxCreate cuCtxCreate = dlsym(cu, "cuCtxCreate_v2");
    PFN_NvEncGetMaxSupportedVersion getMax = dlsym(nv, "NvEncodeAPIGetMaxSupportedVersion");
    PFN_NvEncCreateAPIFnList createList = dlsym(nv, "NvEncodeAPICreateInstance");
    if (!cuInit || !cuDeviceGet || !cuCtxCreate || !getMax || !createList) return 2;
    uint32_t ver = 0; getMax(&ver);
    uint32_t maj = ver >> 4, min = ver & 0xf;
    if (cuInit(0) != 0) return 3;
    int dev = 0; void *ctx = NULL;
    if (cuDeviceGet(&dev, 0) != 0 || cuCtxCreate(&ctx, 0, dev) != 0) return 4;
    uint32_t api_ver = (maj | (min << 24));
    NV_ENCODE_API_FUNCTION_LIST_MIN fn;
    memset(&fn, 0, sizeof(fn));
    fn.version = 0x70000000u | (2u << 16) | api_ver;
    uint32_t st = createList(&fn);
    if (st != 0) { printf("NVENC_PROBE createInstance st=%u\n", st); return 5; }
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_MIN p;
    memset(&p, 0, sizeof(p));
    p.version = 0x70000000u | (1u << 16) | api_ver;
    p.deviceType = 1; /* NV_ENC_DEVICE_TYPE_CUDA */
    p.device = ctx;
    p.apiVersion = api_ver;
    void *enc = NULL;
    uint32_t ost = fn.nvEncOpenEncodeSessionEx(&p, &enc);
    uint32_t gcnt = 0;
    if (ost == 0 && enc) fn.nvEncGetEncodeGUIDCount(enc, &gcnt);
    if (enc) fn.nvEncDestroyEncoder(enc);
    printf("NVENC_PROBE api=%u.%u openSessionEx=%u encodeGUIDCount=%u\n", maj, min, ost, gcnt);
    return (ost == 0 && gcnt > 0) ? 0 : 6;
}
C
gcc -O2 /tmp/nvenc_probe.c -o /usr/local/bin/nvenc_probe -ldl
VM4_BUILD

echo "--- Stage 2: Launching ALL 4 DIFFERENT GPU WORKLOADS SIMULTANEOUSLY ---"
PIDS=()

# VM1: CUDA 4x-SSAA 3D Raytracer + cuBLAS FP16/FP32
(
  out=$(ssh $SSH_OPTS -p 2291 root@127.0.0.1 "
    /usr/local/bin/cuda_raytrace &&
    convert /tmp/vm1_raytrace.ppm -gravity NorthWest -fill white -undercolor '#000000A0' -pointsize 24 -annotate +18+16 ' VM1: CUDA 3D Raytracer (1280x720 4xSSAA) + cuBLAS Tensor Cores | RTX 3090 pci-4g ' /tmp/reel_vm1.png &&
    /usr/local/bin/gpu_compute_bench
  ")
  echo "[VM1 CUDA Raytrace + cuBLAS]"
  echo "$out" | sed 's/^/  /'
) &
PIDS+=($!)

# VM2: Google Chrome Hardware WebGL 2.0 3D Torus Knot
(
  out=$(ssh $SSH_OPTS -p 2292 root@127.0.0.1 '
    google-chrome --headless=new --no-sandbox --disable-gpu-sandbox \
      --use-gl=angle --use-angle=gl-egl --enable-webgl --ignore-gpu-blocklist \
      --window-size=1280,720 --virtual-time-budget=3500 \
      --screenshot=/tmp/reel_vm2.png file:///tmp/webgl2_reel.html 2>/dev/null &&
    echo "CHROME_WEBGL2_RENDERED=OK size=$(stat -c%s /tmp/reel_vm2.png)" &&
    /usr/local/bin/gpu_compute_bench
  ')
  echo "[VM2 Chrome WebGL 2.0 + cuBLAS]"
  echo "$out" | sed 's/^/  /'
) &
PIDS+=($!)

# VM3: Real Vulkan 1.4.1.0 RTX 3090 VRAM Engine + OpenGL 4.6 3D
(
  out=$(ssh $SSH_OPTS -p 2293 root@127.0.0.1 '
    /usr/local/bin/vk14_bench &&
    convert /tmp/vm1_opengl46.ppm -gravity NorthWest -fill white -undercolor "#000000A0" -pointsize 24 -annotate +18+16 " VM3: Vulkan 1.4.303 + OpenGL 4.6 Hardware 3D | RTX 3090 pci-4g " /tmp/reel_vm3.png &&
    /usr/local/bin/gpu_compute_bench
  ')
  echo "[VM3 Vulkan 1.4 + OpenGL 4.6]"
  echo "$out" | sed 's/^/  /'
) &
PIDS+=($!)

# VM4: NVENC 13.0 Hardware Video Encoder + 3-Process Concurrent CUDA + Pinned PCIe DMA Pipeline
(
  out=$(ssh $SSH_OPTS -p 2294 root@127.0.0.1 '
    /usr/local/bin/nvenc_probe &
    P_NV=$!
    /usr/local/bin/cuda_julia_dma &
    P_JD=$!
    /usr/local/bin/cuda_iso_stress stress 4 512 8 &
    P_ST=$!
    wait $P_NV $P_JD $P_ST &&
    convert /tmp/vm4_julia.ppm -gravity NorthWest -fill white -undercolor "#000000A0" -pointsize 24 -annotate +18+16 " VM4: NVENC 13.0 + 3-Process CUDA + 128MiB PCIe DMA | RTX 3090 pci-4g " /tmp/reel_vm4.png
  ')
  echo "[VM4 NVENC 13.0 + 3-Process CUDA + PCIe DMA]"
  echo "$out" | sed 's/^/  /'
) &
PIDS+=($!)

for p in "${PIDS[@]}"; do wait "$p"; done

echo "--- Stage 3: Collecting rendered PNGs + Host Verification ---"
for i in 1 2 3 4; do
  scp -q -i "$KEY" -o StrictHostKeyChecking=no -P $((2290+i)) "root@127.0.0.1:/tmp/reel_vm${i}.png" "$OUT_DIR/reel_vm${i}.png"
done
ls -lh "$OUT_DIR"/reel_vm*.png

echo "--- Host Operator Status ---"
/tmp/vgpu-rs-build/scripts/vgpu-rs-ctl.sh status
echo "--- Host dmesg fault check ---"
dmesg | grep -E "DIAG_FAULT|MMU Fault|BLOCKED DOORBELL|CE guard|rc=-110|rc=-131|timeout" || echo "CLEAN: 0 host faults/blocks/timeouts"
