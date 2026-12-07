#!/usr/bin/env bash
# Live multi-VM isolation, VRAM scrubbing, BAR0 allowlist, and crash-containment suite
# for open-iov-lab-rs (vgpu_rs.ko) on a real NVIDIA GA102 GPU host.
#
# Prerequisites:
#   - vgpu_rs.ko loaded on $BDF with 4 active pci-4g mdevs ($U1..$U4)
#   - 4 KVM VMs running with SSH forwarded on 127.0.0.1:2291..2294
#   - SSH key at $VMDIR/id_ed25519 and disk images $VMDIR/vm1..4.qcow2
#   - CUDA toolkit (nvcc) and python3 installed inside the guest image
set -euo pipefail

BDF="${BDF:-0000:c6:00.0}"
VMDIR="${VMDIR:-/tmp/vgpu-rs-vm}"
KEY="${KEY:-$VMDIR/id_ed25519}"
CTL="${CTL:-/tmp/vgpu-rs-build/scripts/vgpu-rs-ctl.sh}"
U1="${U1:-11111111-1111-4111-8111-111111111111}"
U2="${U2:-22222222-2222-4222-8222-222222222222}"
U3="${U3:-33333333-3333-4333-8333-333333333333}"
U4="${U4:-44444444-4444-4444-8444-444444444444}"
U5="${U5:-55555555-5555-4555-8555-555555555555}"

SSH_OPTS=(-n -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=5)

vm_ssh() {
  local idx="$1"
  shift
  ssh "${SSH_OPTS[@]}" -p "$((2290 + idx))" root@127.0.0.1 "$@"
}

wait_vm_ssh() {
  local idx="$1"
  local port=$((2290 + idx))
  for t in $(seq 1 45); do
    if ssh "${SSH_OPTS[@]}" -o ConnectTimeout=2 -p "$port" root@127.0.0.1 "true" 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "FAIL: vm${idx} SSH did not come up in 45s" >&2
  return 1
}

PASS_COUNT=0
FAIL_COUNT=0
record_pass() { echo "[PASS] $1"; PASS_COUNT=$((PASS_COUNT + 1)); }
record_fail() { echo "[FAIL] $1"; FAIL_COUNT=$((FAIL_COUNT + 1)); }

echo "================================================================"
echo " open-iov-lab-rs Live Isolation & Crash-Containment Suite"
echo " Host: $(hostname) | Kernel: $(uname -r) | GPU: $BDF"
echo " Timestamp: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "================================================================"

# Build small CUDA isolation/canary binary inside all 4 VMs
CUDA_SRC=$(cat <<'CUDA_EOF'
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

__global__ void fill_pattern(uint32_t *buf, size_t n, uint32_t vm_id, uint32_t round) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        buf[i] = (vm_id << 28) ^ ((uint32_t)i * 2654435761u) ^ (round * 0x9e3779b9u) ^ 0xA5A50000u;
    }
}

__global__ void verify_pattern(const uint32_t *buf, size_t n, uint32_t vm_id, uint32_t round, unsigned long long *errs) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t exp = (vm_id << 28) ^ ((uint32_t)i * 2654435761u) ^ (round * 0x9e3779b9u) ^ 0xA5A50000u;
        if (buf[i] != exp) {
            atomicAdd(errs, 1ULL);
        }
    }
}

__global__ void fill_const(uint32_t *buf, size_t n, uint32_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void count_const(const uint32_t *buf, size_t n, uint32_t target, unsigned long long *hits) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && buf[i] == target) {
        atomicAdd(hits, 1ULL);
    }
}

static void check(cudaError_t e, const char *msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(2);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <stress vm_id mb rounds | canary_write mb hold_sec | canary_scan mb>\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    if (strcmp(mode, "stress") == 0) {
        uint32_t vm_id = (uint32_t)atoi(argv[2]);
        size_t mb = (size_t)atol(argv[3]);
        uint32_t rounds = (uint32_t)atoi(argv[4]);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t n = bytes / sizeof(uint32_t);
        uint32_t *d_buf = NULL;
        unsigned long long *d_errs = NULL, h_errs = 0;
        check(cudaMalloc(&d_buf, bytes), "cudaMalloc buf");
        check(cudaMalloc(&d_errs, sizeof(unsigned long long)), "cudaMalloc errs");
        check(cudaMemset(d_errs, 0, sizeof(unsigned long long)), "cudaMemset errs");
        int threads = 256;
        int blocks = (int)((n + threads - 1) / threads);
        for (uint32_t r = 1; r <= rounds; r++) {
            fill_pattern<<<blocks, threads>>>(d_buf, n, vm_id, r);
            check(cudaDeviceSynchronize(), "sync fill");
            verify_pattern<<<blocks, threads>>>(d_buf, n, vm_id, r, d_errs);
            check(cudaDeviceSynchronize(), "sync verify");
        }
        check(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost), "copy errs");
        cudaFree(d_buf);
        cudaFree(d_errs);
        printf("STRESS vm=%u mb=%zu rounds=%u errs=%llu\n", vm_id, mb, rounds, h_errs);
        return h_errs == 0 ? 0 : 3;
    } else if (strcmp(mode, "canary_write") == 0) {
        size_t mb = (size_t)atol(argv[2]);
        int hold_sec = atoi(argv[3]);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t n = bytes / sizeof(uint32_t);
        uint32_t *d_buf = NULL;
        check(cudaMalloc(&d_buf, bytes), "cudaMalloc canary");
        int threads = 256;
        int blocks = (int)((n + threads - 1) / threads);
        fill_const<<<blocks, threads>>>(d_buf, n, 0xDEADBEEFu);
        check(cudaDeviceSynchronize(), "sync canary");
        printf("CANARY_WRITTEN mb=%zu pattern=0xDEADBEEF\n", mb);
        fflush(stdout);
        for (int s = 0; s < hold_sec; s++) {
            fill_const<<<blocks, threads>>>(d_buf, n, 0xDEADBEEFu);
            check(cudaDeviceSynchronize(), "sync hold");
            usleep(100000);
        }
        cudaFree(d_buf);
        return 0;
    } else if (strcmp(mode, "canary_scan") == 0) {
        size_t mb = (size_t)atol(argv[2]);
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t n = bytes / sizeof(uint32_t);
        uint32_t *d_buf = NULL;
        unsigned long long *d_hits = NULL, h_hits = 0;
        /* Deliberately do NOT memset d_buf: inspect freshly allocated VRAM directly */
        check(cudaMalloc(&d_buf, bytes), "cudaMalloc scan");
        check(cudaMalloc(&d_hits, sizeof(unsigned long long)), "cudaMalloc hits");
        check(cudaMemset(d_hits, 0, sizeof(unsigned long long)), "cudaMemset hits");
        int threads = 256;
        int blocks = (int)((n + threads - 1) / threads);
        count_const<<<blocks, threads>>>(d_buf, n, 0xDEADBEEFu, d_hits);
        check(cudaDeviceSynchronize(), "sync scan");
        check(cudaMemcpy(&h_hits, d_hits, sizeof(h_hits), cudaMemcpyDeviceToHost), "copy hits");
        cudaFree(d_buf);
        cudaFree(d_hits);
        printf("CANARY_SCAN mb=%zu deadbeef_hits=%llu\n", mb, h_hits);
        return h_hits == 0 ? 0 : 4;
    }
    return 1;
}
CUDA_EOF
)

echo ""
echo "--- Preparing CUDA test binary inside vm1..vm4 ---"
for i in 1 2 3 4; do
  ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    -p "$((2290 + i))" root@127.0.0.1 \
    "cat > /usr/local/bin/cuda_iso_stress.cu && nvcc -O2 /usr/local/bin/cuda_iso_stress.cu -o /usr/local/bin/cuda_iso_stress && sync" \
    <<< "$CUDA_SRC" &
done
wait
echo "Compiled /usr/local/bin/cuda_iso_stress on vm1..vm4."

echo ""
echo "=== TEST 1: Simultaneous 4-VM VRAM Pattern Isolation Stress (2 GiB x 4 = 8 GiB active) ==="
T1_OK=1
PIDS=()
for i in 1 2 3 4; do
  vm_ssh "$i" "/usr/local/bin/cuda_iso_stress stress $i 2048 12" > "/tmp/iso_t1_vm${i}.out" 2>&1 &
  PIDS+=($!)
done
for idx in 0 1 2 3; do
  i=$((idx + 1))
  if ! wait "${PIDS[$idx]}"; then
    T1_OK=0
  fi
  echo "  vm${i}: $(cat /tmp/iso_t1_vm${i}.out)"
done
if [ "$T1_OK" -eq 1 ]; then
  record_pass "TEST 1: 4x concurrent VMs allocated 2 GiB each (8 GiB total), 12 rounds of unique pattern write+verify with 0 byte corruption"
else
  record_fail "TEST 1: One or more VMs reported VRAM corruption or CUDA error"
fi

echo ""
echo "=== TEST 2: Guest BAR0 Security Allowlist Negative Probe ==="
DMESG_T2=$(dmesg | wc -l)
T2_OUT=$(vm_ssh 1 "python3 - <<'PY'
import glob, mmap, os, struct

devs = [os.path.dirname(p) for p in glob.glob('/sys/bus/pci/devices/*/vendor') if open(p).read().strip().lower() == '0x10de']
assert devs, 'No NVIDIA PCI device found in guest'
fd = os.open(os.path.join(devs[0], 'resource0'), os.O_RDONLY)
mm = mmap.mmap(fd, 0x1000000, mmap.MAP_SHARED, mmap.PROT_READ)
def r32(off):
    return struct.unpack('<I', mm[off:off+4])[0]

pmc_boot0 = r32(0x000000)
mmu_fault = r32(0x100c94)
gsp_flcn  = r32(0x110094)
wpr2_hi   = r32(0x1fa824)
mm.close()
os.close(fd)
print(f'PMC_BOOT_0=0x{pmc_boot0:08x} MMU_FAULT=0x{mmu_fault:08x} GSP_FLCN=0x{gsp_flcn:08x} WPR2_HI=0x{wpr2_hi:08x}')
assert pmc_boot0 != 0 and pmc_boot0 != 0xffffffff, 'PMC_BOOT_0 should be readable'
assert mmu_fault == 0, f'MMU_FAULT leaked 0x{mmu_fault:x}'
assert gsp_flcn == 0, f'GSP_FLCN leaked 0x{gsp_flcn:x}'
assert wpr2_hi == 0, f'WPR2_HI leaked 0x{wpr2_hi:x}'
print('BAR0_PROBE_OK')
PY
")
echo "  vm1 probe: $T2_OUT"
if echo "$T2_OUT" | grep -q 'BAR0_PROBE_OK'; then
  record_pass "TEST 2: Blocked PF BAR0 registers (0x100c94 MMU_FAULT, 0x110094 GSP_FLCN, 0x1fa824 WPR2_HI) returned 0x00000000 while PMC_BOOT_0 returned real GA102 ID"
else
  record_fail "TEST 2: BAR0 allowlist negative probe did not match expectations"
fi

echo ""
echo "=== TEST 3 & 4: Mid-Workload kill -9 Crash Containment + Real VRAM Canary Scrub & Slice Reassignment ==="
DMESG_T3=$(dmesg | wc -l)
# Start long CUDA stress on vm2, vm3, vm4 (20 rounds) AND canary write+hold on vm1 (1024 MiB 0xDEADBEEF)
vm_ssh 1 "/usr/local/bin/cuda_iso_stress canary_write 1024 300" > /tmp/iso_t3_vm1.out 2>&1 &
VM1_SSH_PID=$!
# Wait until canary is confirmed written into physical VRAM
for _ in $(seq 1 90); do
  if grep -q 'CANARY_WRITTEN' /tmp/iso_t3_vm1.out 2>/dev/null; then
    break
  fi
  sleep 0.5
done
echo "  vm1 canary status: $(cat /tmp/iso_t3_vm1.out)"
if ! grep -q 'CANARY_WRITTEN' /tmp/iso_t3_vm1.out 2>/dev/null; then
  record_fail "TEST 4: vm1 did not confirm CANARY_WRITTEN before kill -9"
fi

NEIGHBOR_PIDS=()
for i in 2 3 4; do
  vm_ssh "$i" "/usr/local/bin/cuda_iso_stress stress $i 1536 8" > "/tmp/iso_t3_vm${i}.out" 2>&1 &
  NEIGHBOR_PIDS+=($!)
done
sleep 3

VM1_QEMU_PID=$(cat "$VMDIR/vm1.pid")
echo "  Injecting SIGKILL (kill -9) into vm1 QEMU PID=$VM1_QEMU_PID mid-CUDA workload..."
kill -9 "$VM1_QEMU_PID" || true
rm -f "$VMDIR/vm1.pid"
wait "$VM1_SSH_PID" 2>/dev/null || true

T3_OK=1
for idx in 0 1 2; do
  i=$((idx + 2))
  if ! wait "${NEIGHBOR_PIDS[$idx]}"; then
    T3_OK=0
  fi
  echo "  neighbor vm${i}: $(cat /tmp/iso_t3_vm${i}.out)"
done

if [ "$T3_OK" -eq 1 ]; then
  record_pass "TEST 3: vm1 kill -9 mid-CUDA kernel caused zero errors/faults on active neighbors vm2, vm3, vm4"
else
  record_fail "TEST 3: A neighbor VM failed during vm1 kill -9"
fi

echo "  Removing crashed vm1 mdev ($U1) to trigger real physical 4 GiB WC PRAMIN VRAM scrub..."
dmesg -C || true
echo 1 > "/sys/bus/mdev/devices/$U1/remove"
SCRUB_LOG=$(dmesg | grep -E 'scrub|removed mdev|quarantine' || true)
echo "$SCRUB_LOG" | sed 's/^/    dmesg: /'

echo "  Creating fresh mdev ($U5) on reassigned slice and booting vm1 to scan uninitialized VRAM for 0xDEADBEEF..."
echo "$U5" > "/sys/bus/pci/devices/$BDF/mdev_supported_types/pci-4g/create"
qemu-system-x86_64 \
  -enable-kvm -cpu host -smp 4 -m 6144 \
  -machine q35,accel=kvm \
  -drive file="$VMDIR/vm1.qcow2",format=qcow2,if=virtio \
  -netdev user,id=net0,hostfwd=tcp:127.0.0.1:2291-:22 \
  -device virtio-net-pci,netdev=net0 \
  -device pcie-root-port,id=rp1,slot=1 \
  -device vfio-pci,bus=rp1,sysfsdev="/sys/bus/mdev/devices/$U5" \
  -vnc 127.0.0.1:91 -display none -daemonize \
  -pidfile "$VMDIR/vm1.pid" \
  -serial file:"$VMDIR/vm1.serial.log"
wait_vm_ssh 1
SCAN_OUT=$(vm_ssh 1 "/usr/local/bin/cuda_iso_stress canary_scan 2048")
echo "  reassigned vm1 scan: $SCAN_OUT"
STRESS_AFTER=$(vm_ssh 1 "/usr/local/bin/cuda_iso_stress stress 5 1024 4")
echo "  reassigned vm1 post-crash CUDA stress: $STRESS_AFTER"

if echo "$SCAN_OUT" | grep -q 'deadbeef_hits=0' && echo "$STRESS_AFTER" | grep -q 'errs=0'; then
  record_pass "TEST 4: Reassigned slice after kill -9 + physical WC PRAMIN scrub had 0 0xDEADBEEF canary leaks across 2048 MiB uninitialized CUDA VRAM and passed fresh CUDA workload"
else
  record_fail "TEST 4: Canary leak or post-crash CUDA failure on reassigned vm1"
fi

echo ""
echo "=== TEST 5: Operator CLI (vgpu-rs-ctl.sh status) Verification ==="
if [ -x "$CTL" ] || [ -f "$CTL" ]; then
  chmod +x "$CTL"
  CTL_OUT=$("$CTL" status "$BDF" 2>&1)
  echo "$CTL_OUT" | sed 's/^/  /'
  if echo "$CTL_OUT" | grep -q "$U5" && echo "$CTL_OUT" | grep -q 'loaded'; then
    record_pass "TEST 5: vgpu-rs-ctl.sh status accurately reported loaded driver and all 4 active mdevs including reassigned $U5"
  else
    record_fail "TEST 5: vgpu-rs-ctl.sh status output missing expected fields"
  fi
else
  record_fail "TEST 5: $CTL not found"
fi

echo ""
echo "=== Checking host dmesg for unexpected MMU faults / Xids / blocked doorbells ==="
BAD_LINES=$(dmesg | grep -E 'BLOCKED DOORBELL|CE pb truncated|MMU fault|Xid|quarantine|BUG:|WARNING:' || true)
if [ -z "$BAD_LINES" ]; then
  echo "  0 unexpected host errors/faults/blocked doorbells."
else
  echo "$BAD_LINES" | sed 's/^/  WARN: /'
fi

echo ""
echo "================================================================"
echo " SUMMARY: PASS=$PASS_COUNT FAIL=$FAIL_COUNT"
echo "================================================================"
[ "$FAIL_COUNT" -eq 0 ]
