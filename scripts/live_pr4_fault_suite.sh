#!/usr/bin/env bash
# PR #4 Live RTX 3090 Isolation, Post-Seal TOCTOU, Sibling Survival & Fault-Injection Suite
#
# Runs on the GA102 test host (e.g. kpg-epyc-01) against:
#   - Production `kmod/vgpu_rs.ko` (audited for 0 fault symbols/params/strings)
#   - Separate test-only `kmod/vgpu_rs_fault_test.ko` (root-only one-shot hooks)
#
# Safety invariants:
#   - Uses ONLY ephemeral qcow2 overlays under /tmp/vgpu-rs-stress/
#   - Never touches golden disks or Proxmox VMs (e.g. VM 121)
#   - Leaves vgpu_rs / vgpu_rs_fault_test unloaded (WPR2_HI=0x00000000) on exit.
set -euo pipefail

KMOD_DIR="${KMOD_DIR:-/tmp/vgpu-rs-build-pr4/kmod}"
BDF="${BDF:-0000:c6:00.0}"
VM_DIR="${VM_DIR:-/tmp/vgpu-rs-vm}"
STRESS_DIR="${STRESS_DIR:-/tmp/vgpu-rs-stress}"
SSH_OPT="-i ${VM_DIR}/id_ed25519 -o StrictHostKeyChecking=no -o ConnectTimeout=5 -o BatchMode=yes"
FT_DIR="/sys/kernel/debug/vgpu_rs_fault_test"

mkdir -p "${STRESS_DIR}"

kill_test_vms() {
  pkill -9 -f "[q]emu-system.*iso-vm" || true
  for _ in $(seq 1 15); do
    pgrep -f "[q]emu-system.*iso-vm" >/dev/null 2>&1 || break
    sleep 1
  done
  for d in /sys/bus/mdev/devices/*; do
    [ -e "$d/remove" ] && echo 1 > "$d/remove" || true
  done
  rm -f "${STRESS_DIR}"/iso_vm*.qcow2 "${STRESS_DIR}"/iso_vm*.log
}

unload_all() {
  kill_test_vms
  if grep -Eq '^vgpu_rs_fault_test[[:space:]]' /proc/modules; then
    if [ -w "${FT_DIR}/arm" ]; then
      echo "release_suppressed_quarantine" > "${FT_DIR}/arm" 2>/dev/null || true
    fi
    for _ in $(seq 1 10); do
      rmmod vgpu_rs_fault_test && break || sleep 1
    done
  fi
  if grep -Eq '^vgpu_rs[[:space:]]' /proc/modules; then
    for _ in $(seq 1 10); do
      rmmod vgpu_rs && break || sleep 1
    done
  fi
}
trap unload_all EXIT

load_mod() {
  local ko="$1"
  unload_all
  sleep 1
  echo 8 > "/sys/bus/pci/devices/${BDF}/resource1_resize" 2>/dev/null || true
  dmesg -C
  insmod "$ko" "bdf=${BDF}" hazard_ack=1 boot_gsp=1
  sleep 1
}

create_mdev() {
  local ty="$1"
  local u
  u=$(cat /proc/sys/kernel/random/uuid)
  echo "$u" > "/sys/bus/pci/devices/${BDF}/mdev_supported_types/pci-${ty}/create"
  echo "$u"
}

start_lin_vm() {
  local name="$1" port="$2" uuid="$3"
  local ovl="${STRESS_DIR}/${name}.qcow2"
  rm -f "$ovl" "${STRESS_DIR}/${name}.log" "${STRESS_DIR}/${name}.qmp"
  qemu-img create -f qcow2 -b "${VM_DIR}/base_games.qcow2" -F qcow2 "$ovl" >/dev/null
  qemu-system-x86_64 -name "$name" -machine q35,accel=kvm -cpu host -smp 4 \
    -m 4096,slots=2,maxmem=5120M \
    -object memory-backend-ram,id=ram0,size=4096M \
    -numa node,nodeid=0,cpus=0-3,memdev=ram0 \
    -numa node,nodeid=1 \
    -object memory-backend-ram,id=mvmem,size=256M \
    -device virtio-mem-pci,id=vmem0,node=1,memdev=mvmem,requested-size=256M \
    -kernel "${VM_DIR}/distros/vmlinuz-6.8" -initrd "${VM_DIR}/distros/initrd-6.8" \
    -append "root=/dev/vda1 rw console=ttyS0 nokaslr memhp_default_state=online" \
    -drive "file=${ovl},if=virtio,format=qcow2" \
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${port}-:22" -device virtio-net-pci,netdev=net0 \
    -device pcie-root-port,id=rp1,slot=1 -device "vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/${uuid}" \
    -qmp "unix:${STRESS_DIR}/${name}.qmp,server,nowait" \
    -vga std -display none -serial "file:${STRESS_DIR}/${name}.log" -daemonize
  for _ in $(seq 1 30); do
    if timeout 8 ssh $SSH_OPT -p "$port" root@127.0.0.1 \
      "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader" 2>/dev/null; then
      return 0
    fi
    sleep 2
  done
  echo "FAIL: ${name} did not boot to nvidia-smi" >&2
  return 1
}

ft_val() {
  local key="$1"
  grep -oE "${key}=[^ ]+" "${FT_DIR}/status" | head -n1 | cut -d= -f2
}

run_cuda_check() {
  local port="$1" iters="${2:-5}" sz="${3:-4194304}"
  timeout 60 ssh $SSH_OPT -p "$port" root@127.0.0.1 "python3 - <<'PY'
import ctypes, time
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
sz = ${sz}
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), sz) == 0
src = (ctypes.c_ubyte * sz)()
dst = (ctypes.c_ubyte * sz)()
t0 = time.perf_counter()
for i in range(${iters}):
    v = (i * 17 + 0x33) & 0xff
    src[0], src[sz - 1] = v, (v ^ 0xa5)
    assert cu.cuMemcpyHtoD_v2(dptr, src, sz) == 0
    assert cu.cuMemcpyDtoH_v2(dst, dptr, sz) == 0
    assert dst[0] == v and dst[sz - 1] == (v ^ 0xa5), f'mismatch at {i}'
dt = (time.perf_counter() - t0) * 1000.0
print(f'CUDA_OK iters=${iters} sz=${sz} dt={dt:.1f}ms')
cu.cuMemFree_v2(dptr)
cu.cuCtxDestroy_v2(ctx)
PY"
}

echo "=================================================================="
echo "=== [Phase 0] Build Production + Test Modules & Run ELF Audit  ==="
echo "=================================================================="
make -C "${KMOD_DIR}" fault-test-modules
make -C "${KMOD_DIR}" modules
make -C "${KMOD_DIR}" elf-audit

echo "=================================================================="
echo "=== [Phase 1] Post-Seal TOCTOU + unmap_during_prep + Small-PB  ==="
echo "=================================================================="
load_mod "${KMOD_DIR}/vgpu_rs_fault_test.ko"
U1=$(create_mdev 2g)
start_lin_vm iso-vm1 12050 "$U1"

echo "reset" > "${FT_DIR}/arm"
echo "1 0 post_seal_toctou" > "${FT_DIR}/arm"
run_cuda_check 12050 10 1048576
cat "${FT_DIR}/status"
TM=$(ft_val toctou_mutated)
TC=$(ft_val toctou_completed)
[ "$TM" -ge 1 ] && [ "$TC" -ge 1 ] || { echo "FAIL: post_seal_toctou did not fire/complete (mut=$TM comp=$TC)" >&2; exit 1; }
if dmesg | grep -E "MMU Fault|Xid|ILLEGAL|shadow CE.*timeout"; then
  echo "FAIL: GPU fault observed during post_seal_toctou!" >&2
  exit 1
fi
echo "PASS [Test 1]: post_seal_toctou poisoned guest PB with NVC56F_ILLEGAL after seal -> hardware executed ONLY sealed shadow_pb (mut=$TM comp=$TC, 0 faults)"

echo "1 0 unmap_during_prep" > "${FT_DIR}/arm"
run_cuda_check 12050 5 1048576 || true
cat "${FT_DIR}/status"
FC1=$(ft_val fired_count)
UPA=$(ft_val unmap_prep_aborts)
UPH=$(ft_val unmap_prep_hw_put_delta)
UPL=$(ft_val unmap_prep_leases_delta)
UPP=$(ft_val unmap_prep_pb_used_after)
[ "$FC1" -ge 2 ] && [ "$UPA" -ge 1 ] && [ "$UPH" -eq 0 ] && [ "$UPL" -eq 0 ] && [ "$UPP" -eq 0 ] || {
  echo "FAIL: unmap_during_prep invariant violation (fired=$FC1 aborts=$UPA hw_put_d=$UPH leases_d=$UPL pb_used=$UPP)" >&2
  exit 1
}
# Verify subsequent clean CUDA run succeeds on same VM with 0 leaks
run_cuda_check 12050 5 1048576
echo "PASS [Test 2a]: unmap_during_prep aborted unpublished batch (hw_put_delta=0, leases_delta=0, pb_used=0) & next CUDA run PASS"

echo "1 0 shadow_exhaust" > "${FT_DIR}/arm"
run_cuda_check 12050 2 65536 || true
FC2=$(ft_val fired_count)
[ "$FC2" -ge 3 ] || { echo "FAIL: shadow_exhaust did not fire (fired=$FC2)" >&2; exit 1; }
run_cuda_check 12050 5 65536
echo "PASS [Test 2b]: shadow_exhaust rejected ALLOC fail-closed & next CUDA run PASS"

echo "1 0 ring_pressure" > "${FT_DIR}/arm"
run_cuda_check 12050 5 65536
RPR=$(ft_val ring_pressure_recovered)
[ "$RPR" -ge 1 ] || { echo "FAIL: ring_pressure did not recover cleanly (rec=$RPR)" >&2; exit 1; }
echo "PASS [Test 2c]: ring_pressure backpressure recovered cleanly (recovered=$RPR) & CUDA PASS"

echo "=== [Test 2d] Same-VM Tracked Partial VFIO Unmap While In-Flight Shadow Channel Survives ==="
# 1. Start Context A's CONTINUOUS in-flight CUDA transfer loop pinned strictly to
#    NUMA node 0 (set_mempolicy MPOL_BIND node 0) so Context A NEVER touches node 1.
# 2. Run Helper B on a separate CUDA context using a 16 MiB user buffer bound strictly
#    to NUMA node 1 (virtio-mem-pci 256 MiB) via mbind(MPOL_BIND, node 1), verified
#    100% inside node1 GPA range via /proc/self/pagemap, then cuMemHostRegister_v2 +
#    cuMemcpyHtoD_v2 so vgpu_rs pins those exact node1 GPAs in m->pin_list & maps them!
#    Helper B then unregisters & destroys its context (leaving m->pin_list tracking node1).
# 3. Shrink virtio-mem-pci requested-size from 256 MiB -> 0 via QMP WHILE Context A is
#    actively transferring! virtio_mem unplugs ~254 MiB of 2 MiB sub-blocks -> QEMU fires
#    VFIO_IOMMU_UNMAP_DMA (vgpu_vfio_dma_unmap) on the tracked node1 GPAs!
# 4. Assert: QMP returned 0 errors and size dropped >= 200 MiB, kernel observed
#    partial_unmap_survived >= 1, and Context A finished continuously with 0 faults!
rm -f "${STRESS_DIR}/test2d_out"
timeout 90 ssh $SSH_OPT -p 12050 root@127.0.0.1 "rm -f /tmp/t2d_stop && python3 - <<'PY'
import ctypes, os, time
libc = ctypes.CDLL('libc.so.6', use_errno=True)
nm0 = ctypes.c_ulong(1 << 0)
assert libc.syscall(238, 2, ctypes.byref(nm0), ctypes.c_ulong(64)) == 0
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
sz = 262144
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), sz) == 0
src = (ctypes.c_ubyte * sz)()
dst = (ctypes.c_ubyte * sz)()
iters = 0
while not os.path.exists('/tmp/t2d_stop') or iters < 20:
    v = (iters * 13 + 0x11) & 0xff
    src[0], src[sz - 1] = v, (v ^ 0x5a)
    assert cu.cuMemcpyHtoD_v2(dptr, src, sz) == 0
    assert cu.cuMemcpyDtoH_v2(dst, dptr, sz) == 0
    assert dst[0] == v and dst[sz - 1] == (v ^ 0x5a), f'mismatch at {iters}'
    iters += 1
    if iters == 5:
        print('INFLIGHT_RUNNING', flush=True)
    time.sleep(0.005)
    if iters > 20000:
        break
print(f'AFTER_UNMAP_CONTINUOUS_OK iters={iters}', flush=True)
cu.cuMemFree_v2(dptr)
cu.cuCtxDestroy_v2(ctx)
PY" </dev/null > "${STRESS_DIR}/test2d_out" 2>&1 &
T2D_PID=$!
for _ in $(seq 1 50); do
  grep -q "INFLIGHT_RUNNING" "${STRESS_DIR}/test2d_out" 2>/dev/null && break
  sleep 0.2
done
grep -q "INFLIGHT_RUNNING" "${STRESS_DIR}/test2d_out" || { cat "${STRESS_DIR}/test2d_out"; exit 1; }
# Run Helper B (while Context A keeps nvidia.ko open on node 0!) to pin 16 MiB of node1
# virtio-mem GPAs via cuMemHostRegister_v2 + cuMemcpyHtoD_v2, verified via /proc/self/pagemap!
timeout 60 ssh $SSH_OPT -p 12050 root@127.0.0.1 "python3 - <<'PY'
import ctypes, glob, mmap, os, struct
blocks = sorted(glob.glob('/sys/devices/system/node/node1/memory[0-9]*'))
assert blocks, 'no virtio-mem blocks found on node1'
bsz = int(open('/sys/devices/system/memory/block_size_bytes').read().strip(), 16)
pidxs = [int(open(os.path.join(b, 'phys_index')).read().strip(), 16) for b in blocks]
vmem_lo = min(pidxs) * bsz
vmem_hi = (max(pidxs) + 1) * bsz
print(f'NODE1_VMEM_GPA=[0x{vmem_lo:x}..0x{vmem_hi:x})')
libc = ctypes.CDLL('libc.so.6', use_errno=True)
nm0 = ctypes.c_ulong(1 << 0)
assert libc.syscall(238, 2, ctypes.byref(nm0), ctypes.c_ulong(64)) == 0
sz = 16 * 1024 * 1024
buf = mmap.mmap(-1, sz, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
nm1 = ctypes.c_ulong(1 << 1)
assert libc.syscall(237, ctypes.c_void_p(addr), ctypes.c_ulong(sz), 2, ctypes.byref(nm1), ctypes.c_ulong(64), 0) == 0
for off in range(0, sz, 4096):
    buf[off] = 0x5c
in_vmem = 0
with open('/proc/self/pagemap', 'rb') as pm:
    for off in range(0, sz, 4096):
        pm.seek(((addr + off) >> 12) * 8)
        ent = struct.unpack('<Q', pm.read(8))[0]
        if (ent >> 63) & 1:
            gpa = (ent & ((1 << 55) - 1)) << 12
            if vmem_lo <= gpa < vmem_hi:
                in_vmem += 1
print(f'VMEM_PIN_PAGES={in_vmem}/{sz // 4096}')
assert in_vmem == sz // 4096, f'not all pages on node1 virtio-mem ({in_vmem})'
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
r_reg = cu.cuMemHostRegister_v2(ctypes.c_void_p(addr), sz, 0)
assert r_reg == 0, f'cuMemHostRegister_v2 failed rc={r_reg}'
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), sz) == 0
assert cu.cuMemcpyHtoD_v2(dptr, ctypes.c_void_p(addr), sz) == 0
assert cu.cuCtxSynchronize() == 0
assert cu.cuMemFree_v2(dptr) == 0
assert cu.cuMemHostUnregister(ctypes.c_void_p(addr)) == 0
assert cu.cuCtxDestroy_v2(ctx) == 0
buf.close()
print('VMEM_PINNED_OK')
PY"
# Shrink virtio-mem-pci to 0 via QMP WHILE Context A is actively transferring on node 0!
python3 - <<'PY'
import json, socket, time
class Qmp:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(path)
        self.s.settimeout(15.0)
        self.f = self.s.makefile("rwb", buffering=0)
        assert "QMP" in json.loads(self.f.readline())
        self.cmd("qmp_capabilities")
    def cmd(self, execute, arguments=None):
        req = {"execute": execute}
        if arguments is not None:
            req["arguments"] = arguments
        self.f.write((json.dumps(req) + "\n").encode())
        while True:
            msg = json.loads(self.f.readline())
            if "event" in msg:
                continue
            assert "error" not in msg, f"QMP error on {execute}: {msg}"
            return msg.get("return")
    def close(self):
        self.f.close()
        self.s.close()
q = Qmp("/tmp/vgpu-rs-stress/iso-vm1.qmp")
before = q.cmd("qom-get", {"path": "/machine/peripheral/vmem0", "property": "size"})
assert before == 256 * 1024 * 1024, f"unexpected initial vmem size={before}"
q.cmd("qom-set", {"path": "/machine/peripheral/vmem0", "property": "requested-size", "value": 0})
after = before
for _ in range(30):
    after = q.cmd("qom-get", {"path": "/machine/peripheral/vmem0", "property": "size"})
    if before - after >= 200 * 1024 * 1024:
        break
    time.sleep(0.25)
q.close()
print(f"QMP_VMEM_UNPLUG_CONFIRMED before={before} after={after} unplugged={before - after}")
assert before - after >= 200 * 1024 * 1024, f"virtio-mem did not unplug >=200MiB (before={before} after={after})"
PY
sleep 1
ssh $SSH_OPT -p 12050 root@127.0.0.1 "touch /tmp/t2d_stop"
wait "$T2D_PID"
cat "${STRESS_DIR}/test2d_out"
cat "${FT_DIR}/status"
PUS=$(ft_val partial_unmap_survived)
grep -q "AFTER_UNMAP_CONTINUOUS_OK" "${STRESS_DIR}/test2d_out" && [ "$PUS" -ge 1 ] || {
  echo "FAIL: surviving in-flight shadowed channel failed or kernel did not observe tracked partial unmap (pus=$PUS)!" >&2
  exit 1
}
if dmesg | grep -E "MMU Fault|Xid|shadow CE.*timeout"; then
  echo "FAIL: GPU fault observed during unrelated same-VM VFIO unmap!" >&2
  exit 1
fi
echo "PASS [Test 2d]: tracked virtio-mem VFIO unmap confirmed via QMP (partial_unmap_survived=$PUS) while continuous in-flight shadowed channel completed with 0 faults!"

echo "=== [Test 3] Small-PB-Heavy Workload (2000 x 4 KiB H2D/D2H) ==="
run_cuda_check 12050 2000 4096
if dmesg | grep -E "MMU Fault|Xid|shadow CE.*timeout"; then
  echo "FAIL: GPU fault during small-PB storm!" >&2
  exit 1
fi
echo "PASS [Test 3]: 2000-iteration small-PB storm completed with 0 faults"

echo "=================================================================="
echo "=== [Phase 2] VM-Local Quarantine & Healthy Sibling Survival   ==="
echo "=================================================================="
U2=$(create_mdev 2g)
start_lin_vm iso-vm2 12051 "$U2"

# Keep an active CUDA context + live shadow channels + pinned sysmem open on VM1
# so hard-kill leaves REAL residual DMA, shadow storage, and GSP-RM roots!
ssh $SSH_OPT -p 12050 root@127.0.0.1 "python3 - <<'PY'
import ctypes, time
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 1048576) == 0
buf = (ctypes.c_ubyte * 1048576)()
assert cu.cuMemcpyHtoD_v2(dptr, buf, 1048576) == 0
time.sleep(60)
PY" >/dev/null 2>&1 &
VM1_HOLD_PID=$!
sleep 3

# Launch continuous CUDA workload on healthy sibling VM2 in background
run_cuda_check 12051 120 4194304 > "${STRESS_DIR}/sibling_vm2.out" 2>&1 &
SIB_PID=$!
sleep 2

# Quarantine & hard-kill VM1 (with live CUDA channels/shadow/pins!) while VM2 runs CUDA!
echo "1 0 force_quarantine_close" > "${FT_DIR}/arm"
pkill -9 -f "[q]emu-system.*iso-vm1" || true
kill -9 "$VM1_HOLD_PID" 2>/dev/null || true
wait "$VM1_HOLD_PID" 2>/dev/null || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U1}/remove"
sleep 1

# Wait for sibling VM2 to finish ALL 120 CUDA iterations cleanly!
wait "$SIB_PID"
cat "${STRESS_DIR}/sibling_vm2.out"
grep -q "CUDA_OK iters=120" "${STRESS_DIR}/sibling_vm2.out"
cat "${FT_DIR}/status"
LOC_ISO=$(ft_val local_iso_ok)
PF_ESC=$(ft_val pf_stop_escalated)
REUSE1=$(ft_val last_vm_reusable)
[ "$LOC_ISO" -ge 1 ] && [ "$PF_ESC" -eq 0 ] && [ "$REUSE1" -eq 0 ] || {
  echo "FAIL: local isolation mismatch (loc=$LOC_ISO pf_esc=$PF_ESC reuse=$REUSE1)" >&2
  exit 1
}
echo "PASS [Test 4a]: VM1 isolated locally (loc=$LOC_ISO, pf_esc=$PF_ESC, vm1_reusable=$REUSE1) while sibling VM2 ran 120 CUDA DMA loops uninterrupted!"

# Test scrub_readback_fail on a fresh VM3 while sibling VM2 STILL runs CUDA!
U3=$(create_mdev 2g)
start_lin_vm iso-vm3 12052 "$U3"
run_cuda_check 12052 3 1048576
echo "3 0 scrub_readback_fail" > "${FT_DIR}/arm"
pkill -9 -f "[q]emu-system.*iso-vm3" || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U3}/remove"
sleep 1
REUSE3=$(ft_val last_vm_reusable)
[ "$REUSE3" -eq 0 ] || { echo "FAIL: scrub_readback_fail allowed reuse ($REUSE3)" >&2; exit 1; }
run_cuda_check 12051 10 1048576
echo "PASS [Test 4b]: scrub_readback_fail quarantined VM3 slice & ID (reusable=$REUSE3) while sibling VM2 stayed 100% healthy!"

# Test 4c: reconcile_fail on fresh VM4 -> admission closes BEFORE waking waiters, sibling VM2 healthy!
U4=$(create_mdev 2g)
start_lin_vm iso-vm4 12053 "$U4"
echo "4 0 reconcile_fail" > "${FT_DIR}/arm"
timeout 25 ssh $SSH_OPT -p 12053 root@127.0.0.1 "python3 - <<'PY'
import ctypes
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 1048576) == 0
buf = (ctypes.c_ubyte * 1048576)()
cu.cuMemcpyHtoD_v2(dptr, buf, 1048576)
cu.cuCtxSynchronize()
PY" >/dev/null 2>&1 || true
RQ=$(ft_val reconcile_quarantined)
[ "$RQ" -ge 1 ] || { echo "FAIL: reconcile_fail did not quarantine VM4 (rq=$RQ)" >&2; exit 1; }
# Subsequent CUDA on quarantined VM4 MUST fail closed (bounded timeout since doorbells are blocked)!
if timeout 15 ssh $SSH_OPT -p 12053 root@127.0.0.1 "python3 - <<'PY'
import ctypes
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 65536) == 0
buf = (ctypes.c_ubyte * 65536)()
assert cu.cuMemcpyHtoD_v2(dptr, buf, 65536) == 0
assert cu.cuCtxSynchronize() == 0
PY" >/dev/null 2>&1; then
  echo "FAIL: VM4 admitted CUDA after post-completion reconciliation failure!" >&2
  exit 1
fi
pkill -9 -f "[q]emu-system.*iso-vm4" || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U4}/remove"
sleep 1
run_cuda_check 12051 10 1048576
echo "PASS [Test 4c]: reconcile_fail closed admission & quarantined VM4 (rq=$RQ) while sibling VM2 stayed 100% healthy!"

# Test 4d: ambig_chan_alloc on fresh VM5 -> confirmed unrelated Object & Root FREE
# leaves unresolved shadow intact, then tracked-root teardown isolates locally!
U5=$(create_mdev 2g)
start_lin_vm iso-vm5 12054 "$U5"
# 1. Start Process A (NVML) on its own separate RM root client (root_A) BEFORE
#    ambig_chan_alloc so it holds unrelated Device/Subdevice objects + root_A.
# 2. Build a tiny LD_PRELOAD shim inside VM5 that flips one user COPY channel
#    allocation (0xc56f) in Process B onto COPY0 (eng=0xb, DENY_PHYSICAL_MODE_CE=0)
#    and keeps Process B's root_B open after ambig_chan_alloc returns NV_ERR_GENERIC.
# 3. Release Process A (nvmlShutdown -> confirmed unrelated Object & Root FREEs)
#    and assert unresolved_shadow_cnt>=1, unresolved_shadow_bytes>0,
#    unrelated_obj_frees>=1, and unrelated_root_frees>=1!
# 4. Hard-kill & remove VM5 -> tracked root_B free resolves the child shadow via
#    VM-local isolation (pf_esc=0, usc_after=0) while sibling VM2 stays 100% healthy!
rm -f "${STRESS_DIR}/vm5_unrel.out" "${STRESS_DIR}/vm5_ambig.out"
ssh $SSH_OPT -p 12054 root@127.0.0.1 "rm -f /tmp/vm5_free_unrel /tmp/vm5_go /tmp/vm5_hit /tmp/vm5_done && cat > /tmp/vm5_shim.c <<'CEOF'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>

static int (*real_ioctl)(int, unsigned long, ...);
static int done = 0;
static uint32_t ce_tsg = 0;

int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    void *arg;
    va_start(ap, req);
    arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl)
        real_ioctl = dlsym(RTLD_NEXT, \"ioctl\");
    if (!done && _IOC_TYPE(req) == 0x46 && _IOC_NR(req) == 0x2b && arg && access(\"/tmp/vm5_go\", F_OK) == 0) {
        uint32_t *hdr = (uint32_t *)arg;
        uint8_t *p = *(uint8_t **)((uint8_t *)arg + 16);
        if (hdr[3] == 0xa06cu && p) {
            uint32_t *teng = (uint32_t *)(p + 12);
            fprintf(stderr, \"[vm5_shim] 0xa06c ho=0x%x teng=0x%x\\n\", hdr[2], *teng);
            if (*teng >= 0x0bu && *teng <= 0x12u) {
                *teng = 0x0bu;
                ce_tsg = hdr[2];
            }
        } else if (hdr[3] == 0xc56fu && p) {
            uint32_t *flags = (uint32_t *)(p + 20);
            uint32_t *eng = (uint32_t *)(p + 128);
            fprintf(stderr, \"[vm5_shim] 0xc56f hp=0x%x ho=0x%x flags=0x%x eng=0x%x ce_tsg=0x%x\\n\",
                    hdr[1], hdr[2], *flags, *eng, ce_tsg);
            if ((*eng >= 0x0bu && *eng <= 0x12u) || (ce_tsg && hdr[1] == ce_tsg)) {
                int r, tfd;
                *flags &= ~(1u << 7);
                *eng = 0x0bu;
                done = 1;
                r = real_ioctl(fd, req, arg);
                fprintf(stderr, \"[vm5_shim] 0xc56f returned r=%d status=0x%x\\n\", r, hdr[6]);
                tfd = open(\"/tmp/vm5_hit\", O_CREAT | O_WRONLY, 0644);
                if (tfd >= 0) close(tfd);
                for (int i = 0; i < 300; i++) {
                    if (access(\"/tmp/vm5_done\", F_OK) == 0) break;
                    usleep(100000);
                }
                return r;
            }
        }
    }
    return real_ioctl(fd, req, arg);
}
CEOF
gcc -shared -fPIC -O2 /tmp/vm5_shim.c -o /tmp/vm5_shim.so -ldl"
ssh $SSH_OPT -p 12054 root@127.0.0.1 "python3 - <<'PY'
import ctypes, os, time
nvml = ctypes.CDLL('libnvidia-ml.so.1')
assert nvml.nvmlInit_v2() == 0
dev = ctypes.c_void_p()
assert nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)) == 0
print('UNREL_READY', flush=True)
while not os.path.exists('/tmp/vm5_free_unrel'):
    time.sleep(0.1)
assert nvml.nvmlShutdown() == 0
print('UNREL_FREED', flush=True)
PY" </dev/null > "${STRESS_DIR}/vm5_unrel.out" 2>&1 &
VM5_UNREL_PID=$!
for _ in $(seq 1 100); do
  grep -q "UNREL_READY" "${STRESS_DIR}/vm5_unrel.out" 2>/dev/null && break
  sleep 0.2
done
grep -q "UNREL_READY" "${STRESS_DIR}/vm5_unrel.out" || { cat "${STRESS_DIR}/vm5_unrel.out"; exit 1; }
# Start Process B, let cuInit(0) finish cleanly BEFORE arming ambig_chan_alloc,
# then arm ambig_chan_alloc right before cuCtxCreate_v2 + cuMemcpyHtoD_v2 triggers the shimmed COPY0 alloc!
ssh $SSH_OPT -p 12054 root@127.0.0.1 "LD_PRELOAD=/tmp/vm5_shim.so python3 - <<'PY'
import ctypes, os, time
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
print('PROCB_READY', flush=True)
while not os.path.exists('/tmp/vm5_go'):
    time.sleep(0.1)
ctx = ctypes.c_void_p()
rc = cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
print(f'PROCB_CTX_RC={rc}', flush=True)
if rc == 0:
    dptr = ctypes.c_uint64()
    cu.cuMemAlloc_v2(ctypes.byref(dptr), 65536)
    buf = (ctypes.c_ubyte * 65536)()
    rc2 = cu.cuMemcpyHtoD_v2(dptr, buf, 65536)
    print(f'PROCB_H2D_RC={rc2}', flush=True)
PY" </dev/null > "${STRESS_DIR}/vm5_ambig.out" 2>&1 &
VM5_HOLD_PID=$!
for _ in $(seq 1 100); do
  grep -q "PROCB_READY" "${STRESS_DIR}/vm5_ambig.out" 2>/dev/null && break
  sleep 0.2
done
grep -q "PROCB_READY" "${STRESS_DIR}/vm5_ambig.out" || { cat "${STRESS_DIR}/vm5_ambig.out"; exit 1; }
echo "5 0 ambig_chan_alloc" > "${FT_DIR}/arm"
ssh $SSH_OPT -p 12054 root@127.0.0.1 "touch /tmp/vm5_go"
for _ in $(seq 1 100); do
  ssh $SSH_OPT -p 12054 root@127.0.0.1 "test -f /tmp/vm5_hit" 2>/dev/null && break
  sleep 0.2
done
ssh $SSH_OPT -p 12054 root@127.0.0.1 "test -f /tmp/vm5_hit" || { cat "${STRESS_DIR}/vm5_ambig.out"; exit 1; }
# Process B's root_B is STILL OPEN while its unresolved shadow sits in shadow_unresolved_free!
# Now release Process A's completely unrelated NVML objects & RM root client!
ssh $SSH_OPT -p 12054 root@127.0.0.1 "touch /tmp/vm5_free_unrel"
wait "$VM5_UNREL_PID"
cat "${STRESS_DIR}/vm5_unrel.out"
grep -q "UNREL_FREED" "${STRESS_DIR}/vm5_unrel.out" || {
  echo "FAIL: Process A failed to free its unrelated NVML objects/root!" >&2
  exit 1
}
cat "${FT_DIR}/status"
USC=$(ft_val unresolved_shadow_cnt)
USB=$(ft_val unresolved_shadow_bytes)
UOF=$(ft_val unrelated_obj_frees)
URF=$(ft_val unrelated_root_frees)
[ "$USC" -ge 1 ] && [ "$USB" -gt 0 ] && [ "$UOF" -ge 1 ] && [ "$URF" -ge 1 ] || {
  echo "FAIL: unrelated FREE counters or unresolved shadow mismatch (cnt=$USC bytes=$USB obj_free=$UOF root_free=$URF)!" >&2
  exit 1
}
pkill -9 -f "[q]emu-system.*iso-vm5" || true
kill -9 "$VM5_HOLD_PID" 2>/dev/null || true
wait "$VM5_HOLD_PID" 2>/dev/null || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U5}/remove"
sleep 1
PF_ESC_AMBIG=$(ft_val pf_stop_escalated)
USC_AFTER=$(ft_val unresolved_shadow_cnt)
[ "$PF_ESC_AMBIG" -eq 0 ] && [ "$USC_AFTER" -eq 0 ] || {
  echo "FAIL: tracked-root ambig_chan_alloc teardown did not isolate locally (pf_esc=$PF_ESC_AMBIG usc_after=$USC_AFTER)" >&2
  exit 1
}
run_cuda_check 12051 10 1048576
echo "PASS [Test 4d]: ambig_chan_alloc retained unresolved shadow (cnt=$USC bytes=$USB) across confirmed unrelated Object($UOF) & Root($URF) FREEs, then resolved locally via tracked root free with pf_esc=0 while sibling VM2 stayed 100% healthy!"

# Test 4e: pre_submit_cancel_alloc -> NeverSubmitted releases shadow immediately (0 unresolved, 0 PF stop!)
sleep 2
FC_BEFORE_PRE=$(ft_val fired_count)
echo "2 0 pre_submit_cancel_alloc" > "${FT_DIR}/arm"
run_cuda_check 12051 2 65536 || true
cat "${FT_DIR}/status"
FC_AFTER_PRE=$(ft_val fired_count)
USC_PRE=$(ft_val unresolved_shadow_cnt)
PF_PRE=$(ft_val pf_stop_escalated)
[ "$FC_AFTER_PRE" -gt "$FC_BEFORE_PRE" ] && [ "$USC_PRE" -eq 0 ] && [ "$PF_PRE" -eq 0 ] || {
  echo "FAIL: pre_submit_cancel_alloc did not fire or leaked unresolved shadow / escalated PF stop (fc=$FC_BEFORE_PRE->$FC_AFTER_PRE usc=$USC_PRE pf_esc=$PF_PRE)" >&2
  exit 1
}
run_cuda_check 12051 5 65536
echo "PASS [Test 4e]: pre_submit_cancel_alloc (NeverSubmitted) fired & released shadow immediately (usc=0, pf_esc=0) & next CUDA run PASS!"

echo "=== [Phase 2 PROF summary] ==="
dmesg | grep -E "PROF|isolated quarantined VM locally|scrub FAILED|withholding vm_id" | tail -n 20

echo "=================================================================="
echo "=== [Phase 3] PF-Stop Escalation (mmu_flush_fail)              ==="
echo "=================================================================="
load_mod "${KMOD_DIR}/vgpu_rs_fault_test.ko"
U1=$(create_mdev 2g)
start_lin_vm iso-vm1 12050 "$U1"
ssh $SSH_OPT -p 12050 root@127.0.0.1 "python3 - <<'PY'
import ctypes, time
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 1048576) == 0
buf = (ctypes.c_ubyte * 1048576)()
assert cu.cuMemcpyHtoD_v2(dptr, buf, 1048576) == 0
time.sleep(60)
PY" >/dev/null 2>&1 &
VM1_HOLD_PID=$!
sleep 3
echo "1 0 mmu_flush_fail" > "${FT_DIR}/arm"
pkill -9 -f "[q]emu-system.*iso-vm1" || true
kill -9 "$VM1_HOLD_PID" 2>/dev/null || true
wait "$VM1_HOLD_PID" 2>/dev/null || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U1}/remove"
sleep 1
cat "${FT_DIR}/status"
PF_ESC2=$(ft_val pf_stop_escalated)
[ "$PF_ESC2" -ge 1 ] || { echo "FAIL: mmu_flush_fail did not escalate to PF stop ($PF_ESC2)" >&2; exit 1; }
echo "PASS [Test 5a]: mmu_flush_fail escalated cleanly to confirmed PF stop (pf_esc=$PF_ESC2)"

echo "=================================================================="
echo "=== [Phase 4] Suppressed PF-Stop Confirmation & Retention      ==="
echo "=================================================================="
load_mod "${KMOD_DIR}/vgpu_rs_fault_test.ko"
U1=$(create_mdev 2g)
start_lin_vm iso-vm1 12050 "$U1"
ssh $SSH_OPT -p 12050 root@127.0.0.1 "python3 - <<'PY'
import ctypes, time
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), 1048576) == 0
buf = (ctypes.c_ubyte * 1048576)()
assert cu.cuMemcpyHtoD_v2(dptr, buf, 1048576) == 0
time.sleep(60)
PY" >/dev/null 2>&1 &
VM1_HOLD_PID=$!
sleep 3
echo "1 0 pf_stop_suppress" > "${FT_DIR}/arm"
pkill -9 -f "[q]emu-system.*iso-vm1" || true
kill -9 "$VM1_HOLD_PID" 2>/dev/null || true
wait "$VM1_HOLD_PID" 2>/dev/null || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U1}/remove"
sleep 1
cat "${FT_DIR}/status"
PF_SUP=$(ft_val pf_stop_suppressed)
Q_SH=$(ft_val quar_shadow_bytes)
D_PINS=$(ft_val discharged_vfio_pins)
REUSE4=$(ft_val last_vm_reusable)
[ "$PF_SUP" -ge 1 ] && [ "$Q_SH" -gt 0 ] && [ "$D_PINS" -gt 0 ] && [ "$REUSE4" -eq 0 ] || {
  echo "FAIL: pf_stop_suppress assertion failed (sup=$PF_SUP q_sh=$Q_SH d_pins=$D_PINS reuse=$REUSE4)" >&2
  exit 1
}
# Verify persistent quarantine owner ACTUALLY blocks rmmod!
if rmmod vgpu_rs_fault_test 2>/dev/null; then
  echo "FAIL: rmmod succeeded while persistent quarantine owner held allocations!" >&2
  exit 1
fi
echo "PASS [Test 5b]: pf_stop_suppress ran real PF stop, retained shadow=${Q_SH}B + DMA in persistent owner, discharged ${D_PINS} VFIO pins, withheld VM ID (reuse=${REUSE4}), and blocked rmmod!"

# Cleanly release test-only suppressed quarantine (guarded by VGPU_PF_STOP_CONFIRMED) and unload!
echo "release_suppressed_quarantine" > "${FT_DIR}/arm"
rmmod vgpu_rs_fault_test
dmesg | grep -E "reclaimed confirmed-stopped|teardown CLEAN|unloaded cleanly" | tail -n 10
echo "=================================================================="
echo "=== ALL PR #4 LIVE ISOLATION & FAULT-INJECTION TESTS PASSED!   ==="
echo "=================================================================="
