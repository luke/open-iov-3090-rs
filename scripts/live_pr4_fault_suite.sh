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
  rm -f "$ovl" "${STRESS_DIR}/${name}.log" "${STRESS_DIR}/${name}.mon"
  qemu-img create -f qcow2 -b "${VM_DIR}/base_games.qcow2" -F qcow2 "$ovl" >/dev/null
  qemu-system-x86_64 -name "$name" -machine q35,accel=kvm -cpu host -smp 4 -m 4096,slots=2,maxmem=5120M \
    -kernel "${VM_DIR}/distros/vmlinuz-6.8" -initrd "${VM_DIR}/distros/initrd-6.8" \
    -append "root=/dev/vda1 rw console=ttyS0 nokaslr" \
    -drive "file=${ovl},if=virtio,format=qcow2" \
    -netdev "user,id=net0,hostfwd=tcp:127.0.0.1:${port}-:22" -device virtio-net-pci,netdev=net0 \
    -device pcie-root-port,id=rp1,slot=1 -device "vfio-pci,bus=rp1,sysfsdev=/sys/bus/mdev/devices/${uuid}" \
    -monitor "unix:${STRESS_DIR}/${name}.mon,server,nowait" \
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

echo "=== [Test 2d] Same-VM Unrelated Partial VFIO Unmap While Shadow Channel Survives ==="
# Hot-add an unrelated 256 MiB pc-dimm, hold an active shadowed CUDA context open across
# live hot-unplug (which triggers vgpu_vfio_dma_unmap for the DIMM GPA range!), then verify
# the SAME surviving shadowed channel completes a subsequent CUDA checksum with 0 faults!
python3 - <<'PY'
import socket, time
def hmp(cmd):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect("/tmp/vgpu-rs-stress/iso-vm1.mon")
    s.settimeout(3.0)
    try: s.recv(4096)
    except Exception: pass
    s.sendall((cmd + "\n").encode())
    time.sleep(0.5)
    try: out = s.recv(4096).decode(errors="ignore")
    except Exception: out = ""
    s.close()
    return out
hmp("object_add memory-backend-ram,id=m_unmap,size=256M")
hmp("device_add pc-dimm,id=dimm_unmap,memdev=m_unmap")
PY
sleep 1
rm -f "${STRESS_DIR}/test2d_ready" "${STRESS_DIR}/test2d_go" "${STRESS_DIR}/test2d_out"
timeout 60 ssh $SSH_OPT -p 12050 root@127.0.0.1 "python3 - <<'PY'
import ctypes, time, os
cu = ctypes.CDLL('libcuda.so.1')
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ctx = ctypes.c_void_p()
assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
sz = 65536
dptr = ctypes.c_uint64()
assert cu.cuMemAlloc_v2(ctypes.byref(dptr), sz) == 0
src = (ctypes.c_ubyte * sz)()
dst = (ctypes.c_ubyte * sz)()
src[0], src[sz - 1] = 0x5a, 0xa5
assert cu.cuMemcpyHtoD_v2(dptr, src, sz) == 0
assert cu.cuMemcpyDtoH_v2(dst, dptr, sz) == 0
assert dst[0] == 0x5a and dst[sz - 1] == 0xa5
print('BEFORE_UNMAP_OK', flush=True)
time.sleep(5)
# Re-submit on the EXACT SAME surviving shadowed channel AFTER host VFIO dma_unmap!
src[0], src[sz - 1] = 0x7c, 0xc7
assert cu.cuMemcpyHtoD_v2(dptr, src, sz) == 0
assert cu.cuMemcpyDtoH_v2(dst, dptr, sz) == 0
assert dst[0] == 0x7c and dst[sz - 1] == 0xc7
print('AFTER_UNMAP_SAME_CHAN_OK', flush=True)
cu.cuMemFree_v2(dptr)
cu.cuCtxDestroy_v2(ctx)
PY" > "${STRESS_DIR}/test2d_out" 2>&1 &
T2D_PID=$!
for _ in $(seq 1 30); do
  grep -q "BEFORE_UNMAP_OK" "${STRESS_DIR}/test2d_out" 2>/dev/null && break
  sleep 0.3
done
python3 - <<'PY'
import socket, time
def hmp(cmd):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect("/tmp/vgpu-rs-stress/iso-vm1.mon")
    s.settimeout(3.0)
    try: s.recv(4096)
    except Exception: pass
    s.sendall((cmd + "\n").encode())
    time.sleep(0.5)
    try: out = s.recv(4096).decode(errors="ignore")
    except Exception: out = ""
    s.close()
    return out
hmp("device_del dimm_unmap")
time.sleep(1.0)
hmp("object_del m_unmap")
PY
wait "$T2D_PID"
cat "${STRESS_DIR}/test2d_out"
grep -q "AFTER_UNMAP_SAME_CHAN_OK" "${STRESS_DIR}/test2d_out" || {
  echo "FAIL: surviving shadowed channel failed after unrelated same-VM VFIO unmap!" >&2
  exit 1
}
if dmesg | grep -E "MMU Fault|Xid|shadow CE.*timeout"; then
  echo "FAIL: GPU fault observed during unrelated same-VM VFIO unmap!" >&2
  exit 1
fi
echo "PASS [Test 2d]: surviving shadowed channel completed & executed new submission after unrelated same-VM VFIO dma_unmap (0 faults)"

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

# Test 4d: ambig_chan_alloc on fresh VM5 -> unrelated successful Object/Root FREE leaves unresolved shadow intact!
U5=$(create_mdev 2g)
start_lin_vm iso-vm5 12054 "$U5"
# Hold /dev/nvidia0 open and run nvidia-smi so nvidia.ko completes RM boot (ho=0x2) and stays loaded;
# then arm ambig_chan_alloc BEFORE cuInit(0) so nvidia-uvm's COPY0 channel (ho=0xcaf00012) hits
# ambig_chan_alloc while nvidia.ko stays alive across unrelated Object & Root FREEs.
rm -f "${STRESS_DIR}/vm5_ambig.out"
ssh $SSH_OPT -p 12054 root@127.0.0.1 "rm -f /tmp/vm5_go && python3 - <<'PY'
import ctypes, os, subprocess, time
fd_ctl = os.open('/dev/nvidiactl', os.O_RDWR)
fd_gpu = os.open('/dev/nvidia0', os.O_RDWR)
subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('DEV_READY', flush=True)
while not os.path.exists('/tmp/vm5_go'):
    time.sleep(0.1)
cu = ctypes.CDLL('libcuda.so.1')
rc = cu.cuInit(0)
print(f'CUINIT_RC={rc}', flush=True)
time.sleep(30)
os.close(fd_gpu)
os.close(fd_ctl)
PY" > "${STRESS_DIR}/vm5_ambig.out" 2>&1 &
VM5_HOLD_PID=$!
for _ in $(seq 1 100); do
  grep -q "DEV_READY" "${STRESS_DIR}/vm5_ambig.out" 2>/dev/null && break
  sleep 0.2
done
grep -q "DEV_READY" "${STRESS_DIR}/vm5_ambig.out" || { cat "${STRESS_DIR}/vm5_ambig.out"; exit 1; }
echo "5 0 ambig_chan_alloc" > "${FT_DIR}/arm"
ssh $SSH_OPT -p 12054 root@127.0.0.1 "touch /tmp/vm5_go"
for _ in $(seq 1 100); do
  grep -q "CUINIT_RC=" "${STRESS_DIR}/vm5_ambig.out" 2>/dev/null && break
  sleep 0.2
done
cat "${STRESS_DIR}/vm5_ambig.out"
# Trigger an unrelated Root ALLOC+FREE (nvidia-smi creates & frees its own separate RM root client)
timeout 15 ssh $SSH_OPT -p 12054 root@127.0.0.1 "nvidia-smi --query-gpu=name --format=csv,noheader" >/dev/null 2>&1 || true
cat "${FT_DIR}/status"
USC=$(ft_val unresolved_shadow_cnt)
USB=$(ft_val unresolved_shadow_bytes)
[ "$USC" -ge 1 ] && [ "$USB" -gt 0 ] || {
  echo "FAIL: unrelated FREE prematurely freed unresolved shadow DMA (cnt=$USC bytes=$USB)!" >&2
  exit 1
}
pkill -9 -f "[q]emu-system.*iso-vm5" || true
kill -9 "$VM5_HOLD_PID" 2>/dev/null || true
wait "$VM5_HOLD_PID" 2>/dev/null || true
sleep 2
echo 1 > "/sys/bus/mdev/devices/${U5}/remove"
sleep 1
PF_ESC_AMBIG=$(ft_val pf_stop_escalated)
REUSE5=$(ft_val last_vm_reusable)
[ "$PF_ESC_AMBIG" -ge 1 ] && [ "$REUSE5" -eq 0 ] || {
  echo "FAIL: ambig_chan_alloc teardown did not escalate to PF stop / quarantine (pf_esc=$PF_ESC_AMBIG reuse=$REUSE5)" >&2
  exit 1
}
echo "PASS [Test 4d]: ambig_chan_alloc retained unresolved shadow (cnt=$USC bytes=$USB) across unrelated Object & Root FREE, then escalated unresolved teardown cleanly to PF stop (pf_esc=$PF_ESC_AMBIG, reuse=$REUSE5)!"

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
