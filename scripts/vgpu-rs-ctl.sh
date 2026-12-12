#!/usr/bin/env bash
# Operator CLI for open-iov-lab-rs (GA102 RTX 3090 & GB202 RTX 5090 VFIO-mdev vGPU).
#
# Subcommands:
#   build [--rust-only|--kmod-only]   Build vgpu_rs_rust.o_shipped and vgpu_rs.ko
#   load <bdf> [--unbind]             Reset PCI GPU, load vgpu_rs.ko, verify mdev types
#   create <bdf> <1g|2g|4g|8g> [uuid] Create an mdev instance and show Verus FbHeap slice
#   remove <uuid>                     Remove an mdev cleanly (triggers physical VRAM scrub)
#   status [bdf]                      Show module state, mdev inventory, and dmesg warnings
#   unload <bdf> [--force]            Unload vgpu_rs and verify clean WPR2_HI=0x00000000 teardown

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
KMOD_DIR="${ROOT_DIR}/kmod"
RUST_OBJ="${KMOD_DIR}/vgpu_rs_rust.o_shipped"
KO_FILE="${KMOD_DIR}/vgpu_rs.ko"
MOD_NAME="vgpu_rs"

REQUIRED_FW_GA102=(
    "nvidia/ga102/gsp/gsp-570.144.bin"
    "nvidia/ga102/gsp/bootloader-570.144.bin"
    "nvidia/ga102/gsp/booter_load-570.144.bin"
    "nvidia/ga102/gsp/booter_unload-570.144.bin"
)

REQUIRED_FW_AD102=(
    "nvidia/ad102/gsp/gsp-570.144.bin"
    "nvidia/ad102/gsp/bootloader-570.144.bin"
    "nvidia/ad102/gsp/booter_load-570.144.bin"
    "nvidia/ad102/gsp/booter_unload-570.144.bin"
)

REQUIRED_FW_TU102=(
    "nvidia/tu102/gsp/gsp-570.144.bin"
    "nvidia/tu102/gsp/bootloader-570.144.bin"
    "nvidia/tu102/gsp/booter_load-570.144.bin"
    "nvidia/tu102/gsp/booter_unload-570.144.bin"
)

REQUIRED_FW_TU116=(
    "nvidia/tu116/gsp/gsp-570.144.bin"
    "nvidia/tu116/gsp/bootloader-570.144.bin"
    "nvidia/tu116/gsp/booter_load-570.144.bin"
    "nvidia/tu116/gsp/booter_unload-570.144.bin"
)

REQUIRED_FW_GB202=(
    "nvidia/gb202/gsp/gsp-570.144.bin"
    "nvidia/gb202/gsp/bootloader-570.144.bin"
    "nvidia/gb202/gsp/fmc-570.144.bin"
)

REQUIRED_FW_GB20B=(
    "nvidia/580.178.04/gsp_ga10x.bin"
    "nvidia/580.178.04/gb20b_boot_bundle.bin"
)

info() {
    printf '[vgpu-rs-ctl] %s\n' "$*"
}

warn() {
    printf '[vgpu-rs-ctl] WARNING: %s\n' "$*" >&2
}

die() {
    printf '[vgpu-rs-ctl] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: vgpu-rs-ctl.sh <command> [args...]

Commands:
  build [--rust-only|--kmod-only]
      Build vgpu_rs_rust.o_shipped and/or vgpu_rs.ko.
      Respects KDIR if set in the environment.

  load <bdf> [--unbind]
      Verify GPU driver binding (vfio-pci or unbound; pass --unbind to release
      another driver), perform PCI function reset, load vgpu_rs.ko with
      hazard_ack=1 boot_gsp=1, and verify mdev_supported_types appear.

  create <bdf> <1g|2g|4g|8g> [uuid]
      Create a pci-1g, pci-2g, pci-4g, or pci-8g mdev instance. Generates a UUID
      via uuidgen if omitted. Prints the created sysfsdev path and Verus FbHeap slice.

  remove <uuid>
      Remove an active mdev instance cleanly, triggering real physical WC
      PRAMIN VRAM scrubbing and readback verification.

  status [bdf]
      Show vgpu_rs module status, active mdev UUIDs/types, available instances
      (pci-1g, pci-2g, pci-4g, pci-8g), and recent vgpu_rs dmesg warnings/errors.

  unload <bdf> [--force]
      Refuse if active mdevs remain unless --force is passed (which removes
      them cleanly first), unload vgpu_rs, and verify
      "M3.1 teardown CLEAN (WPR2_HI=0x00000000" in dmesg.

Examples:
  ./scripts/vgpu-rs-ctl.sh build
  sudo ./scripts/vgpu-rs-ctl.sh load 0000:81:00.0
  sudo ./scripts/vgpu-rs-ctl.sh create 0000:81:00.0 8g
  ./scripts/vgpu-rs-ctl.sh status 0000:81:00.0
  sudo ./scripts/vgpu-rs-ctl.sh remove <uuid>
  sudo ./scripts/vgpu-rs-ctl.sh unload 0000:81:00.0
EOF
}

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        die "This command must be run as root (try sudo)."
    fi
}

to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

normalize_bdf() {
    local raw
    raw="$(to_lower "$1")"
    if [[ "${raw}" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        printf '%s\n' "${raw}"
    elif [[ "${raw}" =~ ^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]; then
        printf '0000:%s\n' "${raw}"
    else
        die "Invalid PCI BDF '${1}' (expected e.g. 0000:81:00.0 or 81:00.0)."
    fi
}

validate_uuid() {
    local u="$1"
    if [[ ! "${u}" =~ ^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]]; then
        die "Invalid UUID '${u}'."
    fi
}

is_module_loaded() {
    [[ -d "/sys/module/${MOD_NAME}" ]]
}

detect_loaded_bdf() {
    local param_file="/sys/module/${MOD_NAME}/parameters/bdf"
    if [[ -r "${param_file}" ]]; then
        local val
        val="$(tr -d '\n\r ' < "${param_file}")"
        if [[ -n "${val}" ]]; then
            normalize_bdf "${val}"
            return 0
        fi
    fi
    return 1
}

dmesg_line_count() {
    if dmesg >/dev/null 2>&1; then
        dmesg | tail -n 1 || true
    fi
}

dmesg_since_line() {
    local mark="$1"
    if dmesg >/dev/null 2>&1; then
        if [[ -z "${mark}" ]]; then
            dmesg
        else
            dmesg | awk -v m="${mark}" '{lines[NR]=$0; if ($0==m) last=NR} END {start=(last ? last+1 : (NR>80 ? NR-79 : 1)); for (i=start; i<=NR; i++) print lines[i]}'
        fi
    fi
}

check_firmware_files() {
    local bdf="$1"
    local pci_dev="/sys/bus/pci/devices/${bdf}"
    local vendor="" device="" chip="GA10x" fw_ver="570.144"
    local fw_list=("${REQUIRED_FW_GA102[@]}")
    if [[ -r "${pci_dev}/vendor" && -r "${pci_dev}/device" ]]; then
        vendor="$(to_lower "$(tr -d '\n\r ' < "${pci_dev}/vendor")")"
        device="$(to_lower "$(tr -d '\n\r ' < "${pci_dev}/device")")"
    fi
    if [[ -n "${vendor}" && "${vendor}" != "0x10de" ]]; then
        die "Unsupported non-NVIDIA PCI device ${bdf} (${vendor}:${device})."
    fi
    case "${device}" in
        0x2e12)
            chip="GB20B"
            fw_ver="580.178.04"
            fw_list=("${REQUIRED_FW_GB20B[@]}")
            ;;
        0x2b*|0x2c*|0x2f*)
            chip="GB20x"
            fw_ver="570.144"
            fw_list=("${REQUIRED_FW_GB202[@]}")
            ;;
        0x26*|0x27*|0x28*)
            chip="AD10x"
            fw_ver="570.144"
            fw_list=("${REQUIRED_FW_AD102[@]}")
            ;;
        0x1e*|0x1f0*|0x1f1*|0x1f3*|0x1f4*|0x1f5*|0x1f7*)
            chip="TU10x"
            fw_ver="570.144"
            fw_list=("${REQUIRED_FW_TU102[@]}")
            ;;
        0x1f8*|0x1f9*|0x1fa*|0x1fb*|0x1fd*|0x1ff*|0x21*)
            chip="TU11x"
            fw_ver="570.144"
            fw_list=("${REQUIRED_FW_TU116[@]}")
            ;;
        0x22*|0x24*|0x25*|"")
            chip="GA10x"
            fw_ver="570.144"
            fw_list=("${REQUIRED_FW_GA102[@]}")
            ;;
        *)
            # Let the kernel's verified vgpu_chip_detect_v1 be the authoritative
            # fail-closed gate for any other NVIDIA device ID.
            return 0
            ;;
    esac

    local missing=()
    local fw
    for fw in "${fw_list[@]}"; do
        if [[ ! -f "/lib/firmware/${fw}" && ! -f "/lib/firmware/${fw}.zst" && ! -f "/lib/firmware/${fw}.xz" ]]; then
            missing+=("/lib/firmware/${fw}")
        fi
    done
    if [[ "${#missing[@]}" -gt 0 ]]; then
        die "Missing ${chip} ${fw_ver} GSP firmware file(s): ${missing[*]}"
    fi
}

list_mdevs_for_bdf() {
    local bdf="$1"
    local types_dir="/sys/bus/pci/devices/${bdf}/mdev_supported_types"
    local found=()
    if [[ -d "${types_dir}" ]]; then
        local dev
        shopt -s nullglob
        for dev in "${types_dir}"/*/devices/*; do
            if [[ -e "${dev}" ]]; then
                found+=("$(basename "${dev}")")
            fi
        done
        shopt -u nullglob
    fi
    if [[ "${#found[@]}" -gt 0 ]]; then
        printf '%s\n' "${found[@]}" | sort -u
    fi
}

list_vgpu_rs_mdevs() {
    local drv_dir="/sys/bus/mdev/drivers/vgpu_rs_mdev"
    local found=()
    if [[ -d "${drv_dir}" ]]; then
        local entry base
        shopt -s nullglob
        for entry in "${drv_dir}"/*; do
            base="$(basename "${entry}")"
            if [[ "${base}" =~ ^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]]; then
                found+=("${base}")
            fi
        done
        shopt -u nullglob
    fi
    if [[ "${#found[@]}" -gt 0 ]]; then
        printf '%s\n' "${found[@]}" | sort -u
    fi
}

cmd_build() {
    local mode="all"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --rust-only)
                [[ "${mode}" == "all" ]] || die "Cannot combine --rust-only and --kmod-only."
                mode="rust"
                ;;
            --kmod-only)
                [[ "${mode}" == "all" ]] || die "Cannot combine --rust-only and --kmod-only."
                mode="kmod"
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown build option '$1'."
                ;;
        esac
        shift
    done

    local make_args=(-C "${KMOD_DIR}")
    if [[ -n "${KDIR:-}" ]]; then
        make_args+=("KDIR=${KDIR}")
    fi

    if [[ "${mode}" == "all" || "${mode}" == "rust" ]]; then
        info "Building verified Rust kernel static object (${RUST_OBJ})..."
        make "${make_args[@]}" rust-obj
        [[ -f "${RUST_OBJ}" ]] || die "Build succeeded but ${RUST_OBJ} is missing."
        info "Built ${RUST_OBJ}"
    fi

    if [[ "${mode}" == "all" || "${mode}" == "kmod" ]]; then
        [[ -f "${RUST_OBJ}" ]] || die "${RUST_OBJ} not found; run 'build' or 'build --rust-only' first."
        info "Building Linux kernel module (${KO_FILE})..."
        make "${make_args[@]}" modules
        [[ -f "${KO_FILE}" ]] || die "Build succeeded but ${KO_FILE} is missing."
        info "Built ${KO_FILE}"
    fi
}

cmd_load() {
    require_root
    local raw_bdf=""
    local do_unbind=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --unbind)
                do_unbind=1
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            -*)
                die "Unknown load option '$1'."
                ;;
            *)
                if [[ -z "${raw_bdf}" ]]; then
                    raw_bdf="$1"
                else
                    die "Unexpected extra argument '$1' to load."
                fi
                ;;
        esac
        shift
    done

    [[ -n "${raw_bdf}" ]] || die "Usage: vgpu-rs-ctl.sh load <bdf> [--unbind]"
    local bdf
    bdf="$(normalize_bdf "${raw_bdf}")"
    local pci_dev="/sys/bus/pci/devices/${bdf}"
    [[ -d "${pci_dev}" ]] || die "PCI device ${pci_dev} does not exist."

    if is_module_loaded; then
        die "Module ${MOD_NAME} is already loaded. Run 'unload' first."
    fi

    # Validate supported PCI ID and required firmware BEFORE detaching any driver.
    check_firmware_files "${bdf}"

    # Check current PCI driver binding before resetting the GPU.
    if [[ -L "${pci_dev}/driver" ]]; then
        local drv
        drv="$(basename "$(readlink -f "${pci_dev}/driver")")"
        if [[ "${drv}" == "vfio-pci" ]]; then
            info "PCI device ${bdf} is bound to vfio-pci (safe for vgpu_rs takeover)."
        elif [[ "${do_unbind}" -eq 1 ]]; then
            warn "Unbinding ${bdf} from driver '${drv}' as requested by --unbind..."
            echo "${bdf}" > "${pci_dev}/driver/unbind"
        else
            die "PCI device ${bdf} is bound to '${drv}' (expected vfio-pci or unbound). Unbind it first or pass --unbind."
        fi
    else
        info "PCI device ${bdf} is unbound (ready for vgpu_rs)."
    fi

    # Ensure VFIO / mdev core modules are available if built as modules.
    modprobe mdev 2>/dev/null || true
    modprobe vfio_iommu_type1 2>/dev/null || true

    # Perform PCI function reset so GPU enters a clean pre-WPR2 state.
    # GB20x FSP secure boot can take ~3-4 s after PCI reset before BAR0 unlocks.
    if [[ -w "${pci_dev}/reset" ]]; then
        local reset_wait=2
        if [[ -r "${pci_dev}/device" ]]; then
            case "$(to_lower "$(tr -d '\n\r ' < "${pci_dev}/device")")" in
                0x2b*|0x2c*|0x2f*) reset_wait=4 ;;
            esac
        fi
        info "Performing PCI function reset on ${bdf}..."
        echo 1 > "${pci_dev}/reset"
        sleep "${reset_wait}"
    else
        warn "${pci_dev}/reset is not writable; proceeding without explicit sysfs PCI reset."
    fi

    local mark
    mark="$(dmesg_line_count)"

    if [[ -f "${KO_FILE}" ]]; then
        info "Loading ${KO_FILE} (bdf=${bdf} hazard_ack=1 boot_gsp=1)..."
        insmod "${KO_FILE}" "bdf=${bdf}" hazard_ack=1 boot_gsp=1
    else
        info "Loading installed module ${MOD_NAME} via modprobe (bdf=${bdf} hazard_ack=1 boot_gsp=1)..."
        modprobe "${MOD_NAME}" "bdf=${bdf}" hazard_ack=1 boot_gsp=1
    fi

    # Verify mdev_supported_types appear.
    local types_dir="${pci_dev}/mdev_supported_types"
    local waited=0
    while [[ ! -d "${types_dir}" && "${waited}" -lt 20 ]]; do
        sleep 0.25
        waited=$((waited + 1))
    done

    if [[ ! -d "${types_dir}" ]]; then
        dmesg_since_line "${mark}" | grep -E 'vgpu_rs' | tail -n 20 >&2 || true
        die "Module loaded, but ${types_dir} did not appear."
    fi

    local missing_types=()
    local t
    for t in pci-1g pci-2g pci-4g pci-8g; do
        if [[ ! -d "${types_dir}/${t}" ]]; then
            missing_types+=("${t}")
        fi
    done
    if [[ "${#missing_types[@]}" -gt 0 ]]; then
        die "Missing expected mdev type(s) under ${types_dir}: ${missing_types[*]}"
    fi

    info "Loaded ${MOD_NAME} on ${bdf}; available mdev types:"
    for t in pci-1g pci-2g pci-4g pci-8g; do
        local avail desc
        avail="$(cat "${types_dir}/${t}/available_instances" 2>/dev/null || printf '?')"
        desc="$(tr '\n' ' ' < "${types_dir}/${t}/description" 2>/dev/null || true)"
        printf '  %-8s available=%s  %s\n' "${t}" "${avail}" "${desc}"
    done
}

cmd_create() {
    require_root
    [[ $# -ge 2 && $# -le 3 ]] || die "Usage: vgpu-rs-ctl.sh create <bdf> <1g|2g|4g|8g> [uuid]"

    local bdf profile mtype uuid
    bdf="$(normalize_bdf "$1")"
    profile="$2"
    case "${profile}" in
        1g|pci-1g) mtype="pci-1g" ;;
        2g|pci-2g) mtype="pci-2g" ;;
        4g|pci-4g) mtype="pci-4g" ;;
        8g|pci-8g) mtype="pci-8g" ;;
        *) die "Invalid profile '${profile}' (expected 1g, 2g, 4g, or 8g)." ;;
    esac

    if [[ $# -eq 3 ]]; then
        uuid="$3"
    else
        if command -v uuidgen >/dev/null 2>&1; then
            uuid="$(uuidgen)"
        elif [[ -r /proc/sys/kernel/random/uuid ]]; then
            uuid="$(cat /proc/sys/kernel/random/uuid)"
        else
            die "uuidgen not found and /proc/sys/kernel/random/uuid unreadable; supply [uuid] explicitly."
        fi
    fi
    uuid="$(to_lower "${uuid}")"
    validate_uuid "${uuid}"

    local type_dir="/sys/bus/pci/devices/${bdf}/mdev_supported_types/${mtype}"
    [[ -w "${type_dir}/create" ]] || die "mdev type ${type_dir} is not available (is vgpu_rs loaded on ${bdf}?)."

    local avail
    avail="$(cat "${type_dir}/available_instances")"
    if [[ "${avail}" -le 0 ]]; then
        die "No available instances left for ${mtype} on ${bdf} (available_instances=${avail})."
    fi

    local mdev_path="/sys/bus/mdev/devices/${uuid}"
    [[ ! -e "${mdev_path}" ]] || die "mdev ${uuid} already exists at ${mdev_path}."

    local mark
    mark="$(dmesg_line_count)"

    info "Creating ${mtype} mdev ${uuid} on ${bdf}..."
    echo "${uuid}" > "${type_dir}/create"

    [[ -e "${mdev_path}" ]] || die "mdev creation did not produce ${mdev_path}."

    printf 'sysfsdev=%s\n' "${mdev_path}"
    printf 'uuid=%s\n' "${uuid}"
    printf 'type=%s\n' "${mtype}"

    local slice_line
    slice_line="$(dmesg_since_line "${mark}" | grep -E "created mdev ${uuid}|real VRAM slice=" | tail -n 1 || true)"
    if [[ -n "${slice_line}" ]]; then
        printf 'fbheap=%s\n' "${slice_line}"
    else
        warn "Created ${mdev_path}, but could not read Verus FbHeap slice line from dmesg."
    fi
}

cmd_remove() {
    require_root
    [[ $# -eq 1 ]] || die "Usage: vgpu-rs-ctl.sh remove <uuid>"

    local uuid
    uuid="$(to_lower "$1")"
    validate_uuid "${uuid}"

    local mdev_path="/sys/bus/mdev/devices/${uuid}"
    [[ -w "${mdev_path}/remove" ]] || die "mdev ${uuid} not found at ${mdev_path}."

    local mark
    mark="$(dmesg_line_count)"

    info "Removing mdev ${uuid} (triggers physical WC VRAM scrub + readback verify)..."
    echo 1 > "${mdev_path}/remove"

    if [[ -e "${mdev_path}" ]]; then
        die "mdev ${uuid} still exists after remove."
    fi

    local scrub_lines
    scrub_lines="$(dmesg_since_line "${mark}" | grep -E "physically scrubbed|physical VRAM scrub|removed mdev ${uuid}" || true)"
    if [[ -n "${scrub_lines}" ]]; then
        printf '%s\n' "${scrub_lines}"
    fi
    info "Removed mdev ${uuid}."
}

cmd_status() {
    local bdf=""
    if [[ $# -ge 1 ]]; then
        bdf="$(normalize_bdf "$1")"
    elif is_module_loaded; then
        bdf="$(detect_loaded_bdf || true)"
    fi

    printf '=== vgpu_rs Module ===\n'
    if is_module_loaded; then
        local refcnt p_bdf p_gsp p_ack
        refcnt="$(cat "/sys/module/${MOD_NAME}/refcnt" 2>/dev/null || printf '?')"
        p_bdf="$(cat "/sys/module/${MOD_NAME}/parameters/bdf" 2>/dev/null || printf '?')"
        p_gsp="$(cat "/sys/module/${MOD_NAME}/parameters/boot_gsp" 2>/dev/null || printf '?')"
        p_ack="$(cat "/sys/module/${MOD_NAME}/parameters/hazard_ack" 2>/dev/null || printf '?')"
        printf 'state=loaded refcnt=%s bdf=%s boot_gsp=%s hazard_ack=%s\n' \
            "${refcnt}" "${p_bdf}" "${p_gsp}" "${p_ack}"
    else
        printf 'state=not_loaded\n'
    fi

    printf '\n=== Supported mdev Types ===\n'
    if [[ -n "${bdf}" && -d "/sys/bus/pci/devices/${bdf}/mdev_supported_types" ]]; then
        local types_dir="/sys/bus/pci/devices/${bdf}/mdev_supported_types"
        local t
        for t in pci-1g pci-2g pci-4g pci-8g; do
            if [[ -d "${types_dir}/${t}" ]]; then
                local avail desc
                avail="$(cat "${types_dir}/${t}/available_instances" 2>/dev/null || printf '?')"
                desc="$(tr '\n' ' ' < "${types_dir}/${t}/description" 2>/dev/null || true)"
                printf '%-8s parent=%s available=%s  %s\n' "${t}" "${bdf}" "${avail}" "${desc}"
            fi
        done
    else
        printf '(none — vgpu_rs not loaded or BDF not specified)\n'
    fi

    printf '\n=== Active mdevs ===\n'
    local mdevs=()
    local u
    if [[ -n "${bdf}" ]]; then
        while IFS= read -r u; do
            [[ -n "${u}" ]] && mdevs+=("${u}")
        done < <(list_mdevs_for_bdf "${bdf}")
    else
        while IFS= read -r u; do
            [[ -n "${u}" ]] && mdevs+=("${u}")
        done < <(list_vgpu_rs_mdevs)
    fi

    if [[ "${#mdevs[@]}" -eq 0 ]]; then
        printf '(none)\n'
    else
        for u in "${mdevs[@]}"; do
            local mpath="/sys/bus/mdev/devices/${u}"
            local mtype="unknown"
            local parent="unknown"
            if [[ -L "${mpath}/mdev_type" ]]; then
                mtype="$(basename "$(readlink -f "${mpath}/mdev_type")")"
            fi
            if [[ -e "${mpath}" ]]; then
                parent="$(basename "$(dirname "$(readlink -f "${mpath}")")")"
            fi
            printf '%s  type=%-8s  parent=%s  sysfsdev=%s\n' "${u}" "${mtype}" "${parent}" "${mpath}"
        done
    fi

    printf '\n=== Recent vgpu_rs dmesg Warnings / Errors ===\n'
    if dmesg >/dev/null 2>&1; then
        local errs
        errs="$(dmesg | grep -iE 'vgpu_rs.*(fail|err|warn|quarantine|fault|xid|reject|denied|leaking)' | tail -n 20 || true)"
        if [[ -n "${errs}" ]]; then
            printf '%s\n' "${errs}"
        else
            printf '(none)\n'
        fi
    else
        printf '(dmesg unreadable without root privileges)\n'
    fi
}

cmd_unload() {
    require_root
    local raw_bdf=""
    local force=0

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --force)
                force=1
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            -*)
                die "Unknown unload option '$1'."
                ;;
            *)
                if [[ -z "${raw_bdf}" ]]; then
                    raw_bdf="$1"
                else
                    die "Unexpected extra argument '$1' to unload."
                fi
                ;;
        esac
        shift
    done

    local bdf=""
    if [[ -n "${raw_bdf}" ]]; then
        bdf="$(normalize_bdf "${raw_bdf}")"
    else
        bdf="$(detect_loaded_bdf || true)"
    fi
    [[ -n "${bdf}" ]] || die "Usage: vgpu-rs-ctl.sh unload <bdf> [--force]"

    if ! is_module_loaded; then
        die "Module ${MOD_NAME} is not loaded."
    fi

    # Collect active mdevs on this BDF and any registered under vgpu_rs_mdev.
    local active=()
    local u
    while IFS= read -r u; do
        [[ -n "${u}" ]] && active+=("${u}")
    done < <({ list_mdevs_for_bdf "${bdf}"; list_vgpu_rs_mdevs; } | sort -u)

    if [[ "${#active[@]}" -gt 0 ]]; then
        if [[ "${force}" -ne 1 ]]; then
            printf '[vgpu-rs-ctl] Active mdev(s) still present:\n' >&2
            printf '  %s\n' "${active[@]}" >&2
            die "Refusing to unload ${MOD_NAME} while mdevs are active. Remove them first or pass --force."
        fi
        warn "--force specified: removing ${#active[@]} active mdev(s) before unload..."
        for u in "${active[@]}"; do
            cmd_remove "${u}"
        done
    fi

    local mark
    mark="$(dmesg_line_count)"

    info "Unloading ${MOD_NAME}..."
    rmmod "${MOD_NAME}"

    local teardown_ok teardown_fail
    teardown_ok="$(dmesg_since_line "${mark}" | grep -E 'M3\.1 (GB202 )?teardown CLEAN \(WPR2_HI=0x00000000' | tail -n 1 || true)"
    teardown_fail="$(dmesg_since_line "${mark}" | grep -E 'M3\.1 (GB202 )?teardown FAILED' | tail -n 1 || true)"

    if [[ -n "${teardown_ok}" ]]; then
        info "Verified clean GSP-RM teardown:"
        printf '  %s\n' "${teardown_ok}"
    elif [[ -n "${teardown_fail}" ]]; then
        printf '  %s\n' "${teardown_fail}" >&2
        die "GSP-RM teardown FAILED; check dmesg and reset/reboot host before reloading."
    else
        die "Module unloaded, but expected 'M3.1 teardown CLEAN (WPR2_HI=0x00000000)' was NOT found in dmesg."
    fi
}

main() {
    if [[ $# -lt 1 ]]; then
        usage
        exit 1
    fi

    local cmd="$1"
    shift

    case "${cmd}" in
        build)  cmd_build "$@" ;;
        load)   cmd_load "$@" ;;
        create) cmd_create "$@" ;;
        remove) cmd_remove "$@" ;;
        status) cmd_status "$@" ;;
        unload) cmd_unload "$@" ;;
        -h|--help|help) usage ;;
        *) die "Unknown command '${cmd}'. Run '$0 --help' for usage." ;;
    esac
}

main "$@"
