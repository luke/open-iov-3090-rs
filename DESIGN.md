# open-iov-lab-rs Design

Clean, minimal, Verus-verified Rust vGPU for **RTX 3090 (GA102, firmware `570.144`)**, VRAM-only.

## Architecture Principle

Give each VM a contiguous, 2 MiB-aligned slice of real GA102 VRAM (`[slice_base, slice_base + size)`) and eliminate host-RAM VRAM shadowing, CPU copy emulation, pushbuffer QMD decoding, and ladder replay.

Because GA102 has no SR-IOV and no stage-2 GPU MMU, safe passthrough still requires four thin host-enforced boundaries:

1. **Host-owned VAS page-table mirror** (`vidleaf`, `sysleaf`, `mirror`): built from a single snapshot of guest tables; every VID leaf is relocated to `slice_base + guest_off` (bounds-checked), every SYS leaf maps a pinned guest page; host VA hole `[4 GiB, 4.5 GiB)` is refused.
2. **Host-owned channel control structures & privilege**: instance blocks, RAMFC, GR contexts, and fault buffers live outside guest slices; every guest-fed channel runs `USER + DENY_PHYS_CE`.
3. **Physical-mode CE mediation**: physical CE pushes (UVM PT writes / CeUtils scrub) are either steered virtual or executed on the privileged host CE lane after snapshot-parse + slice range-check + relocation.
4. **Deny-by-default GSP-RM RPC boundary**: single host GSP-RM boot (`570.144`), emulated GSP/BAR0 per VM, allow-listed RM forwarding with `(VM, generation)` handle & doorbell-token translation.

## Two Execution Flavors Behind One Trait

~85% of the stack is shared; only channel execution/submission differs behind `ChannelBackend`:

- **Flavor 1 (`ForwardBackend`)**: direct forwarded `0xc56f` / `0xc7c0` / `0xc7b5` / `PROMOTE_CTX` on GSP-RM with translated PAs/handles and doorbell token rewrite.
- **Flavor 2 (`VerbatimBackend`)**: host-built `USER + DENY_PHYS_CE` lanes copying guest GPFIFO entries 1:1 with a host semaphore retirement tail (proven on GA102 GL, provides explicit retirement fence for unpin & slice teardown).

## Crate Layout

- `core/` (`vgpu-core`): `#![no_std]`, `#![forbid(unsafe_code)]`, Verus-verified (zero `assume`/`admit`/`external_body`), panic-free.
  - Step 1: `range`, `gmmu`, `kind`, `walk`, `rpc/{control,queue,irq}`
  - Step 2: `vidleaf`, `sysleaf`, `fbheap` (trimmed VRAM-only)
  - Step 3: `mirror`, `handles`, `allowlist`, `release`, `ce_guard`
- `hw/` (`vgpu-hw`): `#![no_std]`, `#![forbid(unsafe_code)]` — GA102 `570.144` bring-up FSM (`Mmio`/`Dma`/`Clock`/`GspQueue`), GSP RPC codec + continuations, guest emulated GSP/BAR0 boot FSM, `ForwardBackend` + `VerbatimBackend`, userspace simulator, `vgsp_gtrace` v1 replay.
- `ffi/` (`vgpu-ffi`) + `staticlib/`: minimal audited `unsafe` C ABI, Kani harnesses, `panic-never` link check, C header, and thin Linux `kmod/` sketch.

## Verification Loop

Run `./scripts/verify.sh` after every step:
1. `cargo test --offline`
2. `cargo clippy --offline --all-targets -- -D warnings`
3. `verus core/src/lib.rs --crate-type=lib` (when `verus` is on `PATH` or `VERUS_BIN` is set)
4. `cargo kani` (once `ffi/` exists and `cargo-kani` is available)
5. `cargo +nightly miri test` (when nightly+miri is available)
