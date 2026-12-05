//! C-linkable `staticlib` artifact (`libvgpu_staticlib.a`).
//!
//! Re-exports every `vgpu_*` symbol from [`vgpu_ffi`] and supplies the
//! `#[panic_handler]` required for a standalone `#![no_std]` static archive.
//! Build with `--no-default-features --features panic-never` to enforce at
//! link time that no panic path survives optimization.
#![no_std]
#![deny(unsafe_code)]

pub use vgpu_ffi::*;

#[cfg(all(feature = "panic-handler", not(test), not(feature = "panic-never")))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    #[cfg(target_arch = "x86_64")]
    #[allow(unsafe_code)]
    // SAFETY: `ud2` traps immediately without touching memory or unwinding into C.
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nomem, nostack));
    }
    #[cfg(not(target_arch = "x86_64"))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(feature = "panic-never", not(test)))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    #[allow(unsafe_code)]
    unsafe extern "C" {
        // Deliberately undefined: linking fails if any panic path survives.
        fn vgpu_core_panic_is_reachable() -> !;
    }
    #[allow(unsafe_code)]
    // SAFETY: Unreachable if link succeeds; symbol is intentionally undefined.
    unsafe {
        vgpu_core_panic_is_reachable()
    }
}
