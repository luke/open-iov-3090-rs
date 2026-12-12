//! Hardware layer for the GA102 (`570.144`) VRAM-only vGPU.
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`. All hardware I/O runs
//! through small traits in [`traits`] so the bring-up FSM, GSP RPC codec,
//! GMMU mirroring, CE pushbuffer sanitizer, and guest emulator are testable in
//! userspace against a deterministic simulator.
#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::doc_markdown, clippy::missing_errors_doc)]

pub mod chip;
pub mod fw;
pub mod ga102;
pub mod gb10;
pub mod gb202;
pub mod guest_boot;
pub mod host_boot;
pub mod mdev_ce;
pub mod mdev_mmu;
pub mod mdev_rpc;
pub mod rm_client;
pub mod rpc_codec;
pub mod traits;
pub mod tu102;
pub mod wpr;
