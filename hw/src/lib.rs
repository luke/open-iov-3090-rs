//! Hardware layer for the GA102 (`570.144`) VRAM-only vGPU.
//!
//! Strictly `#![no_std]` and `#![forbid(unsafe_code)]`. All hardware I/O runs
//! through small traits in [`traits`] so the entire bring-up FSM, GSP RPC
//! codec, guest emulator, and both execution backends (Flavor 1 RM-forwarded
//! and Flavor 2 verbatim host lanes) are testable in userspace against a
//! deterministic simulator and golden traces.
#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::doc_markdown, clippy::missing_errors_doc)]

pub mod backends;
pub mod chip;
pub mod fw;
pub mod ga102;
pub mod gb202;
pub mod gtrace;
pub mod guest_boot;
pub mod host_boot;
pub mod mdev_ce;
pub mod mdev_mmu;
pub mod mdev_rpc;
pub mod proxy;
pub mod rm_client;
pub mod rpc_codec;
pub mod traits;
pub mod wpr;
