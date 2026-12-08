//! Verus-verified isolation core for the GA102 (`570.144`) VRAM-only vGPU.
//!
//! All security-critical guest-input parsing, address translation, slice
//! isolation, mirror diffing, ownership tracking, and teardown ordering live
//! in this crate:
//!
//! * `#![no_std]`
//! * `#![forbid(unsafe_code)]`
//! * Panic-free (checked by Verus + `overflow-checks = true` + `panic-never` link)
//! * Zero `assume` / `admit` / `external_body`
//!
//! Under plain `rustc`, `verus!` erases ghost/spec items and compiles the
//! verified executable code directly.
#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]
#![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::must_use_candidate)]
// Verus blocks avoid `let-else`, `?`, and `Option::unwrap_or_default` so
// ghost-erased functions stay directly verifiable by `verus`.
#![allow(
    clippy::manual_let_else,
    clippy::manual_unwrap_or,
    clippy::manual_unwrap_or_default,
    clippy::match_like_matches_macro,
    clippy::question_mark,
    clippy::semicolon_if_nothing_returned,
    clippy::single_match_else
)]

const _: () = assert!(usize::BITS == 64, "vgpu-core requires a 64-bit target");

#[allow(unused_braces, missing_docs)]
mod globals {
    use vstd::prelude::*;
    verus! {
    global size_of usize == 8;
    }
}

pub mod allowlist;
pub mod arch;
pub mod bar1_rebar;
pub mod ce_guard;
pub mod ce_precopy;
pub mod ce_shadow;
pub mod fbheap;
pub mod gmmu;
pub mod gmmu_v3;
pub mod gmmu_ga102;
pub mod handles;
pub mod kind;
pub mod leaf;
pub mod mirror;
pub mod range;
pub mod release;
pub mod rpc;
pub mod rpc_med;
pub mod submission;
pub mod types;
pub mod walk;
