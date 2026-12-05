//! Guest message parsing: the sizes, indices and counts that a guest (or the
//! VFIO fd holder) puts in a message and the host then uses to size a
//! buffer, index an array or bound a loop.
//!
//! Provenance: copied from `open-iov-lab/rust-core/vgsp-core/src/rpc.rs`
//! (commit `0eb349c`).
//!
//! * [`control`]: `GSP_RM_CONTROL` `paramsSize` (security patches 0001, 0007).
//! * [`queue`]: the GSP-RM command-queue walk (patch 0002).
//! * [`irq`]: the `VFIO_DEVICE_SET_IRQS` range guard (patch 0005).
//!
//! Lean models of the same code: `lean/OpenIov/RpcControl.lean`,
//! `Queue.lean`, `Irq.lean`. Each Lean theorem named in a doc comment below
//! is restated here as a Verus `ensures` or `proof fn`.

pub mod control;
pub mod irq;
pub mod queue;
