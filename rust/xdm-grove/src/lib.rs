//! Offline, bounded neurogenesis experiment. No model runtime or filesystem access.
#![forbid(unsafe_code)]

pub mod archive;
pub mod branches;
pub mod diagnostics;
pub mod graph;
pub mod growth;
pub mod horizon;
pub mod inquiry;
pub mod taps;
