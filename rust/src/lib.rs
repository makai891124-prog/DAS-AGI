//! HyperWorld in Rust: hypercomplex algebra, quaternion scans, the exact group / tracking / qubit toolkit,
//! and a CPU trainer for the word-problem experiments of DAS-AGI.

// The kernels index several parallel buffers with one loop variable (and mirror the torch/CUDA signatures), which
// iterator rewrites make harder to compare against the reference implementations.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod bench;
pub mod capi;
pub mod group;
pub mod h2q;
pub mod hc;
pub mod model;
pub mod qubit;
pub mod real;
pub mod rng;
pub mod scan;
pub mod train;
pub mod verify;
pub mod word;
