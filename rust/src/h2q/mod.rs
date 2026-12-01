//! H2Q-Transformer core (Hamilton-Kronecker layers, coupled two-stream block, quaternion attention) in Rust.

pub mod bench;
pub mod gemm;
pub mod hscan;
pub mod model;
pub mod ops;
pub mod parallel;
pub mod scanmix;
pub mod train;
pub mod verify;
pub mod words;
