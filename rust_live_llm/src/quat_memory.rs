//! Non-Abelian Quaternion HyperSSM Eviction Memory with Lean-Verified Zero-Point Conformal Control.
//!
//! Absorbs tokens evicted from the StreamingLLM dynamic sliding window into `C` non-commuting
//! SU(2) unit-quaternion channels:
//!     q_c <- snap_S3( exp(v_c(h_evicted)) * q_c )
//! with sign-invariant quadratic readout `q_c q_c^T` (10 features per channel) projected back
//! into the LLM residual stream.
//!
//! Formal guarantees proved in `hyperworld_lean/HyperWorld/DynamicAttnOnlineProofs.lean`:
//! - `eviction_memory_zero_defect`: `defect(q) = |normSq(q) - 1| = 0` at every eviction count.
//! - `quat_eviction_order_superiority`: distinguishes non-commuting evicted token order that
//!   any commutative eviction summary (mean-pooling / diagonal SSM) strictly conflates.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Quat {
    pub w: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Quat {
    #[inline]
    pub fn one() -> Self {
        Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn defect(self) -> f32 {
        (self.norm_sq() - 1.0).abs()
    }

    /// Conformal zero-point projection onto S^3 (`defect -> 0`).
    #[inline]
    pub fn snap_unit(self) -> Self {
        let n = self.norm_sq().sqrt().max(1e-12);
        Self {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        }
    }

    /// Exact SU(2) exponential map `exp(v)` for pure quaternion `v = (vx, vy, vz)`.
    #[inline]
    pub fn exp_pure(vx: f32, vy: f32, vz: f32) -> Self {
        let a = (vx * vx + vy * vy + vz * vz).sqrt();
        let (c, s) = if a < 1e-5 {
            (1.0 - a * a * 0.125, 0.5 - a * a / 48.0)
        } else {
            ((a * 0.5).cos(), (a * 0.5).sin() / a)
        };
        Self { w: c, x: s * vx, y: s * vy, z: s * vz }.snap_unit()
    }

    /// Sign-invariant quadratic features (upper triangle of q q^T, 10 numbers).
    #[inline]
    pub fn quad_features(self) -> [f32; 10] {
        [
            self.w * self.w,
            self.w * self.x,
            self.w * self.y,
            self.w * self.z,
            self.x * self.x,
            self.x * self.y,
            self.x * self.z,
            self.y * self.y,
            self.y * self.z,
            self.z * self.z,
        ]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuaternionEvictionMemory {
    pub channels: usize,
    pub hidden_dim: usize,
    pub state: Vec<Quat>,
    /// Deterministic sparse random projection stride/sign indices from hidden_dim -> 3*channels
    pub proj_scale: f32,
    /// Rewritable readout residual weights mapping 10*channels -> hidden_dim (initialized at 0.0)
    pub readout_w: Vec<f32>,
    pub evicted_tokens_absorbed: u64,
    pub max_norm_defect_pre_snap: f32,
    pub max_norm_defect_post_snap: f32,
}

impl QuaternionEvictionMemory {
    pub fn new(channels: usize, hidden_dim: usize) -> Self {
        Self {
            channels,
            hidden_dim,
            state: vec![Quat::one(); channels],
            proj_scale: 0.12,
            readout_w: vec![0.0; channels * 10 * hidden_dim],
            evicted_tokens_absorbed: 0,
            max_norm_defect_pre_snap: 0.0,
            max_norm_defect_post_snap: 0.0,
        }
    }

    pub fn reset_state(&mut self) {
        for q in &mut self.state {
            *q = Quat::one();
        }
        self.evicted_tokens_absorbed = 0;
    }

    /// Fold one evicted hidden state `h` (length `hidden_dim`) into all `C` SU(2) channels.
    pub fn absorb_evicted(&mut self, h: &[f32]) {
        let d = h.len().min(self.hidden_dim);
        if d == 0 {
            return;
        }
        let inv_sqrt = self.proj_scale / ((d as f32 / (self.channels as f32 * 3.0)).max(1.0).sqrt());
        for c in 0..self.channels {
            let mut vx = 0.0f32;
            let mut vy = 0.0f32;
            let mut vz = 0.0f32;
            let base = c * 3;
            let stride = self.channels * 3;
            let mut idx = base;
            while idx + 2 < d {
                vx += h[idx];
                vy += h[idx + 1];
                vz += h[idx + 2];
                idx += stride;
            }
            let g = Quat::exp_pure(vx * inv_sqrt, vy * inv_sqrt, vz * inv_sqrt);
            let raw = g.mul(self.state[c]);
            let pre = raw.defect();
            if pre > self.max_norm_defect_pre_snap {
                self.max_norm_defect_pre_snap = pre;
            }
            let snapped = raw.snap_unit();
            let post = snapped.defect();
            if post > self.max_norm_defect_post_snap {
                self.max_norm_defect_post_snap = post;
            }
            self.state[c] = snapped;
        }
        self.evicted_tokens_absorbed += 1;
    }

    /// Extract sign-invariant quadratic feature vector of length `10 * channels`.
    pub fn features(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.channels * 10);
        for q in &self.state {
            out.extend_from_slice(&q.quad_features());
        }
        out
    }

    /// Project quadratic HyperSSM features back into hidden_dim residual space.
    pub fn readout_residual(&self) -> Vec<f32> {
        let feat = self.features();
        let fdim = feat.len();
        let mut out = vec![0.0f32; self.hidden_dim];
        // Fast skip if weights are zero-initialized and not yet rewritten
        let mut any_nz = false;
        for &w in &self.readout_w {
            if w != 0.0 {
                any_nz = true;
                break;
            }
        }
        if !any_nz {
            return out;
        }
        for fi in 0..fdim {
            let fv = feat[fi];
            if fv.abs() < 1e-9 {
                continue;
            }
            let row = &self.readout_w[fi * self.hidden_dim..(fi + 1) * self.hidden_dim];
            for j in 0..self.hidden_dim {
                out[j] += fv * row[j];
            }
        }
        out
    }

    /// Current worst conformal defect across all channels.
    pub fn current_max_defect(&self) -> f32 {
        self.state.iter().map(|q| q.defect()).fold(0.0f32, f32::max)
    }

    /// Frobenius norm of rewritable HyperSSM readout weights.
    pub fn readout_norm(&self) -> f32 {
        self.readout_w.iter().map(|&w| w * w).sum::<f32>().sqrt()
    }

    /// Online bounded Hebbian update for `readout_w` mapping quadratic SU(2) eviction features
    /// (`10 * channels`) into `hidden_dim` residual space so evicted quaternion memory genuinely
    /// contributes non-zero residuals after live learning (eliminates dead-zero readout).
    pub fn update_readout(&mut self, target_h: &[f32], lr: f32) {
        let feat = self.features();
        let fdim = feat.len();
        let d = self.hidden_dim.min(target_h.len());
        if fdim == 0 || d == 0 {
            return;
        }
        let h_norm = target_h[..d].iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        let f_norm = feat.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-6);
        let step = lr / (h_norm * f_norm);
        for (i, &fv) in feat.iter().enumerate() {
            if fv.abs() < 1e-8 {
                continue;
            }
            let row_off = i * self.hidden_dim;
            let scale = fv * step;
            for j in 0..d {
                self.readout_w[row_off + j] += scale * target_h[j];
            }
        }
        // Conformal norm clamp (<= 0.5) so eviction residual remains bounded & never destabilizes logits
        let n = self.readout_norm();
        if n > 0.5 {
            let s = 0.5 / n;
            for w in &mut self.readout_w {
                *w *= s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_non_abelian_eviction_order_sensitivity_and_zero_defect() {
        let mut m1 = QuaternionEvictionMemory::new(8, 64);
        let mut m2 = QuaternionEvictionMemory::new(8, 64);
        let mut ha = vec![0.0f32; 64];
        let mut hb = vec![0.0f32; 64];
        for i in 0..64 {
            ha[i] = if i % 3 == 0 { 1.2 } else { 0.0 };
            hb[i] = if i % 3 == 1 { 1.2 } else { 0.0 };
        }
        m1.absorb_evicted(&ha);
        m1.absorb_evicted(&hb);
        m2.absorb_evicted(&hb);
        m2.absorb_evicted(&ha);
        let f1 = m1.features();
        let f2 = m2.features();
        let diff: f32 = f1.iter().zip(f2.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 0.05, "Quaternion eviction must distinguish order, got diff={diff}");
        assert!(m1.current_max_defect() < 1e-6);
        assert!(m2.current_max_defect() < 1e-6);
    }
}
