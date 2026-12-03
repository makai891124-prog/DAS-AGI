//! Custom Pure-Rust Qwen2.5-7B GGUF Engine with Expanded Dynamic Attention
//! (StreamingLLM Attention Sinks + Dynamically Resizable Sliding Window +
//! Non-Abelian Quaternion HyperSSM Eviction Memory).
//!
//! Directly loads Q4_K_M / Q8_0 GGUF weights onto RTX 4070 Ti SUPER CUDA (or CPU) using
//! `candle_core::quantized::gguf_file` and exposes exact pre-LM-head hidden states + base logits
//! to the live In-Place TTT weight-rewriting engine.

use anyhow::{bail, Context, Result};
use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;

use crate::online_ttt::FastWeightAdapter;
use crate::quat_memory::QuaternionEvictionMemory;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynamicAttentionConfig {
    pub sink_tokens: usize,
    pub window_size: usize,
    pub enable_quat_memory: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub max_new_tokens: usize,
}

impl Default for DynamicAttentionConfig {
    fn default() -> Self {
        Self {
            sink_tokens: 4,
            window_size: 4096,
            enable_quat_memory: true,
            temperature: 0.35,
            top_p: 0.9,
            max_new_tokens: 2048, // 0 = unlimited until EOS (<|im_end|>)
        }
    }
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv_rms)?;
        normed.broadcast_mul(&self.weight.to_dtype(DType::F32)?)?.to_dtype(dtype)
    }
}

struct QLinear {
    inner: QMatMul,
    bias: Option<Tensor>,
}

impl QLinear {
    fn from_qtensor(q: QTensor, bias: Option<Tensor>) -> candle_core::Result<Self> {
        Ok(Self {
            inner: QMatMul::from_qtensor(q)?,
            bias,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.inner.forward(x)?;
        if let Some(b) = &self.bias {
            y.broadcast_add(b)
        } else {
            Ok(y)
        }
    }
}

struct DynamicLayer {
    attn_norm: RmsNorm,
    wq: QLinear,
    wk: QLinear,
    wv: QLinear,
    wo: QLinear,
    ffn_norm: RmsNorm,
    w_gate: QLinear,
    w_up: QLinear,
    w_down: QLinear,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    /// Dynamic KV cache: (K, V) each shaped `[1, n_kv_head, kv_len, head_dim]`
    kv_cache: Option<(Tensor, Tensor)>,
}

impl DynamicLayer {
    fn clear_cache(&mut self) {
        self.kv_cache = None;
    }

    fn kv_len(&self) -> usize {
        self.kv_cache
            .as_ref()
            .map(|(k, _)| k.dim(2).unwrap_or(0))
            .unwrap_or(0)
    }

    /// StreamingLLM Dynamic Eviction: keeps `[0..sink]` + `[len-window..len]`, strictly bounding
    /// KV memory at `sink + window` regardless of total logical context length `T`!
    fn enforce_dynamic_window(&mut self, sink: usize, window: usize) -> candle_core::Result<usize> {
        let cap = sink + window;
        let Some((k, v)) = self.kv_cache.take() else {
            return Ok(0);
        };
        let len = k.dim(2)?;
        if len <= cap {
            self.kv_cache = Some((k, v));
            return Ok(0);
        }
        let evicted = len - cap;
        let k_sink = k.narrow(2, 0, sink)?;
        let v_sink = v.narrow(2, 0, sink)?;
        let k_win = k.narrow(2, len - window, window)?;
        let v_win = v.narrow(2, len - window, window)?;
        let k_new = Tensor::cat(&[&k_sink, &k_win], 2)?;
        let v_new = Tensor::cat(&[&v_sink, &v_win], 2)?;
        self.kv_cache = Some((k_new, v_new));
        Ok(evicted)
    }

    fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        // x: [B, H, T, D], cos/sin: [T, D/2]
        let (_b, _h, t, d) = x.dims4()?;
        let half = d / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        let cos = cos.narrow(0, 0, t)?.unsqueeze(0)?.unsqueeze(0)?;
        let sin = sin.narrow(0, 0, t)?.unsqueeze(0)?.unsqueeze(0)?;
        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&r1, &r2], 3)
    }

    fn repeat_kv(x: &Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
        if n_rep == 1 {
            return Ok(x.clone());
        }
        let (b, n_kv, t, d) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, n_kv, n_rep, t, d))?
            .reshape((b, n_kv * n_rep, t, d))
    }

    fn forward(
        &mut self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        sink: usize,
        window: usize,
    ) -> candle_core::Result<(Tensor, usize)> {
        let (b, t, c) = x.dims3()?;
        let h = self.attn_norm.forward(x)?;

        let q = self
            .wq
            .forward(&h)?
            .reshape((b, t, self.n_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .wk
            .forward(&h)?
            .reshape((b, t, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .wv
            .forward(&h)?
            .reshape((b, t, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = Self::apply_rope(&q, cos, sin)?;
        let k = Self::apply_rope(&k, cos, sin)?;

        let (k, v) = match self.kv_cache.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        self.kv_cache = Some((k, v));
        let evicted = self.enforce_dynamic_window(sink, window)?;
        let (k_act, v_act) = self.kv_cache.as_ref().unwrap();

        let n_rep = self.n_head / self.n_kv_head;
        let k_rep = Self::repeat_kv(k_act, n_rep)?;
        let v_rep = Self::repeat_kv(v_act, n_rep)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.matmul(&k_rep.transpose(2, 3)?)? * scale)?;
        if let Some(m) = mask {
            att = att.broadcast_add(m)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&att)?;
        let out = probs.matmul(&v_rep)?;
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, t, c))?;
        let out = self.wo.forward(&out)?;
        let x = (x + out)?;

        // SwiGLU FFN
        let h2 = self.ffn_norm.forward(&x)?;
        let gate = candle_nn::ops::silu(&self.w_gate.forward(&h2)?)?;
        let up = self.w_up.forward(&h2)?;
        let ffn_out = self.w_down.forward(&(gate * up)?)?;
        let x = (x + ffn_out)?;
        Ok((x, evicted))
    }
}

pub struct DynamicQwen2Model {
    pub model_name: String,
    pub device: Device,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    tok_emb: Embedding,
    layers: Vec<DynamicLayer>,
    norm: RmsNorm,
    lm_head: QLinear,
    cos_cache: Tensor,
    sin_cache: Tensor,
    pub max_rope_len: usize,
    pub logical_pos: usize,
    pub total_evicted_tokens: u64,
    pub quat_mem: QuaternionEvictionMemory,
    pub attn_cfg: DynamicAttentionConfig,
    /// Tracks exact hidden states aligned 1:1 with active KV slots so evicted tokens (NOT current chunk)
    /// are fed verbatim into `quat_mem.absorb_evicted`, preserving `active_kv + absorbed == logical_pos`.
    eviction_hidden_ring: Vec<Vec<f32>>,
}

impl DynamicQwen2Model {
    fn build_rope_cache(max_len: usize, head_dim: usize, theta: f64, device: &Device) -> Result<(Tensor, Tensor)> {
        let half = head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / (theta.powf((2 * i) as f64 / head_dim as f64) as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (1, half), device)?;
        let pos: Vec<f32> = (0..max_len).map(|p| p as f32).collect();
        let pos = Tensor::from_vec(pos, (max_len, 1), device)?;
        let freqs = pos.matmul(&inv_freq)?;
        Ok((freqs.cos()?, freqs.sin()?))
    }

    pub fn load_gguf(path: impl AsRef<Path>, device: Device, attn_cfg: DynamicAttentionConfig) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut file = File::open(path_ref)
            .with_context(|| format!("Failed to open GGUF file: {}", path_ref.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("Failed to parse GGUF header: {}", path_ref.display()))?;

        let md = &content.metadata;
        let arch = md
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "qwen2".to_string());
        let model_name = md
            .get("general.name")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_else(|| "qwen2.5-7b-instruct".to_string());

        let num_layers = md
            .get(&format!("{arch}.block_count"))
            .and_then(|v| v.to_u32().ok())
            .context("missing block_count")? as usize;
        let hidden_dim = md
            .get(&format!("{arch}.embedding_length"))
            .and_then(|v| v.to_u32().ok())
            .context("missing embedding_length")? as usize;
        let n_head = md
            .get(&format!("{arch}.attention.head_count"))
            .and_then(|v| v.to_u32().ok())
            .context("missing head_count")? as usize;
        let n_kv_head = md
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.to_u32().ok())
            .context("missing head_count_kv")? as usize;
        let rope_theta = md
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1_000_000.0) as f64;
        let rms_eps = md
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.to_f32().ok())
            .unwrap_or(1e-6) as f64;
        let head_dim = hidden_dim / n_head;

        let tok_q = content.tensor(&mut file, "token_embd.weight", &device)?;
        let tok_w = tok_q.dequantize(&device)?;
        let vocab_size = tok_w.dim(0)?;
        let tok_emb = Embedding::new(tok_w, hidden_dim);

        let norm_w = content
            .tensor(&mut file, "output_norm.weight", &device)?
            .dequantize(&device)?;
        let norm = RmsNorm::new(norm_w, rms_eps);

        let lm_head_q = if content.tensor_infos.contains_key("output.weight") {
            content.tensor(&mut file, "output.weight", &device)?
        } else {
            content.tensor(&mut file, "token_embd.weight", &device)?
        };
        let lm_head = QLinear::from_qtensor(lm_head_q, None)?;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("blk.{i}");
            let attn_norm_w = content
                .tensor(&mut file, &format!("{p}.attn_norm.weight"), &device)?
                .dequantize(&device)?;
            let ffn_norm_w = content
                .tensor(&mut file, &format!("{p}.ffn_norm.weight"), &device)?
                .dequantize(&device)?;

            let load_bias = |name: &str, f: &mut File| -> Result<Option<Tensor>> {
                if content.tensor_infos.contains_key(name) {
                    Ok(Some(content.tensor(f, name, &device)?.dequantize(&device)?))
                } else {
                    Ok(None)
                }
            };

            let bq = load_bias(&format!("{p}.attn_q.bias"), &mut file)?;
            let bk = load_bias(&format!("{p}.attn_k.bias"), &mut file)?;
            let bv = load_bias(&format!("{p}.attn_v.bias"), &mut file)?;

            let wq = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.attn_q.weight"), &device)?, bq)?;
            let wk = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.attn_k.weight"), &device)?, bk)?;
            let wv = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.attn_v.weight"), &device)?, bv)?;
            let wo = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.attn_output.weight"), &device)?, None)?;
            let w_gate = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.ffn_gate.weight"), &device)?, None)?;
            let w_up = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.ffn_up.weight"), &device)?, None)?;
            let w_down = QLinear::from_qtensor(content.tensor(&mut file, &format!("{p}.ffn_down.weight"), &device)?, None)?;

            layers.push(DynamicLayer {
                attn_norm: RmsNorm::new(attn_norm_w, rms_eps),
                wq,
                wk,
                wv,
                wo,
                ffn_norm: RmsNorm::new(ffn_norm_w, rms_eps),
                w_gate,
                w_up,
                w_down,
                n_head,
                n_kv_head,
                head_dim,
                kv_cache: None,
            });
        }

        let max_rope_len = 65536;
        let (cos_cache, sin_cache) = Self::build_rope_cache(max_rope_len, head_dim, rope_theta, &device)?;
        let quat_mem = QuaternionEvictionMemory::new(32, hidden_dim);

        Ok(Self {
            model_name,
            device,
            hidden_dim,
            vocab_size,
            num_layers,
            head_dim,
            rope_theta,
            tok_emb,
            layers,
            norm,
            lm_head,
            cos_cache,
            sin_cache,
            max_rope_len,
            logical_pos: 0,
            total_evicted_tokens: 0,
            quat_mem,
            attn_cfg,
            eviction_hidden_ring: Vec::new(),
        })
    }

    pub fn clear_session(&mut self) {
        for l in &mut self.layers {
            l.clear_cache();
        }
        self.logical_pos = 0;
        self.total_evicted_tokens = 0;
        self.quat_mem.reset_state();
        self.eviction_hidden_ring.clear();
    }

    pub fn active_kv_len(&self) -> usize {
        self.layers.first().map(|l| l.kv_len()).unwrap_or(0)
    }

    /// Forward pass returning `(all_hidden_states [T, hidden_dim], last_token_base_logits [vocab_size])`.
    /// Supports arbitrarily long sequences via StreamingLLM Dynamic Attention Sinks + Sliding Window
    /// + Non-Abelian Quaternion HyperSSM Eviction Memory!
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        if tokens.is_empty() {
            bail!("forward_tokens called with empty token slice");
        }
        // Process in chunks of at most `window_size / 2` so peak attention matrix stays bounded!
        let max_chunk = (self.attn_cfg.window_size / 2).max(64).min(512);
        let mut all_hidden: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut last_hidden_tensor: Option<Tensor> = None;
        let _ = (self.head_dim, self.rope_theta);

        for chunk in tokens.chunks(max_chunk) {
            let t = chunk.len();
            let pos_start = self.logical_pos % (self.max_rope_len - t - 1);
            let cos = self.cos_cache.narrow(0, pos_start, t)?;
            let sin = self.sin_cache.narrow(0, pos_start, t)?;

            let ids = Tensor::from_slice(chunk, (1, t), &self.device)?;
            let mut x = self.tok_emb.forward(&ids)?;

            // Build causal mask if t > 1
            let prev_kv = self.active_kv_len();
            let cap = self.attn_cfg.sink_tokens + self.attn_cfg.window_size;
            let eff_kv = (prev_kv + t).min(cap);
            let mask = if t > 1 {
                let mut m = vec![0.0f32; t * eff_kv];
                let past = eff_kv - t;
                for i in 0..t {
                    for j in (past + i + 1)..eff_kv {
                        m[i * eff_kv + j] = f32::NEG_INFINITY;
                    }
                }
                Some(Tensor::from_vec(m, (1, 1, t, eff_kv), &self.device)?)
            } else {
                None
            };

            let mut evicted_this_step = 0usize;
            for layer in &mut self.layers {
                let (nx, ev) = layer.forward(
                    &x,
                    &cos,
                    &sin,
                    mask.as_ref(),
                    self.attn_cfg.sink_tokens,
                    self.attn_cfg.window_size,
                )?;
                x = nx;
                evicted_this_step = evicted_this_step.max(ev);
            }
            let h_norm = self.norm.forward(&x)?; // [1, t, hidden_dim]
            let h_cpu: Vec<f32> = h_norm.squeeze(0)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            for i in 0..t {
                let row = h_cpu[i * self.hidden_dim..(i + 1) * self.hidden_dim].to_vec();
                self.eviction_hidden_ring.push(row.clone());
                all_hidden.push(row);
            }
            if evicted_this_step > 0 {
                // Splice out the EXACT evicted slots [S .. S + evicted_this_step] matching KV eviction!
                let sink = self.attn_cfg.sink_tokens.min(self.eviction_hidden_ring.len());
                let avail = self.eviction_hidden_ring.len().saturating_sub(sink);
                let n_splice = evicted_this_step.min(avail);
                let drained: Vec<Vec<f32>> = self
                    .eviction_hidden_ring
                    .drain(sink..sink + n_splice)
                    .collect();
                if self.attn_cfg.enable_quat_memory {
                    for ev_row in &drained {
                        self.quat_mem.absorb_evicted(ev_row);
                    }
                }
                self.total_evicted_tokens += evicted_this_step as u64;
            }
            self.logical_pos += t;
            last_hidden_tensor = Some(h_norm.i((0, t - 1))?.unsqueeze(0)?);
        }

        let last_h = last_hidden_tensor.unwrap();
        let logits_t = self.lm_head.forward(&last_h)?.squeeze(0)?.to_dtype(DType::F32)?;
        let base_logits: Vec<f32> = logits_t.to_vec1()?;
        Ok((all_hidden, base_logits))
    }

    /// Compute top-K + target base logits for every position in `target_tokens` given `prompt_tokens`.
    /// Used by the real-time In-Place TTT weight-rewriting engine!
    pub fn extract_ttt_training_steps(
        &mut self,
        prompt_tokens: &[u32],
        target_tokens: &[u32],
        top_k: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<(u32, f32)>, u32)>> {
        self.clear_session();
        let mut steps = Vec::with_capacity(target_tokens.len());
        let (h_prompt, mut cur_logits) = self.forward_tokens(prompt_tokens)?;
        let mut cur_h = h_prompt.into_iter().last().unwrap();

        for &tgt in target_tokens {
            let mut cands = Self::top_k_plus_target(&cur_logits, tgt, top_k);
            // Include all sequence target tokens as explicit softmax competitors so off-position firing is suppressed!
            for &other_tgt in target_tokens {
                if !cands.iter().any(|&(id, _)| id == other_tgt) && (other_tgt as usize) < cur_logits.len() {
                    cands.push((other_tgt, cur_logits[other_tgt as usize]));
                }
            }
            steps.push((cur_h, cands, tgt));
            let (hs, next_logits) = self.forward_tokens(&[tgt])?;
            cur_h = hs.into_iter().last().unwrap();
            cur_logits = next_logits;
        }
        Ok(steps)
    }

    pub fn top_k_plus_target(logits: &[f32], target_id: u32, k: usize) -> Vec<(u32, f32)> {
        // Select top-k competing tokens + guaranteed inclusion of target_id
        let mut indexed: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let k_clamped = k.min(indexed.len());
        indexed.select_nth_unstable_by(k_clamped - 1, |a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        });
        indexed.truncate(k_clamped);
        if !indexed.iter().any(|&(id, _)| id == target_id) && (target_id as usize) < logits.len() {
            indexed.push((target_id, logits[target_id as usize]));
        }
        indexed
    }

    /// Sample next token from effective logits (`base_logits + FastWeightAdapter(h + quat_residual)`).
    pub fn sample_next(
        &self,
        last_hidden: &[f32],
        base_logits: &[f32],
        adapter: &FastWeightAdapter,
    ) -> u32 {
        let mut logits = base_logits.to_vec();
        if self.attn_cfg.enable_quat_memory && self.quat_mem.evicted_tokens_absorbed > 0 && self.quat_mem.readout_norm() > 0.0 {
            let res = self.quat_mem.readout_residual();
            let combined: Vec<f32> = last_hidden.iter().zip(res.iter()).map(|(&a, &b)| a + b).collect();
            adapter.apply_to_logits(&combined, &mut logits);
        } else {
            adapter.apply_to_logits(last_hidden, &mut logits);
        }

        let temp = self.attn_cfg.temperature;
        if temp <= 1e-4 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }
        let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, ((l - max_l) / temp).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
        for (_, p) in &mut probs {
            *p /= sum;
        }
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut cut = 0usize;
        for (i, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            cut = i + 1;
            if cum >= self.attn_cfg.top_p {
                break;
            }
        }
        probs.truncate(cut.max(1));
        let norm: f32 = probs.iter().map(|&(_, p)| p).sum();
        let r: f32 = rand::random::<f32>() * norm;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= r {
                return id;
            }
        }
        probs[0].0
    }
}
