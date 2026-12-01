//! Byte-level language-model training loop for the H2Q core (the protocol of the original `main.py`: B parallel contiguous
//! streams read block by block, AdamW, gradient-norm clipping at 1.0), plus validation in bits per byte.

use super::gemm::Mat;
use super::model::{H2Q, Memory, Stats, Ws};
use crate::train::{AdamW, clip_grad_norm};
use std::time::Instant;

/// The original `SequentialLoader`: the corpus is cut into `batch` contiguous streams that are read block by block.
pub struct Stream {
    data: Vec<u8>,
    batch: usize,
    n: usize,
    block: usize,
    i: usize,
}

impl Stream {
    pub fn new(data: &[u8], block: usize, batch: usize) -> Self {
        let n = data.len() / batch;
        assert!(
            n > block + 1,
            "corpus too short for batch {batch} x block {block}"
        );
        Stream {
            data: data[..n * batch].to_vec(),
            batch,
            n,
            block,
            i: 0,
        }
    }

    /// `(tokens, targets)`, each `batch x block` row-major; targets are the tokens shifted by one.
    pub fn next_batch(&mut self) -> (Vec<u8>, Vec<u8>) {
        if self.i + self.block + 1 > self.n {
            self.i = 0;
        }
        let mut x = Vec::with_capacity(self.batch * self.block);
        let mut y = Vec::with_capacity(self.batch * self.block);
        for b in 0..self.batch {
            let s = b * self.n + self.i;
            x.extend_from_slice(&self.data[s..s + self.block]);
            y.extend_from_slice(&self.data[s + 1..s + self.block + 1]);
        }
        self.i += self.block;
        (x, y)
    }
}

#[derive(Clone, Debug)]
pub struct TrainOpts {
    pub steps: usize,
    pub batch: usize,
    pub seq: usize,
    pub lr: f64,
    pub wd: f64,
    pub clip: f64,
    pub warmup: usize,
    pub eval_every: usize,
    pub eval_batches: usize,
    pub log_every: usize,
    pub mem: Memory,
}

impl Default for TrainOpts {
    fn default() -> Self {
        TrainOpts {
            steps: 400,
            batch: 24,
            seq: 128,
            lr: 6e-4,
            wd: 0.02,
            clip: 1.0,
            warmup: 0,
            eval_every: 0,
            eval_batches: 40,
            log_every: 20,
            mem: Memory::Store,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainLog {
    pub params: usize,
    pub step_ms: Vec<f64>,
    pub train: Vec<(usize, Stats)>,
    pub val_bpb: Vec<(usize, f64)>,
}

impl TrainLog {
    /// Median step time over the steps after the first two (allocation warm-up).
    pub fn median_ms(&self) -> f64 {
        let mut v: Vec<f64> = self.step_ms.iter().skip(2).copied().collect();
        if v.is_empty() {
            v = self.step_ms.clone();
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    }
}

/// Mean pure cross-entropy (no orthogonality term) over `batches` blocks of the validation stream, in bits per byte.
pub fn eval_bpb<R: Mat>(m: &H2Q<R>, valid: &[u8], seq: usize, batch: usize, batches: usize) -> f64 {
    let mut s = Stream::new(valid, seq, batch);
    let mut tot = 0.0;
    for _ in 0..batches {
        let (x, y) = s.next_batch();
        tot += m.loss(&x, &y, batch, seq).ce;
    }
    tot / batches as f64 / std::f64::consts::LN_2
}

pub fn train<R: Mat>(
    m: &mut H2Q<R>,
    train_data: &[u8],
    valid: &[u8],
    o: &TrainOpts,
    mut log: impl FnMut(&str),
) -> TrainLog {
    let mut stream = Stream::new(train_data, o.seq, o.batch);
    let mut opt = AdamW::<R>::new(m.n_params());
    opt.weight_decay = o.wd;
    let mut grad = vec![R::ZERO; m.n_params()];
    let mut ws = Ws::<R>::new(&m.cfg, o.batch, o.seq);
    let mut out = TrainLog {
        params: m.n_params(),
        ..TrainLog::default()
    };
    for step in 0..o.steps {
        let t0 = Instant::now();
        let (x, y) = stream.next_batch();
        let st = m.loss_grad(&x, &y, o.batch, o.seq, o.mem, &mut grad, &mut ws);
        clip_grad_norm(&mut grad, o.clip);
        let lr = if step < o.warmup {
            o.lr * (step + 1) as f64 / o.warmup as f64
        } else {
            o.lr
        };
        let mut p = std::mem::take(&mut m.p);
        opt.step(&mut p, &grad, lr);
        m.p = p;
        out.step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        if o.log_every > 0 && (step % o.log_every == 0 || step + 1 == o.steps) {
            out.train.push((step, st));
            log(&format!(
                "step {step:5} ce {:.4} ortho {:.2} {:.1} ms",
                st.ce, st.ortho, out.step_ms[step]
            ));
        }
        if o.eval_every > 0 && ((step + 1) % o.eval_every == 0 || step + 1 == o.steps) {
            let b = eval_bpb(m, valid, o.seq, 8, o.eval_batches);
            out.val_bpb.push((step + 1, b));
            log(&format!("step {:5} val bpb {b:.4}", step + 1));
        }
    }
    out
}
