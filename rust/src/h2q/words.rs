//! A5 / S5 word problems for the cell network, native Rust (no Python, no GPU).
//!
//! Same group action as `hyperworld/tasks.py`: tokens are the two standard generators of the group, the state update is
//! `cur = g o cur`. The supervision is **dense**: the target at every position is the running product of the prefix
//! (the state-tracking formulation), so the byte-level `H2Q::loss_grad` is reused unchanged and each sequence yields `len`
//! labels. This is a different protocol from the last-token-only curriculum of `run_h2q_cell.py` (that one needs variable
//! lengths and a last-position loss); numbers from the two are not directly comparable.

use super::gemm::Mat;
use super::model::{Cfg, H2Q, Memory, Ws};
use crate::rng::Rng;
use crate::train::{AdamW, clip_grad_norm, lr_factor};
use std::collections::HashMap;
use std::time::Instant;

pub struct WordTask {
    pub name: &'static str,
    pub classes: usize,
    pub n_gens: usize,
    /// `table[g * classes + e]` = index of `g o e`
    table: Vec<u8>,
    identity: u8,
}

type Perm = [usize; 5];

/// All permutations of 0..5 in lexicographic order (the order of `itertools.permutations`).
fn perms() -> Vec<Perm> {
    let mut v = Vec::new();
    for code in 0..5usize.pow(5) {
        let mut p = [0usize; 5];
        let mut c = code;
        for i in (0..5).rev() {
            p[i] = c % 5;
            c /= 5;
        }
        let mut seen = [false; 5];
        if p.iter().all(|&x| !std::mem::replace(&mut seen[x], true)) {
            v.push(p);
        }
    }
    v
}

fn inversions(p: &Perm) -> usize {
    (0..5)
        .map(|i| (i + 1..5).filter(|&j| p[i] > p[j]).count())
        .sum()
}

impl WordTask {
    /// `"A5"` or `"S5"` with their two standard generators.
    pub fn new(group: &str) -> WordTask {
        WordTask::with_gens(group, 2, 0)
    }

    /// The two standard generators plus `n_gens - 2` further distinct non-identity elements drawn from a fixed stream of
    /// `gens_seed` (the task, not the training seed: all instances of one run solve the same task).
    pub fn with_gens(group: &str, n_gens: usize, gens_seed: u64) -> WordTask {
        let (name, std_gens): (&'static str, [Perm; 2]) = match group {
            "A5" => ("A5", [[1, 2, 0, 3, 4], [1, 2, 3, 4, 0]]),
            "S5" => ("S5", [[1, 0, 2, 3, 4], [1, 2, 3, 4, 0]]),
            o => panic!("unknown group {o} (use A5 or S5)"),
        };
        let elems: Vec<Perm> = perms()
            .into_iter()
            .filter(|p| name == "S5" || inversions(p) % 2 == 0)
            .collect();
        let index: HashMap<Perm, usize> = elems.iter().enumerate().map(|(i, p)| (*p, i)).collect();
        let classes = elems.len();
        assert!(
            (2..classes).contains(&n_gens),
            "need 2 <= generators < {classes}"
        );
        let mut gens: Vec<Perm> = std_gens.to_vec();
        let mut rng = Rng::new(gens_seed ^ 0x9e37_79b9);
        while gens.len() < n_gens {
            let e = elems[rng.below(classes)];
            if e != [0, 1, 2, 3, 4] && !gens.contains(&e) {
                gens.push(e);
            }
        }
        let mut table = vec![0u8; n_gens * classes];
        for (gi, g) in gens.iter().enumerate() {
            for (ei, h) in elems.iter().enumerate() {
                let prod: Perm = std::array::from_fn(|i| g[h[i]]);
                table[gi * classes + ei] = index[&prod] as u8;
            }
        }
        WordTask {
            name,
            classes,
            n_gens,
            table,
            identity: index[&[0, 1, 2, 3, 4]] as u8,
        }
    }

    /// `batch` random words of `len` generators and the running product after every prefix (`batch x len`, row-major).
    pub fn sample(&self, rng: &mut Rng, batch: usize, len: usize) -> (Vec<u8>, Vec<u8>) {
        let mut x = vec![0u8; batch * len];
        let mut y = vec![0u8; batch * len];
        for b in 0..batch {
            let mut cur = self.identity;
            for t in 0..len {
                let g = rng.below(self.n_gens);
                cur = self.table[g * self.classes + cur as usize];
                x[b * len + t] = g as u8;
                y[b * len + t] = cur;
            }
        }
        (x, y)
    }

    /// Accuracy of the running product at the last position and over all positions, on `batch` fresh words of `len`.
    pub fn accuracy<R: Mat>(
        &self,
        m: &H2Q<R>,
        rng: &mut Rng,
        batch: usize,
        len: usize,
    ) -> (f64, f64) {
        let (x, y) = self.sample(rng, batch, len);
        let v = m.cfg.vocab;
        let lg = m.logits(&x, batch, len);
        let (mut last, mut all) = (0usize, 0usize);
        for b in 0..batch {
            for t in 0..len {
                let row = &lg[(b * len + t) * v..(b * len + t + 1) * v];
                let arg = (0..v).fold(0, |a, i| if row[i] > row[a] { i } else { a });
                if arg == y[b * len + t] as usize {
                    all += 1;
                    if t + 1 == len {
                        last += 1;
                    }
                }
            }
        }
        (
            last as f64 / batch as f64,
            all as f64 / (batch * len) as f64,
        )
    }
}

#[derive(Clone, Debug)]
pub struct WordOpts {
    pub steps: usize,
    pub batch: usize,
    pub len: usize,
    pub lr: f64,
    pub wd: f64,
    pub clip: f64,
    /// stop as soon as the last-position accuracy on a fresh batch reaches this (0 = never)
    pub stop_acc: f64,
    /// length of the words of that stop test (0 = the training length; a longer one stops only once the instance extrapolates)
    pub stop_len: usize,
    pub check_every: usize,
    /// length curriculum: start at this training length (0 = off, always `len`) and double it (up to `len`) whenever the
    /// last-position accuracy at the current length reaches `advance_acc`
    pub curriculum: usize,
    pub advance_acc: f64,
}

impl Default for WordOpts {
    fn default() -> Self {
        WordOpts {
            steps: 3000,
            batch: 32,
            len: 32,
            lr: 3e-3,
            wd: 0.0,
            clip: 1.0,
            stop_acc: 0.999,
            stop_len: 0,
            check_every: 100,
            curriculum: 0,
            advance_acc: 0.97,
        }
    }
}

#[derive(Clone, Debug)]
pub struct WordResult {
    pub seed: u64,
    pub params: usize,
    pub steps: usize,
    pub train_ce: f64,
    pub seconds: f64,
    /// `(length, last-position accuracy, all-position accuracy)`
    pub acc: Vec<(usize, f64, f64)>,
    /// order-independent fingerprint of the final parameters (bit patterns), to compare runs for exact equality
    pub fingerprint: u64,
}

/// Trains one cell network on a word problem; evaluates on `eval_lens` (fresh words, streams independent of training).
/// Everything is a function of `(cfg, o, seed)` only, not of how many threads or instances run next to it.
pub fn train_words(
    task: &WordTask,
    cfg: &Cfg,
    o: &WordOpts,
    seed: u64,
    eval_lens: &[usize],
    eval_batch: usize,
) -> WordResult {
    let mut cfg = cfg.clone();
    cfg.vocab = task.classes;
    let mut m = H2Q::<f32>::new(cfg.clone(), seed);
    let mut opt = AdamW::<f32>::new(m.n_params());
    opt.weight_decay = o.wd;
    let mut grad = vec![0f32; m.n_params()];
    let mut cur = if o.curriculum == 0 {
        o.len
    } else {
        o.curriculum.clamp(2, o.len)
    };
    let mut ws = Ws::<f32>::new(&cfg, o.batch, cur);
    let mut data = Rng::fork(seed, 1);
    let t0 = Instant::now();
    let (mut steps, mut last_ce) = (0, f64::NAN);
    for step in 0..o.steps {
        let (x, y) = task.sample(&mut data, o.batch, cur);
        last_ce = m
            .loss_grad(&x, &y, o.batch, cur, Memory::Store, &mut grad, &mut ws)
            .ce;
        clip_grad_norm(&mut grad, o.clip);
        let mut p = std::mem::take(&mut m.p);
        opt.step(&mut p, &grad, o.lr * lr_factor(step, o.steps));
        m.p = p;
        steps = step + 1;
        if (o.stop_acc > 0.0 || cur < o.len) && steps % o.check_every == 0 {
            let mut chk = Rng::fork(seed, 2);
            if cur < o.len {
                if task.accuracy(&m, &mut chk, 256, cur).0 >= o.advance_acc {
                    cur = (2 * cur).min(o.len);
                    ws = Ws::<f32>::new(&cfg, o.batch, cur);
                }
            } else if task.accuracy(&m, &mut chk, 256, o.stop_len.max(cur)).0 >= o.stop_acc {
                break;
            }
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    let acc = eval_lens
        .iter()
        .map(|&l| {
            let mut r = Rng::fork(seed, 1000 + l as u64);
            let (last, all) = task.accuracy(&m, &mut r, eval_batch, l);
            (l, last, all)
        })
        .collect();
    let fingerprint = m.p.iter().fold(0xcbf29ce484222325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)
    });
    WordResult {
        seed,
        params: m.n_params(),
        steps,
        train_ce: last_ce,
        seconds,
        acc,
        fingerprint,
    }
}
