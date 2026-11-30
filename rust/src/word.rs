//! Group word problems (A5 / S5), the A5 -> 2I/{+-1} lift, and the exact two-layer S5 construction
//! (`hyperworld/tasks.py` + the permutation half of `hyperworld/qtrack.py`).
//!
//! Elements are permutations of 5 points in lexicographic order, `mul[g][h] = g o h`, token 0 is padding,
//! tokens 1..n are generators and the state update is `cur = g_t o cur`.  The two standard generators match
//! the Python code; the extra generators for `n > 2` are drawn with this crate's RNG instead of numpy's
//! `default_rng(seed + n).choice`, so they differ from the Python task for `n > 2` (everything reported here
//! is independent of which extra generators are used: group orders, reachable-pair counts, exactness).

use crate::group::*;
use crate::rng::Rng;
use crate::scan::qmul;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

pub type Perm = [u8; 5];

pub const ID: Perm = [0, 1, 2, 3, 4];

pub fn pcompose(p: &Perm, q: &Perm) -> Perm {
    let mut r = [0u8; 5];
    for i in 0..5 {
        r[i] = p[q[i] as usize];
    }
    r
}

pub fn parity(p: &Perm) -> usize {
    let mut n = 0;
    for i in 0..5 {
        for j in i + 1..5 {
            n += (p[i] > p[j]) as usize;
        }
    }
    n % 2
}

/// All 120 permutations of 0..5 in the order of `itertools.permutations`.
pub fn all_perms() -> Vec<Perm> {
    fn rec(cur: &mut Vec<u8>, used: &mut [bool; 5], out: &mut Vec<Perm>) {
        if cur.len() == 5 {
            out.push([cur[0], cur[1], cur[2], cur[3], cur[4]]);
            return;
        }
        for v in 0..5u8 {
            if !used[v as usize] {
                used[v as usize] = true;
                cur.push(v);
                rec(cur, used, out);
                cur.pop();
                used[v as usize] = false;
            }
        }
    }
    let mut out = Vec::new();
    rec(&mut Vec::new(), &mut [false; 5], &mut out);
    out
}

pub fn a5_elements() -> Vec<Perm> {
    all_perms().into_iter().filter(|p| parity(p) == 0).collect()
}

pub struct WordProblem {
    pub group: String,
    pub n_generators: usize,
    pub elems: Vec<Perm>,
    /// `mul[g * n + h]` is the index of `elems[g] o elems[h]`.
    pub mul: Vec<usize>,
    pub gens: Vec<usize>,
    pub identity: usize,
}

pub struct Batch {
    /// `[batch][lmax]`, 0 = padding, 1..=n generator tokens.
    pub tok: Vec<u8>,
    pub label: Vec<usize>,
    pub len: Vec<usize>,
    pub lmax: usize,
}

impl WordProblem {
    pub fn n(&self) -> usize {
        self.elems.len()
    }
    pub fn m(&self, g: usize, h: usize) -> usize {
        self.mul[g * self.n() + h]
    }
    pub fn vocab(&self) -> usize {
        self.gens.len() + 1
    }

    pub fn sample(&self, batch: usize, lmin: usize, lmax: usize, rng: &mut Rng) -> Batch {
        let mut tok = vec![0u8; batch * lmax];
        let mut label = vec![0usize; batch];
        let mut len = vec![0usize; batch];
        for b in 0..batch {
            let l = rng.range(lmin, lmax);
            len[b] = l;
            let mut cur = self.identity;
            for t in 0..l {
                let k = rng.below(self.gens.len());
                tok[b * lmax + t] = (k + 1) as u8;
                cur = self.m(self.gens[k], cur);
            }
            label[b] = cur;
        }
        Batch {
            tok,
            label,
            len,
            lmax,
        }
    }

    /// Group element reached by a token sequence (tokens are 0-based generator indices).
    pub fn run(&self, toks: &[usize]) -> usize {
        toks.iter()
            .fold(self.identity, |cur, &k| self.m(self.gens[k], cur))
    }
}

pub fn word_problem(group: &str, n_generators: usize, seed: u64) -> WordProblem {
    let elems: Vec<Perm> = all_perms()
        .into_iter()
        .filter(|p| group == "S5" || parity(p) == 0)
        .collect();
    let index: HashMap<Perm, usize> = elems.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    let n = elems.len();
    let mut mul = vec![0; n * n];
    for (a, g) in elems.iter().enumerate() {
        for (b, h) in elems.iter().enumerate() {
            mul[a * n + b] = index[&pcompose(g, h)];
        }
    }
    let std: [Perm; 2] = if group == "S5" {
        [[1, 0, 2, 3, 4], [1, 2, 3, 4, 0]]
    } else {
        [[1, 2, 0, 3, 4], [1, 2, 3, 4, 0]]
    };
    let e = index[&ID];
    let mut gens: Vec<usize> = std.iter().map(|p| index[p]).collect();
    let mut rest: Vec<usize> = (0..n).filter(|i| !gens.contains(i) && *i != e).collect();
    let mut rng = Rng::new(seed.wrapping_add(n_generators as u64));
    for _ in 0..n_generators.saturating_sub(2) {
        let j = rng.below(rest.len());
        gens.push(rest.swap_remove(j));
    }
    WordProblem {
        group: group.to_string(),
        n_generators,
        elems,
        mul,
        gens,
        identity: e,
    }
}

/// `"A5_2"` / `"S5_8"` style task names.
pub fn parse_task(name: &str) -> WordProblem {
    let (g, n) = name.split_once('_').expect("task like A5_2");
    word_problem(g, n.parse().expect("generator count"), 12345)
}

// ------------------------------------------------------------------------------------ A5 -> 2I / {+-1}

/// All isomorphisms A5 -> 2I/{+-1} sending `(gen_a, gen_b)` to a pair of classes (at most `limit` many).
/// Each is a map permutation -> class id of the quotient.  The image must be all 60 classes: this excludes the
/// trivial homomorphism, which also generates a "graph" of size 60.
pub fn find_a5_isomorphisms(
    g2i: &QGroup,
    gen_a: Perm,
    gen_b: Perm,
    limit: usize,
) -> Vec<HashMap<Perm, usize>> {
    let q = g2i.quotient();
    let n = q.n;
    let a5: HashSet<Perm> = a5_elements().into_iter().collect();
    let mut out = Vec::new();
    for x in 0..n {
        for y in 0..n {
            let gens = [(gen_a, x), (gen_b, y)];
            let mut s: BTreeSet<(Perm, usize)> = BTreeSet::new();
            s.insert((ID, q.one));
            let mut fr = vec![(ID, q.one)];
            let mut ok = true;
            while !fr.is_empty() && ok {
                let mut nxt = Vec::new();
                for (p, c) in &fr {
                    for (g, h) in &gens {
                        let e = (pcompose(g, p), q.mul[h * n + c]);
                        if s.insert(e) {
                            nxt.push(e);
                        }
                    }
                }
                if s.len() > n {
                    ok = false;
                }
                fr = nxt;
            }
            if ok
                && s.len() == n
                && s.iter().map(|(p, _)| *p).collect::<HashSet<_>>() == a5
                && s.iter().map(|(_, c)| *c).collect::<HashSet<_>>().len() == n
            {
                out.push(s.into_iter().collect());
                if limit > 0 && out.len() >= limit {
                    return out;
                }
            }
        }
    }
    out
}

pub struct A5Lift {
    pub g: QGroup,
    pub quot: Quotient,
    pub iso: HashMap<Perm, usize>,
    q_of_perm: HashMap<Perm, Q4>,
}

impl A5Lift {
    pub fn new() -> Self {
        Self::with(binary_group("2I"), 0)
    }

    pub fn with(g: QGroup, which: usize) -> Self {
        let quot = g.quotient();
        let isos = find_a5_isomorphisms(&g, [1, 2, 0, 3, 4], [1, 2, 3, 4, 0], which + 1);
        let iso = isos
            .into_iter()
            .nth(which)
            .expect("no isomorphism A5 -> 2I/{+-1}");
        let q_of_perm = iso
            .iter()
            .map(|(p, &c)| (*p, g.elems[quot.reps[c]]))
            .collect();
        A5Lift {
            g,
            quot,
            iso,
            q_of_perm,
        }
    }

    pub fn lift(&self, p: &Perm) -> Q4 {
        self.q_of_perm[p]
    }
}

impl Default for A5Lift {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact (noise = 0) single-quaternion-channel tracking of an A5 word problem: accuracy per length.
pub fn track_a5(
    n_gens: usize,
    lengths: &[usize],
    n_words: usize,
    seed: u64,
    noise: f64,
) -> Vec<(usize, f64)> {
    let wp = word_problem("A5", n_gens, 12345);
    let lift = A5Lift::new();
    let gq: Vec<Q4> = wp.gens.iter().map(|&g| lift.lift(&wp.elems[g])).collect();
    let protos: Vec<[f64; 10]> = lift
        .quot
        .reps
        .iter()
        .map(|&r| quad10(&lift.g.elems[r]))
        .collect();
    let pi_class: Vec<usize> = wp.elems.iter().map(|e| lift.iso[e]).collect();
    let mut rng = Rng::new(seed);
    lengths
        .iter()
        .map(|&t_len| {
            let mut hit = 0;
            for _ in 0..n_words {
                let mut q: Q4 = [1.0, 0.0, 0.0, 0.0];
                let mut cur = wp.identity;
                for _ in 0..t_len {
                    let k = rng.below(n_gens);
                    let mut a = gq[k];
                    if noise > 0.0 {
                        for v in a.iter_mut() {
                            *v += noise * rng.normal();
                        }
                        let nn = a.iter().map(|v| v * v).sum::<f64>().sqrt();
                        a.iter_mut().for_each(|v| *v /= nn);
                    }
                    q = qmul(&a, &q);
                    cur = wp.m(wp.gens[k], cur);
                }
                hit += (readout_index(&q, &protos) == pi_class[cur]) as usize;
            }
            (t_len, hit as f64 / n_words as f64)
        })
        .collect()
}

/// Exact S5 solution: a sign channel below a quaternion channel (paper S4.3).
/// `pi_k = tau^{E_k} n_k` with `n_k` even and `n_k = (tau^{E_k} g_k tau^{E_{k-1}}) n_{k-1}`.
pub struct S5TwoLayer {
    pub wp: WordProblem,
    pub lift: A5Lift,
    pub par: Vec<usize>,
    /// `table[k * 2 + e]` is the quaternion applied by token `k` when the sign state is `e`.
    pub table: Vec<Q4>,
    pub protos10: Vec<[f64; 10]>,
    pub pi_to_state: Vec<(usize, usize)>,
}

impl S5TwoLayer {
    pub fn new(n_gens: usize) -> Self {
        let wp = word_problem("S5", n_gens, 12345);
        let lift = A5Lift::new();
        let tau: Perm = [1, 0, 2, 3, 4];
        let perms: Vec<Perm> = wp.gens.iter().map(|&g| wp.elems[g]).collect();
        let par: Vec<usize> = perms.iter().map(parity).collect();
        let mut table = vec![[0.0; 4]; n_gens * 2];
        for (k, g) in perms.iter().enumerate() {
            for e in 0..2 {
                let e2 = (e + par[k]) % 2;
                let mut a = *g;
                if e == 1 {
                    a = pcompose(&a, &tau);
                }
                if e2 == 1 {
                    a = pcompose(&tau, &a);
                }
                assert_eq!(parity(&a), 0);
                table[k * 2 + e] = lift.lift(&a);
            }
        }
        let protos10 = lift
            .quot
            .reps
            .iter()
            .map(|&r| quad10(&lift.g.elems[r]))
            .collect();
        let mut pi_to_state = vec![(0, 0); wp.n()];
        for (idx, p) in wp.elems.iter().enumerate() {
            for e in 0..2 {
                let n = if e == 0 { *p } else { pcompose(&tau, p) };
                if parity(&n) == 0 {
                    pi_to_state[idx] = (e, lift.iso[&n]);
                }
            }
        }
        S5TwoLayer {
            wp,
            lift,
            par,
            table,
            protos10,
            pi_to_state,
        }
    }

    /// Fraction of the given token sequences (0-based generators) decoded correctly.
    pub fn accuracy(&self, words: &[Vec<usize>]) -> f64 {
        let mut hit = 0;
        for w in words {
            let (mut e, mut q, mut cur) = (0usize, [1.0, 0.0, 0.0, 0.0], self.wp.identity);
            for &k in w {
                q = qmul(&self.table[k * 2 + e], &q);
                e = (e + self.par[k]) % 2;
                cur = self.wp.m(self.wp.gens[k], cur);
            }
            let want = self.pi_to_state[cur];
            hit += ((e, readout_index(&q, &self.protos10)) == want) as usize;
        }
        hit as f64 / words.len() as f64
    }
}

#[derive(Debug, Clone)]
pub struct S5Cert {
    pub reachable_triples: usize,
    pub bad: usize,
    pub exact_all_lengths: bool,
    pub group_order: usize,
}

/// BFS certificate for the S5 two-layer channel over triples `(E, Q, S5 element)`.
pub fn s5_certificate(n_gens: usize) -> S5Cert {
    let m = S5TwoLayer::new(n_gens);
    let (wp, g) = (&m.wp, &m.lift.g);
    let start = (0usize, g.one, wp.identity);
    let mut seen: HashSet<(usize, usize, usize)> = HashSet::from([start]);
    let mut dq = VecDeque::from([start]);
    let mut bad = 0;
    while let Some((e, q, s)) = dq.pop_front() {
        let pred = readout_index(&g.elems[q], &m.protos10);
        if (e, pred) != m.pi_to_state[s] {
            bad += 1;
        }
        for k in 0..n_gens {
            let q2 = g.m(g.index_of(&m.table[k * 2 + e]), q);
            let nxt = ((e + m.par[k]) % 2, q2, wp.m(wp.gens[k], s));
            if seen.insert(nxt) {
                dq.push_back(nxt);
            }
        }
    }
    S5Cert {
        reachable_triples: seen.len(),
        bad,
        exact_all_lengths: bad == 0,
        group_order: wp.n(),
    }
}

#[derive(Debug, Clone)]
pub struct SingleQuatRow {
    pub name: String,
    pub order: usize,
    pub derived_length: i32,
    pub perfect: bool,
    pub s5_could_be_quotient: bool,
}

/// No finite subgroup of SU(2) has S5 as a quotient: only 2I is non-solvable and it is perfect, S5 is not.
pub fn s5_not_single_quaternion() -> Vec<SingleQuatRow> {
    ["Q8", "2T", "2O", "2I", "Dic6", "Dic10"]
        .iter()
        .map(|name| {
            let g = binary_group(name);
            let (dl, perfect) = g.derived_series_lengths();
            SingleQuatRow {
                name: name.to_string(),
                order: g.order(),
                derived_length: dl,
                perfect,
                s5_could_be_quotient: dl == -1 && !perfect && g.order() % 120 == 0,
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct Ceiling {
    pub distinct_parikh_vectors: usize,
    pub in_sample_bayes_upper_bound: f64,
    pub held_out_accuracy: f64,
    pub chance: f64,
}

/// Bayes-optimal accuracy of any readout of a state that only depends on the token multiset (Cor. 1).
pub fn commutative_ceiling(
    group: &str,
    n_gens: usize,
    length: usize,
    n_samples: usize,
    seed: u64,
) -> Ceiling {
    let wp = word_problem(group, n_gens, 12345);
    let mut rng = Rng::new(seed);
    let mut keys: Vec<Vec<u16>> = Vec::with_capacity(n_samples);
    let mut labels = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        let mut parikh = vec![0u16; n_gens];
        let mut cur = wp.identity;
        for _ in 0..length {
            let k = rng.below(n_gens);
            parikh[k] += 1;
            cur = wp.m(wp.gens[k], cur);
        }
        keys.push(parikh);
        labels.push(cur);
    }
    let mut table: HashMap<&[u16], HashMap<usize, usize>> = HashMap::new();
    for (k, &l) in keys.iter().zip(&labels) {
        *table.entry(k.as_slice()).or_default().entry(l).or_default() += 1;
    }
    let best: usize = table
        .values()
        .map(|c| c.values().copied().max().unwrap_or(0))
        .sum();
    let half = n_samples / 2;
    let mut train: HashMap<&[u16], HashMap<usize, usize>> = HashMap::new();
    for (k, &l) in keys[..half].iter().zip(&labels[..half]) {
        *train.entry(k.as_slice()).or_default().entry(l).or_default() += 1;
    }
    let hit = keys[half..]
        .iter()
        .zip(&labels[half..])
        .filter(|&(k, &l)| {
            train.get(k.as_slice()).is_some_and(|c| {
                // most common label; ties broken by the smallest label for determinism
                c.iter()
                    .max_by_key(|(lab, cnt)| (**cnt, std::cmp::Reverse(**lab)))
                    .map(|(lab, _)| *lab)
                    == Some(l)
            })
        })
        .count();
    Ceiling {
        distinct_parikh_vectors: table.len(),
        in_sample_bayes_upper_bound: best as f64 / n_samples as f64,
        held_out_accuracy: hit as f64 / (n_samples - half) as f64,
        chance: 1.0 / wp.n() as f64,
    }
}
