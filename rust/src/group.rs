//! Finite subgroups of SU(2) as unit quaternions and the exact tracking certificates of `hyperworld/qtrack.py`.
//!
//! Elements are identified by rounding coordinates to 1e-6.  Distinct group elements are >= 0.3 apart and
//! round-off is ~1e-15, so the identification is unambiguous; statements here are float64 enumerations,
//! not machine-checked proofs (the Lean files are separate).

use crate::hc;
use crate::scan::{qconj, qmul};
use std::collections::{BTreeSet, HashMap, VecDeque};

pub type Q4 = [f64; 4];
pub const PHI: f64 = 1.618_033_988_749_895;
const KEY: f64 = 1e6;

pub fn key(q: &Q4) -> [i64; 4] {
    [
        (q[0] * KEY).round_ties_even() as i64,
        (q[1] * KEY).round_ties_even() as i64,
        (q[2] * KEY).round_ties_even() as i64,
        (q[3] * KEY).round_ties_even() as i64,
    ]
}

pub fn dot(a: &Q4, b: &Q4) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

pub fn quad10(q: &Q4) -> [f64; 10] {
    let mut o = [0.0; 10];
    hc::quad::<f64, 4>(q, &mut o);
    o
}

fn dist10(a: &[f64; 10], b: &[f64; 10]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Rotation angle (radians, in [0, pi]) between the SO(3) rotations of unit quaternions `p` and `q`.
pub fn rot_angle(p: &Q4, q: &Q4) -> f64 {
    2.0 * dot(p, q).abs().clamp(0.0, 1.0).acos()
}

pub struct QGroup {
    pub name: String,
    pub elems: Vec<Q4>,
    /// `mul[i * n + j]` is the index of `elems[i] * elems[j]`.
    pub mul: Vec<usize>,
    pub inv: Vec<usize>,
    pub neg: Vec<usize>,
    pub one: usize,
    index: HashMap<[i64; 4], usize>,
}

pub struct Quotient {
    /// Multiplication table of G/{+-1} on class ids, `mul[a * n + b]`.
    pub mul: Vec<usize>,
    pub one: usize,
    pub reps: Vec<usize>,
    pub cid: Vec<usize>,
    pub n: usize,
}

impl QGroup {
    pub fn order(&self) -> usize {
        self.elems.len()
    }
    pub fn m(&self, a: usize, b: usize) -> usize {
        self.mul[a * self.order() + b]
    }
    pub fn index_of(&self, q: &Q4) -> usize {
        self.index[&key(q)]
    }
    pub fn try_index_of(&self, q: &Q4) -> Option<usize> {
        self.index.get(&key(q)).copied()
    }

    pub fn is_abelian(&self) -> bool {
        let n = self.order();
        (0..n).all(|i| (0..n).all(|j| self.m(i, j) == self.m(j, i)))
    }

    pub fn center_order(&self) -> usize {
        let n = self.order();
        (0..n)
            .filter(|&i| (0..n).all(|j| self.m(i, j) == self.m(j, i)))
            .count()
    }

    pub fn orders(&self) -> Vec<usize> {
        (0..self.order())
            .map(|i| {
                let (mut x, mut n) = (i, 1);
                while x != self.one {
                    x = self.m(x, i);
                    n += 1;
                }
                n
            })
            .collect()
    }

    pub fn subgroup_closure(&self, idx: impl IntoIterator<Item = usize>) -> BTreeSet<usize> {
        let mut s: BTreeSet<usize> = std::iter::once(self.one).chain(idx).collect();
        let gens: Vec<usize> = s.iter().copied().collect();
        let mut frontier = gens.clone();
        while !frontier.is_empty() {
            let mut nxt = Vec::new();
            for &a in &frontier {
                for &g in &gens {
                    let c = self.m(a, g);
                    if s.insert(c) {
                        nxt.push(c);
                    }
                }
            }
            frontier = nxt;
        }
        s
    }

    pub fn derived_subgroup(&self, subset: &BTreeSet<usize>) -> BTreeSet<usize> {
        let mut comms = BTreeSet::new();
        for &a in subset {
            for &b in subset {
                comms.insert(self.m(self.m(a, b), self.m(self.inv[a], self.inv[b])));
            }
        }
        self.subgroup_closure(comms)
    }

    /// `(derived length if solvable else -1, is_perfect)`.
    pub fn derived_series_lengths(&self) -> (i32, bool) {
        let mut s: BTreeSet<usize> = (0..self.order()).collect();
        let perfect = self.derived_subgroup(&s) == s;
        let mut n = 0;
        while s.len() > 1 {
            let d = self.derived_subgroup(&s);
            if d == s {
                return (-1, perfect);
            }
            s = d;
            n += 1;
        }
        (n, perfect)
    }

    /// Classes mod {+-1}: class id per element and one representative per class.
    pub fn classes(&self) -> (Vec<usize>, Vec<usize>) {
        let mut cid = vec![usize::MAX; self.order()];
        let mut reps = Vec::new();
        for i in 0..self.order() {
            if cid[i] == usize::MAX {
                cid[i] = reps.len();
                cid[self.neg[i]] = reps.len();
                reps.push(i);
            }
        }
        (cid, reps)
    }

    pub fn quotient(&self) -> Quotient {
        let (cid, reps) = self.classes();
        let n = reps.len();
        let mut mul = vec![0; n * n];
        for (a, &ra) in reps.iter().enumerate() {
            for (b, &rb) in reps.iter().enumerate() {
                mul[a * n + b] = cid[self.m(ra, rb)];
            }
        }
        Quotient {
            mul,
            one: cid[self.one],
            reps,
            cid,
            n,
        }
    }

    pub fn protos(&self) -> Vec<Q4> {
        self.classes().1.iter().map(|&i| self.elems[i]).collect()
    }
}

pub fn generate(name: &str, gens: &[Q4]) -> QGroup {
    let one = [1.0, 0.0, 0.0, 0.0];
    let mut elems = vec![one];
    let mut index = HashMap::new();
    index.insert(key(&one), 0usize);
    let mut frontier = vec![0usize];
    while !frontier.is_empty() {
        let mut nxt = Vec::new();
        for &a in &frontier {
            for g in gens {
                let c = qmul(g, &elems[a]);
                let k = key(&c);
                if let std::collections::hash_map::Entry::Vacant(e) = index.entry(k) {
                    e.insert(elems.len());
                    elems.push(c);
                    nxt.push(elems.len() - 1);
                }
            }
        }
        assert!(
            elems.len() <= 5000,
            "{name}: group is not finite (or too large)"
        );
        frontier = nxt;
    }
    let n = elems.len();
    let mut mul = vec![0; n * n];
    for i in 0..n {
        for j in 0..n {
            mul[i * n + j] = index[&key(&qmul(&elems[i], &elems[j]))];
        }
    }
    let inv = (0..n).map(|i| index[&key(&qconj(&elems[i]))]).collect();
    let neg = (0..n)
        .map(|i| index[&key(&[-elems[i][0], -elems[i][1], -elems[i][2], -elems[i][3]])])
        .collect();
    QGroup {
        name: name.to_string(),
        elems,
        mul,
        inv,
        neg,
        one: 0,
        index,
    }
}

pub fn binary_group(name: &str) -> QGroup {
    let (i, j) = ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]);
    let h = [0.5, 0.5, 0.5, 0.5];
    let s2 = 1.0 / 2f64.sqrt();
    match name {
        "Q8" => generate(name, &[i, j]),
        "2T" => generate(name, &[i, j, h]),
        "2O" => generate(name, &[i, j, h, [s2, s2, 0.0, 0.0]]),
        "2I" => generate(name, &[h, [PHI / 2.0, 0.5 / PHI, 0.5, 0.0]]),
        _ if name.starts_with("Dic") => {
            let n: f64 = name[3..].parse().expect("DicN");
            let a = std::f64::consts::PI / n;
            generate(name, &[[a.cos(), a.sin(), 0.0, 0.0], j])
        }
        _ => panic!("unknown group {name}"),
    }
}

#[derive(Debug, Clone)]
pub struct Margin {
    pub classes: usize,
    pub min_readout_dist: f64,
    pub min_rotation_angle_deg: f64,
    pub decoding_radius_angle_deg: f64,
}

pub fn readout_margin(g: &QGroup) -> Margin {
    let protos = g.protos();
    let r: Vec<[f64; 10]> = protos.iter().map(quad10).collect();
    let (mut dmin, mut amin) = (f64::INFINITY, f64::INFINITY);
    for a in 0..protos.len() {
        for b in 0..protos.len() {
            if a != b {
                dmin = dmin.min(dist10(&r[a], &r[b]));
                amin = amin.min(rot_angle(&protos[a], &protos[b]));
            }
        }
    }
    Margin {
        classes: protos.len(),
        min_readout_dist: dmin,
        min_rotation_angle_deg: amin.to_degrees(),
        decoding_radius_angle_deg: amin.to_degrees() / 2.0,
    }
}

#[derive(Debug, Clone)]
pub struct Certificate {
    pub reachable_pairs: usize,
    pub bad_pairs: usize,
    pub exact_all_lengths: bool,
    pub max_bfs_depth: usize,
    pub pair_bound: usize,
}

/// Prop. 3(i): BFS over reachable `(Q, pi)` pairs of the product automaton (left action `state <- g * state`).
/// `tok_q[k]` is the element of `g` used by token `k`, `tok_target[k]` the target-group element,
/// `target_mul[a * m + b]` the target product table with `m` elements.
pub fn bfs_certificate(
    g: &QGroup,
    tok_q: &[usize],
    tok_target: &[usize],
    target_mul: &[usize],
    target_n: usize,
    target_one: usize,
    readout_ok: impl Fn(usize, usize) -> bool,
) -> Certificate {
    let start = (g.one, target_one);
    let mut depth: HashMap<(usize, usize), usize> = HashMap::new();
    depth.insert(start, 0);
    let mut dq = VecDeque::from([start]);
    let mut bad = 0;
    while let Some((q, p)) = dq.pop_front() {
        if !readout_ok(q, p) {
            bad += 1;
        }
        let d = depth[&(q, p)];
        for k in 0..tok_q.len() {
            let nxt = (g.m(tok_q[k], q), target_mul[tok_target[k] * target_n + p]);
            if let std::collections::hash_map::Entry::Vacant(e) = depth.entry(nxt) {
                e.insert(d + 1);
                dq.push_back(nxt);
            }
        }
    }
    let targets: BTreeSet<usize> = depth.keys().map(|&(_, p)| p).collect();
    Certificate {
        reachable_pairs: depth.len(),
        bad_pairs: bad,
        exact_all_lengths: bad == 0,
        max_bfs_depth: depth.values().copied().max().unwrap_or(0),
        pair_bound: g.order() * targets.len(),
    }
}

/// Nearest class prototype of `q` under the sign-blind readout (`argmax |<q, proto>|`).
pub fn snap_index(q: &Q4, protos: &[Q4]) -> usize {
    let mut best = (0, -1.0);
    for (i, p) in protos.iter().enumerate() {
        let d = dot(q, p).abs();
        if d > best.1 {
            best = (i, d);
        }
    }
    best.0
}

/// Nearest prototype in the quadratic readout space (the decoding used by the trained models).
pub fn readout_index(q: &Q4, protos10: &[[f64; 10]]) -> usize {
    let r = quad10(q);
    let mut best = (0, f64::INFINITY);
    for (i, p) in protos10.iter().enumerate() {
        let d = dist10(&r, p);
        if d < best.1 {
            best = (i, d);
        }
    }
    best.0
}
