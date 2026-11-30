//! Single-qubit circuits as quaternion words: the SU(2) dictionary, noise, error horizon, chunked snapping,
//! the Clifford+T eps-net and randomized benchmarking (`hyperworld/qubit.py` + e4-e8 of `run_symmetry_in_time.py`).
//!
//! Dictionary: `q = w + x i + y j + z k  <->  U(q) = w I - i (x sx + y sy + z sz)`; a gate is a rotation by `theta`
//! about the unit axis `n`, `q = cos(theta/2) + sin(theta/2) n`; the Born probability of `|0>` is `w^2 + z^2`;
//! the global phase of a state vector is the sign of `q`, which the quadratic readout `q q^T` cannot see.

use crate::group::*;
use crate::real::Real;
use crate::rng::Rng;
use crate::scan::{self, ScanOpts, Shape, qconj, qmul};
use rayon::prelude::*;
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

pub const SQ2: f64 = std::f64::consts::FRAC_1_SQRT_2;

pub fn gate(name: &str) -> Q4 {
    let (c8, s8) = (
        (std::f64::consts::PI / 8.0).cos(),
        (std::f64::consts::PI / 8.0).sin(),
    );
    let (c4, s4) = (
        (std::f64::consts::PI / 4.0).cos(),
        (std::f64::consts::PI / 4.0).sin(),
    );
    match name {
        "H" => [0.0, SQ2, 0.0, SQ2],
        "S" => [c4, 0.0, 0.0, s4],
        "T" => [c8, 0.0, 0.0, s8],
        "Tdg" => [c8, 0.0, 0.0, -s8],
        _ => panic!("unknown gate {name}"),
    }
}

// ------------------------------------------------------------------------------- complex 2x2 dictionary

#[derive(Clone, Copy, Debug, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const fn new(re: f64, im: f64) -> Self {
        C64 { re, im }
    }
    fn mul(self, o: C64) -> C64 {
        C64::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn add(self, o: C64) -> C64 {
        C64::new(self.re + o.re, self.im + o.im)
    }
    fn conj(self) -> C64 {
        C64::new(self.re, -self.im)
    }
}

pub type Mat2 = [[C64; 2]; 2];

/// `U(q) = w I - i (x sx + y sy + z sz)`.
pub fn su2(q: &Q4) -> Mat2 {
    let [w, x, y, z] = *q;
    [
        [C64::new(w, -z), C64::new(-y, -x)],
        [C64::new(y, -x), C64::new(w, z)],
    ]
}

pub fn mat_mul(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut o = [[C64::default(); 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            o[i][j] = a[i][0].mul(b[0][j]).add(a[i][1].mul(b[1][j]));
        }
    }
    o
}

/// Bloch vector of `U(q)|0>`: third column of the rotation matrix of `q`.
pub fn bloch(q: &Q4) -> [f64; 3] {
    let [w, x, y, z] = *q;
    [
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        w * w + z * z - x * x - y * y,
    ]
}

/// Bloch vector from the state `U|0>` computed with complex matrices (independent of the quaternion formula).
pub fn bloch_from_matrix(u: &Mat2) -> [f64; 3] {
    let (a, b) = (u[0][0], u[1][0]);
    let ab = a.conj().mul(b);
    [
        2.0 * ab.re,
        2.0 * ab.im,
        a.re * a.re + a.im * a.im - b.re * b.re - b.im * b.im,
    ]
}

pub fn born_p0(q: &Q4) -> f64 {
    q[0] * q[0] + q[3] * q[3]
}

pub fn axis_angle(axis: [f64; 3], angle_deg: f64) -> Q4 {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let h = angle_deg.to_radians() / 2.0;
    [
        h.cos(),
        h.sin() * axis[0] / n,
        h.sin() * axis[1] / n,
        h.sin() * axis[2] / n,
    ]
}

/// Quaternion of the rotation vector `v` (angle |v|, axis v/|v|); exact at `v = 0`.
pub fn exp_rot(v: [f64; 3]) -> Q4 {
    let a = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let s = if a < 1e-12 {
        0.5 - a * a / 48.0
    } else {
        (a / 2.0).sin() / a
    };
    [(a / 2.0).cos(), s * v[0], s * v[1], s * v[2]]
}

pub fn clifford_group() -> QGroup {
    generate("Clifford", &[gate("H"), gate("S")])
}

/// Half the minimal chordal distance between distinct classes mod sign: the decoding radius `r`.
pub fn chord_radius(g: &QGroup) -> f64 {
    let p = g.protos();
    let mut c: f64 = -1.0;
    for a in 0..p.len() {
        for b in 0..p.len() {
            if a != b {
                c = c.max(dot(&p[a], &p[b]).abs());
            }
        }
    }
    0.5 * (2.0 - 2.0 * c).sqrt()
}

/// Euclidean distance between a unit quaternion and itself rotated by `eps`: `2 sin(eps/4)`.
pub fn chord_per_gate(eps_rad: f64) -> f64 {
    2.0 * (eps_rad / 4.0).sin()
}

// ------------------------------------------------------------------------------------ noise and horizon

#[derive(Clone, Copy, Debug)]
pub enum Noise {
    /// Random axis per gate.
    Iid,
    /// The same axis for every gate.
    Coherent([f64; 3]),
}

fn rand_unit3(rng: &mut Rng) -> [f64; 3] {
    let v = [rng.normal(), rng.normal(), rng.normal()];
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// `a = exp(delta) * g` with `|delta| = eps` rad.
pub fn noisy_gate(ideal: &Q4, eps: f64, model: Noise, rng: &mut Rng) -> Q4 {
    let u = match model {
        Noise::Iid => rand_unit3(rng),
        Noise::Coherent(a) => {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            [a[0] / n, a[1] / n, a[2] / n]
        }
    };
    qmul(&exp_rot([eps * u[0], eps * u[1], eps * u[2]]), ideal)
}

#[derive(Debug, Clone)]
pub struct HorizonRow {
    pub median_first_failure: f64,
    pub min_first_failure: usize,
    pub max_err_over_bound: f64,
    pub fraction_never_failed: f64,
    pub t_max: usize,
}

/// Mean / max chordal error vs time for random Clifford words (`repeat_gate = None`) or the worst case `gate^T`.
pub fn horizon(
    g: &QGroup,
    eps: f64,
    t_max: usize,
    batch: usize,
    model: Noise,
    seed: u64,
    repeat_gate: Option<&str>,
) -> HorizonRow {
    let protos = g.protos();
    let gens = [gate("H"), gate("S")];
    let c = chord_per_gate(eps);
    let per: Vec<(usize, f64)> = (0..batch)
        .into_par_iter()
        .map(|b| {
            let mut rng = Rng::fork(seed, b as u64);
            let (mut pi, mut pn) = ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
            let (mut first, mut worst) = (t_max + 1, 0.0f64);
            for t in 1..=t_max {
                let ideal = match repeat_gate {
                    Some(n) => gate(n),
                    None => gens[rng.below(2)],
                };
                let noisy = noisy_gate(&ideal, eps, model, &mut rng);
                pi = qmul(&ideal, &pi);
                pn = qmul(&noisy, &pn);
                if first > t_max && snap_index(&pi, &protos) != snap_index(&pn, &protos) {
                    first = t;
                }
                let s = if dot(&pn, &pi) < 0.0 { -1.0 } else { 1.0 };
                let e = ((pn[0] - s * pi[0]).powi(2)
                    + (pn[1] - s * pi[1]).powi(2)
                    + (pn[2] - s * pi[2]).powi(2)
                    + (pn[3] - s * pi[3]).powi(2))
                .sqrt();
                worst = worst.max(e / (t as f64 * c));
            }
            (first, worst)
        })
        .collect();
    let mut firsts: Vec<usize> = per.iter().map(|p| p.0).collect();
    firsts.sort_unstable();
    let median = if batch % 2 == 1 {
        firsts[batch / 2] as f64
    } else {
        (firsts[batch / 2 - 1] + firsts[batch / 2]) as f64 / 2.0
    };
    HorizonRow {
        median_first_failure: median,
        min_first_failure: firsts[0],
        max_err_over_bound: per.iter().map(|p| p.1).fold(0.0, f64::max),
        fraction_never_failed: per.iter().filter(|p| p.0 > t_max).count() as f64 / batch as f64,
        t_max,
    }
}

#[derive(Debug, Clone)]
pub struct SnapRow {
    pub chunk: usize,
    pub boundaries: usize,
    pub wrong_boundaries: usize,
    pub fraction_sequences_with_any_error: f64,
    pub guaranteed_by_theory: bool,
    pub sequential_depth: usize,
    pub parallel_depth_per_chunk: u32,
}

/// Chunked scan with a group snap at each chunk boundary: inside a chunk the product is a plain associative
/// reduction (O(log chunk) depth on a parallel machine), between chunks the state snaps to the nearest group element.
#[allow(clippy::too_many_arguments)]
pub fn chunk_snap(
    g: &QGroup,
    eps: f64,
    t: usize,
    batch: usize,
    chunk: usize,
    worst_case_s: bool,
    seed: u64,
) -> SnapRow {
    assert!(chunk.is_power_of_two());
    let protos = g.protos();
    let gens = [gate("H"), gate("S")];
    let (r, c) = (chord_radius(g), chord_per_gate(eps));
    let nc = t / chunk;
    let wrong: Vec<usize> = (0..batch)
        .into_par_iter()
        .map(|b| {
            let mut rng = Rng::fork(seed, b as u64);
            let (mut si, mut sn) = ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
            let mut wrong = 0;
            for _ in 0..nc {
                let (mut pi, mut pn) = ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
                for _ in 0..chunk {
                    let (ideal, model) = if worst_case_s {
                        (gate("S"), Noise::Coherent([0.0, 0.0, 1.0]))
                    } else {
                        (gens[rng.below(2)], Noise::Iid)
                    };
                    let noisy = noisy_gate(&ideal, eps, model, &mut rng);
                    pi = qmul(&ideal, &pi);
                    pn = qmul(&noisy, &pn);
                }
                si = qmul(&pi, &si);
                sn = qmul(&pn, &sn);
                let (ii, nn) = (snap_index(&si, &protos), snap_index(&sn, &protos));
                si = protos[ii];
                sn = protos[nn];
                wrong += (ii != nn) as usize;
            }
            wrong
        })
        .collect();
    SnapRow {
        chunk,
        boundaries: batch * nc,
        wrong_boundaries: wrong.iter().sum(),
        fraction_sequences_with_any_error: wrong.iter().filter(|&&w| w > 0).count() as f64
            / batch as f64,
        guaranteed_by_theory: (chunk as f64) * c < r,
        sequential_depth: nc,
        parallel_depth_per_chunk: chunk.ilog2(),
    }
}

// --------------------------------------------------------------------------------- Clifford+T eps-net

/// Multiplicative hash for small integer keys (the std SipHash dominates the net construction otherwise).
#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for ch in bytes.chunks(8) {
            let mut v = 0u64;
            for (i, b) in ch.iter().enumerate() {
                v |= (*b as u64) << (8 * i);
            }
            self.write_u64(v);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type Fx = BuildHasherDefault<FxHasher>;

fn canon(mut q: Q4) -> Q4 {
    let first = q.iter().position(|v| v.abs() > 1e-7).unwrap_or(0);
    if q[first] < 0.0 {
        q.iter_mut().for_each(|v| *v = -*v);
    }
    q
}

/// BFS over distinct SU(2)/{+-1} elements reachable with at most L gates from `gens`.
/// Returns the cumulative size per length (index = length) and all net elements in discovery order.
pub fn eps_net(max_len: usize, gens: &[&str], cap: usize) -> (Vec<usize>, Vec<Q4>) {
    let g: Vec<Q4> = gens.iter().map(|n| gate(n)).collect();
    let start = canon([1.0, 0.0, 0.0, 0.0]);
    let mut keys: HashSet<[i64; 4], Fx> = HashSet::default();
    keys.insert(key(&start));
    let mut all = vec![start];
    let mut sizes = vec![1usize];
    let mut frontier = vec![start];
    for _ in 0..max_len {
        let cand: Vec<(Q4, [i64; 4])> = frontier
            .par_iter()
            .flat_map_iter(|f| {
                g.iter().map(move |gq| {
                    let q = canon(qmul(gq, f));
                    (q, key(&q))
                })
            })
            .collect();
        let mut nxt = Vec::new();
        for (q, k) in cand {
            if keys.insert(k) {
                nxt.push(q);
            }
        }
        all.extend_from_slice(&nxt);
        sizes.push(sizes[sizes.len() - 1] + nxt.len());
        frontier = nxt;
        if sizes[sizes.len() - 1] > cap {
            break;
        }
    }
    (sizes, all)
}

/// Structure-of-arrays copy of a net, so the nearest-element search vectorises.
pub struct NetSoA<R: Real> {
    w: Vec<R>,
    x: Vec<R>,
    y: Vec<R>,
    z: Vec<R>,
}

impl<R: Real> NetSoA<R> {
    pub fn new(net: &[Q4]) -> Self {
        let col = |i: usize| net.iter().map(|q| R::from_f64(q[i])).collect();
        NetSoA {
            w: col(0),
            x: col(1),
            y: col(2),
            z: col(3),
        }
    }

    /// `max_i |<t, net_i>|`
    pub fn max_abs_dot(&self, t: &Q4) -> R {
        const L: usize = 8;
        let (t0, t1, t2, t3) = (
            R::from_f64(t[0]),
            R::from_f64(t[1]),
            R::from_f64(t[2]),
            R::from_f64(t[3]),
        );
        let n = self.w.len();
        let mut best = [R::ZERO; L];
        let main = n / L * L;
        for c in (0..main).step_by(L) {
            let (w, x, y, z) = (
                &self.w[c..c + L],
                &self.x[c..c + L],
                &self.y[c..c + L],
                &self.z[c..c + L],
            );
            for l in 0..L {
                let d = (t0 * w[l] + t1 * x[l] + t2 * y[l] + t3 * z[l]).abs();
                if d > best[l] {
                    best[l] = d;
                }
            }
        }
        let mut m = best.iter().fold(R::ZERO, |a, &b| if b > a { b } else { a });
        for i in main..n {
            let d = (t0 * self.w[i] + t1 * self.x[i] + t2 * self.y[i] + t3 * self.z[i]).abs();
            if d > m {
                m = d;
            }
        }
        m
    }
}

/// Rotation-angle distance (degrees) from every target to its nearest net element (brute force).
pub fn net_error<R: Real>(net: &NetSoA<R>, targets: &[Q4]) -> Vec<f64> {
    targets
        .par_iter()
        .map(|t| {
            let c = net.max_abs_dot(t).to_f64().min(1.0);
            (2.0 * c.acos()).to_degrees()
        })
        .collect()
}

pub fn haar_su2(n: usize, rng: &mut Rng) -> Vec<Q4> {
    (0..n)
        .map(|_| {
            let q = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
            let nn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            [q[0] / nn, q[1] / nn, q[2] / nn, q[3] / nn]
        })
        .collect()
}

// ------------------------------------------------------------------------- randomized benchmarking

/// Survival `P(0)` after `m = 1..T` noisy random Cliffords followed by one noisy recovery gate, averaged over
/// `batch` sequences; every `m` comes from one prefix-product scan per sequence.
pub fn rb_survival<R: Real>(
    g: &QGroup,
    eps: f64,
    batch: usize,
    t: usize,
    seed: u64,
    opts: ScanOpts,
) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let noise = |rng: &mut Rng| -> Q4 {
        let u = rand_unit3(rng);
        let (c, s) = ((eps / 2.0).cos(), (eps / 2.0).sin());
        [c, s * u[0], s * u[1], s * u[2]]
    };
    let n = batch * t;
    let mut ideal = vec![R::ZERO; n * 4];
    let mut noisy = vec![R::ZERO; n * 4];
    for i in 0..n {
        let q = g.elems[rng.below(g.order())];
        let nq = qmul(&noise(&mut rng), &q);
        for j in 0..4 {
            ideal[i * 4 + j] = R::from_f64(q[j]);
            noisy[i * 4 + j] = R::from_f64(nq[j]);
        }
    }
    let shape = Shape::new(batch, t, 1);
    let p_ideal = scan::prefix_product(&ideal, shape, opts);
    let p_noisy = scan::prefix_product(&noisy, shape, opts);
    let mut p0 = vec![0.0f64; t];
    let rec_noise: Vec<Q4> = (0..n).map(|_| noise(&mut rng)).collect();
    for b in 0..batch {
        for m in 0..t {
            let i = (b * t + m) * 4;
            let pi: [R; 4] = [p_ideal[i], p_ideal[i + 1], p_ideal[i + 2], p_ideal[i + 3]];
            let pn: [R; 4] = [p_noisy[i], p_noisy[i + 1], p_noisy[i + 2], p_noisy[i + 3]];
            let rn = rec_noise[b * t + m].map(R::from_f64);
            let f = qmul(&qmul(&rn, &qconj(&pi)), &pn);
            p0[m] += (f[0] * f[0] + f[3] * f[3]).to_f64();
        }
    }
    p0.iter_mut().for_each(|v| *v /= batch as f64);
    p0
}
