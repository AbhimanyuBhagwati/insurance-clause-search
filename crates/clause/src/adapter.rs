//! Query-side linear adapter: q' = normalize(q + W q). Clause vectors never change, so the index is not rebuilt.
//! Trained with a softmax over every training clause and plain Adam, by hand, on the CPU.
use ragcore::simd::{dot_f32, normalize};
use rand::{seq::SliceRandom, SeedableRng};
use rayon::prelude::*;
pub struct Adapter {
    pub d: usize,
    pub w: Vec<f32>,
}
impl Adapter {
    pub fn apply(&self, q: &[f32]) -> Vec<f32> {
        let mut o: Vec<f32> = (0..self.d).map(|i| q[i] + dot_f32(&self.w[i * self.d..(i + 1) * self.d], q)).collect();
        normalize(&mut o);
        o
    }
    /// `pos[i]` lists every clause that is a right answer for query i; they all share the target mass.
    pub fn train(
        q: &[f32],
        d: usize,
        docs: &[f32],
        pos: &[Vec<usize>],
        epochs: usize,
        lr: f32,
        decay: f32,
        seed: u64,
        mut dev: impl FnMut(&Adapter) -> f64,
    ) -> (Adapter, f64, usize) {
        let (n, m) = (pos.len(), docs.len() / d);
        let mut a = Adapter { d, w: vec![0.0; d * d] };
        let (mut m1, mut m2) = (vec![0f32; d * d], vec![0f32; d * d]);
        let tau = 0.03f32;
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut ord: Vec<usize> = (0..n).collect();
        let mut best = (dev(&a), a.w.clone(), 0);
        let mut t = 0i32;
        for ep in 1..=epochs {
            ord.shuffle(&mut r);
            for b in ord.chunks(64) {
                t += 1;
                let g = b
                    .par_iter()
                    .map(|&i| {
                        let x = &q[i * d..(i + 1) * d];
                        let mut u: Vec<f32> = (0..d).map(|k| x[k] + dot_f32(&a.w[k * d..(k + 1) * d], x)).collect();
                        let nrm = dot_f32(&u, &u).sqrt();
                        u.iter_mut().for_each(|v| *v /= nrm);
                        let s: Vec<f32> = (0..m).map(|j| dot_f32(&u, &docs[j * d..(j + 1) * d]) / tau).collect();
                        let mx = s.iter().copied().fold(f32::MIN, f32::max);
                        let z: f32 = s.iter().map(|v| (v - mx).exp()).sum();
                        let mut gu = vec![0f32; d];
                        for j in 0..m {
                            let p = (s[j] - mx).exp() / z;
                            if p > 1e-6 {
                                let c = p / tau;
                                for k in 0..d {
                                    gu[k] += c * docs[j * d + k];
                                }
                            }
                        }
                        let c = 1.0 / (tau * pos[i].len() as f32);
                        for &j in &pos[i] {
                            for k in 0..d {
                                gu[k] -= c * docs[j * d + k];
                            }
                        }
                        let pr = dot_f32(&gu, &u);
                        for k in 0..d {
                            gu[k] = (gu[k] - pr * u[k]) / nrm;
                        }
                        (gu, i)
                    })
                    .fold(
                        || vec![0f32; d * d],
                        |mut g, (gu, i)| {
                            let x = &q[i * d..(i + 1) * d];
                            for k in 0..d {
                                for l in 0..d {
                                    g[k * d + l] += gu[k] * x[l];
                                }
                            }
                            g
                        },
                    )
                    .reduce(
                        || vec![0f32; d * d],
                        |mut a, b| {
                            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                            a
                        },
                    );
                let k = 1.0 / b.len() as f32;
                let (c1, c2) = (1.0 - 0.9f32.powi(t), 1.0 - 0.999f32.powi(t));
                a.w.par_iter_mut().zip(&mut m1).zip(&mut m2).zip(&g).for_each(|(((w, x), y), g)| {
                    let g = g * k + decay * *w;
                    *x = 0.9 * *x + 0.1 * g;
                    *y = 0.999 * *y + 0.001 * g * g;
                    *w -= lr * (*x / c1) / ((*y / c2).sqrt() + 1e-8);
                });
            }
            let v = dev(&a);
            if v > best.0 {
                best = (v, a.w.clone(), ep);
            }
        }
        a.w = best.1;
        (a, best.0, best.2)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    /// The adapter must be able to undo a fixed rotation between query space and clause space.
    #[test]
    fn learns_a_permutation() {
        let d = 16;
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let mut docs: Vec<f32> = (0..800 * d).map(|_| r.random::<f32>() - 0.5).collect();
        docs.chunks_mut(d).for_each(normalize);
        let q: Vec<f32> = docs
            .chunks(d)
            .flat_map(|x| {
                let mut y = x.to_vec();
                y.rotate_left(1);
                y
            })
            .collect();
        let pos: Vec<Vec<usize>> = (0..800).map(|i| vec![i]).collect();
        let acc = |a: &Adapter, from: usize| {
            (from..800)
                .filter(|i| {
                    let v = a.apply(&q[i * d..(i + 1) * d]);
                    (0..800).max_by(|x, y| {
                        dot_f32(&v, &docs[x * d..(x + 1) * d]).total_cmp(&dot_f32(&v, &docs[y * d..(y + 1) * d]))
                    }) == Some(*i)
                })
                .count() as f64
                / (800 - from) as f64
        };
        let z = Adapter { d, w: vec![0.0; d * d] };
        let (a, _, _) = Adapter::train(&q[..600 * d], d, &docs, &pos[..600], 60, 0.01, 0.0, 1, |a| acc(a, 0));
        assert!(acc(&z, 600) < 0.2);
        assert!(acc(&a, 600) > 0.97, "{}", acc(&a, 600));
    }
}
