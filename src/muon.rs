//! Muon (Jordan et al., 2024) for weight matrices: momentum SGD whose update is replaced by the nearest
//! semi-orthogonal matrix (every singular value set to 1), so no direction of a matrix's update dominates the
//! others. That nearest matrix is the polar factor `U·Vᵀ` of the update `U·S·Vᵀ`, worked out with a few odd
//! matrix polynomials `aX + bX³ + cX⁵` that push every singular value towards 1. The coefficients are Polar
//! Express's (Amsel, Persson, Musco & Gower, 2025): each step's polynomial is the minimax-optimal one for the
//! interval the singular values are known to lie in after the steps before it, so 5 steps take every singular value
//! in [0.001, 1] to within 15% of 1 (the usual fixed Newton–Schulz polynomial leaves some at 0.47).
//!
//! The update is scaled by `0.2·√max(rows, cols)`, as in Moonshot's "Muon is Scalable for LLM Training" (2025),
//! which matches AdamW's typical update size: the same learning rate and weight decay then suit both, and the
//! vectors and embeddings that Muon doesn't apply to can stay on AdamW.

use candle_core::backprop::GradStore;
use candle_core::{DType, Result, Tensor, Var};

/// Polar Express's (a, b, c) for 5 steps from singular values in [0.001, 1], with its safety margin built in.
pub const POLAR_EXPRESS: [(f64, f64, f64); 5] = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
];

/// The polar factor of `g` `[rows, cols]` (approximately: its singular values all near 1), in f32.
pub fn orthogonalize(g: &Tensor) -> Result<Tensor> {
    let (r, c) = g.dims2()?;
    // Work on the wide way round, so X·Xᵀ is the smaller square.
    let tall = r > c;
    let x = g.to_dtype(DType::F32)?;
    let mut x = if tall { x.t()?.contiguous()? } else { x.contiguous()? };
    // The Frobenius norm bounds the largest singular value, so this puts them all in [0, 1].
    let norm = x.sqr()?.sum_all()?.sqrt()?;
    x = x.broadcast_div(&((norm * 1.01)? + 1e-7)?)?;
    for (a, b, c) in POLAR_EXPRESS {
        let xx = x.matmul(&x.t()?)?;
        let poly = ((&xx * b)? + (xx.matmul(&xx)? * c)?)?;
        x = ((&x * a)? + poly.matmul(&x)?)?;
    }
    if tall { x.t()?.contiguous() } else { Ok(x) }
}

/// Muon over a set of 2-D variables, with Nesterov momentum and decoupled weight decay.
pub struct Muon {
    /// Each variable and its momentum.
    vars: Vec<(Var, Tensor)>,
    pub lr: f64,
    pub momentum: f64,
    pub weight_decay: f64,
}

impl Muon {
    pub fn new(vars: Vec<Var>, lr: f64, weight_decay: f64) -> Result<Self> {
        let vars = vars
            .into_iter()
            .map(|v| {
                if v.rank() != 2 {
                    candle_core::bail!("Muon only updates matrices, not a tensor of shape {:?}", v.shape());
                }
                let m = Tensor::zeros(v.shape(), DType::F32, v.device())?;
                Ok((v, m))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { vars, lr, momentum: 0.95, weight_decay })
    }

    /// How many matrices it updates.
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    pub fn step(&mut self, grads: &GradStore) -> Result<()> {
        for (v, m) in self.vars.iter_mut() {
            let Some(g) = grads.get(v.as_tensor()) else { continue };
            let g = g.to_dtype(DType::F32)?;
            *m = ((&*m * self.momentum)? + &g)?.detach();
            let update = orthogonalize(&(&g + (&*m * self.momentum)?)?)?;
            let (r, c) = update.dims2()?;
            let scale = 0.2 * (r.max(c) as f64).sqrt();
            let w = v.as_tensor().detach().to_dtype(DType::F32)?;
            let next = ((w * (1.0 - self.lr * self.weight_decay))? - (update * (self.lr * scale))?)?;
            v.set(&next.to_dtype(v.dtype())?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// The five polynomials take every singular value in [0.001, 1] (after the 1.01 margin) to within 15% of 1.
    #[test]
    fn polar_express_brings_singular_values_near_one() {
        for i in 0..=3000 {
            let s0 = 10f64.powf(-3.0 + 3.0 * i as f64 / 3000.0) / 1.01;
            let s = POLAR_EXPRESS.iter().fold(s0, |s, (a, b, c)| a * s + b * s.powi(3) + c * s.powi(5));
            assert!((0.85..1.15).contains(&s), "{s0} -> {s}");
        }
    }

    #[test]
    fn orthogonalized_matrix_has_orthonormal_rows() {
        let dev = Device::Cpu;
        for (r, c) in [(16, 48), (48, 16), (32, 32)] {
            // Unevenly scaled columns, so the singular values are spread out.
            let scale = Tensor::from_vec((0..c).map(|j| 0.05 + j as f32 / c as f32).collect::<Vec<_>>(), (1, c), &dev).unwrap();
            let g = Tensor::randn(0f32, 1.0, (r, c), &dev).unwrap().broadcast_mul(&scale).unwrap();
            let o = orthogonalize(&g).unwrap();
            assert_eq!(o.dims2().unwrap(), (r, c));
            // The smaller Gram matrix is close to the identity: its eigenvalues are the squared singular values.
            let gram = if r <= c { o.matmul(&o.t().unwrap()).unwrap() } else { o.t().unwrap().matmul(&o).unwrap() };
            let n = r.min(c);
            let diag = gram.to_vec2::<f32>().unwrap();
            for (i, row) in diag.iter().enumerate() {
                assert!((row[i] - 1.0).abs() < 0.3, "{r}x{c}: diagonal {}", row[i]);
            }
            let off = (gram - Tensor::eye(n, DType::F32, &dev).unwrap()).unwrap().sqr().unwrap().mean_all().unwrap().to_scalar::<f32>().unwrap().sqrt();
            assert!(off < 0.15, "{r}x{c}: rms distance from the identity {off}");
            // It points the same way as the matrix it came from.
            assert!((o * &g).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() > 0.0);
        }
    }

    #[test]
    fn muon_minimises_a_matrix_loss() {
        let dev = Device::Cpu;
        let target = Tensor::randn(0f32, 1.0, (8, 24), &dev).unwrap();
        let w = Var::zeros((8, 24), DType::F32, &dev).unwrap();
        let mut opt = Muon::new(vec![w.clone()], 0.02, 0.0).unwrap();
        let loss = |w: &Var| (w.as_tensor() - &target).unwrap().sqr().unwrap().mean_all().unwrap();
        let before = loss(&w).to_scalar::<f32>().unwrap();
        // Every update has the same size whatever the gradient's, so it settles only as the learning rate decays.
        for i in 0..300 {
            opt.lr = 0.05 * (1.0 - i as f64 / 300.0);
            let g = loss(&w).backward().unwrap();
            opt.step(&g).unwrap();
        }
        let after = loss(&w).to_scalar::<f32>().unwrap();
        assert!(after < 0.01 * before, "{before} -> {after}");
        assert!(Muon::new(vec![Var::zeros(5, DType::F32, &dev).unwrap()], 0.02, 0.0).is_err());
    }
}
