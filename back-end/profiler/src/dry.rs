//! The chat's repetition guard (DRY, "Don't Repeat Yourself", as in llama.cpp and text-generation-webui), so that
//! `pack-answer --dry` and `pack-ifeval --dry` measure replies as the page writes them (`front-end/chat/dry.js` is
//! the same rule): a token that would continue a run of tokens the reply has already written loses
//! `multiplier · base^(run − allowed)` of its logit once the run is `allowed` tokens long. Only the reply's own tokens
//! count, and a run stops at a token holding a line break, colon, quote or asterisk.

use tokenizers::Tokenizer;

pub struct Dry {
    pub multiplier: f32,
    pub base: f32,
    pub allowed: usize,
    /// Only the last `range` tokens are searched, and a run is measured up to `longest`.
    pub range: usize,
    pub longest: usize,
    /// Whether each token ends a run.
    pub breakers: Vec<bool>,
}

impl Dry {
    /// The chat's settings (dry.js's `DRY`), with `tok`'s breakers.
    pub fn new(tok: &Tokenizer) -> Self {
        let n = tok.get_vocab_size(true);
        let breakers = (0..n as u32).map(|t| tok.decode(&[t], false).map(|s| s.contains(['\n', ':', '"', '*'])).unwrap_or(false)).collect();
        Self { multiplier: 0.8, base: 1.75, allowed: 2, range: 1024, longest: 64, breakers }
    }

    fn breaks(&self, t: u32) -> bool {
        self.breakers.get(t as usize).copied().unwrap_or(false)
    }

    /// How much each token's logit goes down after `seq` (the reply so far), as (token, penalty).
    pub fn penalties(&self, seq: &[u32]) -> Vec<(u32, f32)> {
        let n = seq.len();
        let mut out: Vec<(u32, f32)> = Vec::new();
        if n < self.allowed.max(1) || self.breaks(seq[n - 1]) {
            return out;
        }
        let from = n.saturating_sub(self.range);
        for j in (from..n - 1).rev() {
            if seq[j] != seq[n - 1] {
                continue;
            }
            let mut k = 0;
            while k < self.longest && j >= from + k && seq[j - k] == seq[n - 1 - k] && !self.breaks(seq[j - k]) {
                k += 1;
            }
            if k < self.allowed {
                continue;
            }
            let (next, p) = (seq[j + 1], self.multiplier * self.base.powi((k - self.allowed) as i32));
            match out.iter_mut().find(|x| x.0 == next) {
                Some(x) => x.1 = x.1.max(p),
                None => out.push((next, p)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dry(breakers: &[u32]) -> Dry {
        let mut b = vec![false; 200];
        for &t in breakers {
            b[t as usize] = true;
        }
        Dry { multiplier: 0.8, base: 1.75, allowed: 2, range: 1024, longest: 64, breakers: b }
    }

    #[test]
    fn penalises_repeats_as_the_page_does() {
        // The same cases as front-end/tests/unit/dry.test.mjs.
        let d = dry(&[]);
        assert_eq!(d.penalties(&[1, 2, 3, 9, 1, 2]), vec![(3, 0.8)]);
        let p = d.penalties(&[2, 3, 5, 1, 2, 3, 4, 1, 2, 3]);
        assert!(p.iter().any(|&(t, x)| t == 4 && (x - 0.8 * 1.75).abs() < 1e-6));
        assert!(p.iter().any(|&(t, x)| t == 5 && (x - 0.8).abs() < 1e-6));
        assert!(d.penalties(&[1, 2, 3, 4, 5]).is_empty());
        assert!(d.penalties(&[1, 2, 3, 9, 2]).is_empty());
        assert!(d.penalties(&[]).is_empty());
        let b = dry(&[7]);
        assert!(b.penalties(&[7, 1, 2, 7, 1]).is_empty());
        assert!(b.penalties(&[1, 2, 7, 1, 2, 7]).is_empty());
        assert_eq!(b.penalties(&[7, 1, 2, 3, 7, 1, 2]), vec![(3, 0.8)]);
        // A loop: going round again continues a run of six (0.8 · 1.75⁴ = 7.5).
        let p = d.penalties(&[5, 6, 5, 6, 5, 6, 5, 6]);
        assert!(p.iter().any(|&(t, x)| t == 5 && (x - 0.8 * 1.75f32.powi(4)).abs() < 1e-4));
    }
}
