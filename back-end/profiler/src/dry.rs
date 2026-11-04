//! The chat's repetition guard (DRY, "Don't Repeat Yourself", as in llama.cpp and text-generation-webui), so that
//! `pack-answer --dry` and `pack-ifeval --dry` measure replies as the page writes them (`front-end/chat/dry.js` is
//! the same rule): a token that would continue a run of tokens the reply has already written loses
//! `multiplier · base^(run − allowed)` of its logit once the run is `allowed` tokens long. Only the reply's own tokens
//! count, and a run stops at a token holding a line break, colon, quote or asterisk. Inside a fenced code block (an odd
//! number of ``` written so far) only runs of `code_allowed` tokens are penalised, line breaks and all: code repeats
//! its names on purpose, and with the guard as for prose the packages bent them away from themselves
//! (`document.getElement_byId`, `canvas.getContext '2d'`, `ball.Radius`; docs/packages.md, *The repetition guard and
//! code*), while a loop of whole lines still stops.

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
    /// The text of each token that has a backtick in it (for `in_code`).
    pub ticks: std::collections::HashMap<u32, String>,
    /// Inside a code block, only runs this long or longer, line breaks and all: a loop of whole lines is stopped,
    /// a name written again isn't.
    pub code_allowed: usize,
}

impl Dry {
    /// The chat's settings (dry.js's `DRY`), with `tok`'s breakers.
    pub fn new(tok: &Tokenizer) -> Self {
        let n = tok.get_vocab_size(true);
        let text: Vec<String> = (0..n as u32).map(|t| tok.decode(&[t], false).unwrap_or_default()).collect();
        let breakers = text.iter().map(|s| s.contains(['\n', ':', '"', '*'])).collect();
        let ticks = text.into_iter().enumerate().filter(|(_, s)| s.contains('`')).map(|(t, s)| (t as u32, s)).collect();
        Self { multiplier: 0.8, base: 1.75, allowed: 2, range: 1024, longest: 64, breakers, ticks, code_allowed: 32 }
    }

    /// Whether `seq` ends inside a fenced code block: ``` written an odd number of times (counted as a regex finds
    /// them, left to right without overlapping, as dry.js's `inCode` does on the text).
    pub fn in_code(&self, seq: &[u32]) -> bool {
        let (mut inside, mut run) = (false, 0);
        for t in seq {
            let Some(s) = self.ticks.get(t) else {
                run = 0;
                continue;
            };
            for c in s.chars() {
                if c != '`' {
                    run = 0;
                } else if run == 2 {
                    (inside, run) = (!inside, 0);
                } else {
                    run += 1;
                }
            }
        }
        inside
    }

    fn breaks(&self, t: u32) -> bool {
        self.breakers.get(t as usize).copied().unwrap_or(false)
    }

    /// How much each token's logit goes down after `seq` (the reply so far), as (token, penalty).
    pub fn penalties(&self, seq: &[u32]) -> Vec<(u32, f32)> {
        if self.in_code(seq) {
            self.runs(seq, self.code_allowed, false)
        } else {
            self.runs(seq, self.allowed, true)
        }
    }

    /// The penalties for runs of `allowed` tokens or more, cut at breakers where `breakers`.
    fn runs(&self, seq: &[u32], allowed: usize, breakers: bool) -> Vec<(u32, f32)> {
        let n = seq.len();
        let mut out: Vec<(u32, f32)> = Vec::new();
        let breaks = |t: u32| breakers && self.breaks(t);
        if n < allowed.max(1) || breaks(seq[n - 1]) {
            return out;
        }
        let from = n.saturating_sub(self.range);
        for j in (from..n - 1).rev() {
            if seq[j] != seq[n - 1] {
                continue;
            }
            let mut k = 0;
            while k < self.longest && j >= from + k && seq[j - k] == seq[n - 1 - k] && !breaks(seq[j - k]) {
                k += 1;
            }
            if k < allowed {
                continue;
            }
            let (next, p) = (seq[j + 1], self.multiplier * self.base.powi((k - allowed) as i32));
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
        Dry { multiplier: 0.8, base: 1.75, allowed: 2, range: 1024, longest: 64, breakers: b, ticks: Default::default(), code_allowed: 4 }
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

    #[test]
    fn code_blocks_guard_only_long_runs() {
        // The same cases as dry.test.mjs: 50 is ```, 51 is ``, 52 is `, 53 is "```html"; 7 a line break; inside a
        // code block here, runs of 4 (code_allowed) and longer.
        let mut d = dry(&[7]);
        d.ticks = [(50, "```"), (51, "``"), (52, "`"), (53, "```html")].into_iter().map(|(t, s)| (t, s.to_string())).collect();
        let rep = [1, 2, 3, 9, 1, 2];
        assert!(!d.penalties(&rep).is_empty());
        assert!(d.penalties(&[[50].as_slice(), &rep].concat()).is_empty());
        assert!(d.penalties(&[[53].as_slice(), &rep].concat()).is_empty());
        // Closed again: the guard is back.
        assert!(!d.penalties(&[[53, 4, 50].as_slice(), &rep].concat()).is_empty());
        // A run of 4 across a line break is a loop inside code: 1 7 2 3, then 1 7 2 3 again, penalises 9.
        assert_eq!(d.penalties(&[53, 1, 7, 2, 3, 9, 1, 7, 2, 3]), vec![(9, 0.8)]);
        assert!(d.penalties(&[53, 1, 7, 2, 9, 1, 7, 2]).is_empty());
        // A fence in pieces (`` then `), but not with a token between them.
        assert!(d.in_code(&[51, 52]) && !d.in_code(&[51, 4, 52]));
        // Counted as a regex finds them: four or five backticks are one fence, six are two.
        assert!(d.in_code(&[52, 52, 52, 52]) && d.in_code(&[52, 51, 52, 52]) && !d.in_code(&[52, 52, 52, 52, 52, 52]));
    }
}
