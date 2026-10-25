//! A word trigram model pruned to a byte budget: the baseline a tiny neural predictor has to beat.
//!
//! Words are runs of letters. For every kept context (two previous words, or one) only the three most frequent
//! next words are stored, since three suggestions is all it has to give; prediction backs off from the
//! trigram context to the bigram context to the most frequent words overall. The size counts what a compact
//! file would hold: the word list (bytes plus a separator), 2-byte word ids, and per context its key plus
//! three ids.

use std::collections::HashMap;

/// Letter runs in `text`, in order.
pub fn words(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match (c.is_alphabetic(), start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push(&text[s..i]);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out
}

pub struct Trigram {
    words: Vec<String>,
    index: HashMap<String, u16>,
    uni: Vec<u16>,
    bi: HashMap<u16, Vec<u16>>,
    tri: HashMap<(u16, u16), Vec<u16>>,
    pub bytes: usize,
}

/// The three most frequent keys of `counts`, most frequent first (ties broken by key, for determinism).
fn top3(counts: &HashMap<u16, u32>) -> Vec<u16> {
    let mut v: Vec<(u16, u32)> = counts.iter().map(|(&k, &c)| (k, c)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.into_iter().take(3).map(|x| x.0).collect()
}

impl Trigram {
    /// Builds from `texts`, keeping as much as fits in `budget` bytes: a quarter for the word list, the rest for
    /// contexts, most frequent contexts first.
    pub fn build(texts: &[&str], budget: usize) -> Self {
        let seqs: Vec<Vec<&str>> = texts.iter().map(|t| words(t)).collect();
        let mut freq: HashMap<&str, u32> = HashMap::new();
        for w in seqs.iter().flatten() {
            *freq.entry(w).or_default() += 1;
        }
        let mut by_freq: Vec<(&str, u32)> = freq.into_iter().collect();
        by_freq.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let (mut words, mut word_bytes) = (Vec::new(), 0);
        for (w, _) in &by_freq {
            if word_bytes + w.len() + 1 > budget / 4 || words.len() >= u16::MAX as usize {
                break;
            }
            word_bytes += w.len() + 1;
            words.push(w.to_string());
        }
        let index: HashMap<String, u16> = words.iter().enumerate().map(|(i, w)| (w.clone(), i as u16)).collect();
        let id = |w: &str| index.get(w).copied();

        let (mut bi_c, mut tri_c): (HashMap<u16, HashMap<u16, u32>>, HashMap<(u16, u16), HashMap<u16, u32>>) = Default::default();
        let mut uni_c: HashMap<u16, u32> = HashMap::new();
        for s in &seqs {
            let ids: Vec<Option<u16>> = s.iter().map(|w| id(w)).collect();
            for (i, &c) in ids.iter().enumerate() {
                let Some(c) = c else { continue };
                *uni_c.entry(c).or_default() += 1;
                if let Some(Some(b)) = i.checked_sub(1).map(|j| ids[j]) {
                    *bi_c.entry(b).or_default().entry(c).or_default() += 1;
                    if let Some(Some(a)) = i.checked_sub(2).map(|j| ids[j]) {
                        *tri_c.entry((a, b)).or_default().entry(c).or_default() += 1;
                    }
                }
            }
        }
        // Contexts compete for the remaining bytes by how often they occur; one seen once teaches nothing.
        enum Ctx {
            Bi(u16),
            Tri(u16, u16),
        }
        let mut ctxs: Vec<(u32, Ctx)> = bi_c.iter().map(|(&b, m)| (m.values().sum(), Ctx::Bi(b))).collect();
        ctxs.extend(tri_c.iter().map(|(&(a, b), m)| (m.values().sum(), Ctx::Tri(a, b))));
        ctxs.retain(|c| c.0 >= 2);
        ctxs.sort_by(|a, b| b.0.cmp(&a.0));
        let mut bytes = word_bytes + 3 * 2;
        let (mut bi, mut tri) = (HashMap::new(), HashMap::new());
        for (_, c) in ctxs {
            let cost = match c {
                Ctx::Bi(_) => 2 + 3 * 2,
                Ctx::Tri(..) => 4 + 3 * 2,
            };
            if bytes + cost > budget {
                continue;
            }
            bytes += cost;
            match c {
                Ctx::Bi(b) => {
                    bi.insert(b, top3(&bi_c[&b]));
                }
                Ctx::Tri(a, b) => {
                    tri.insert((a, b), top3(&tri_c[&(a, b)]));
                }
            }
        }
        Self { uni: top3(&uni_c), words, index, bi, tri, bytes }
    }

    /// Up to `n` (at most 3) next words after the words of `context`.
    pub fn predict(&self, context: &str, n: usize) -> Vec<String> {
        let ws = words(context);
        let id = |k: usize| ws.len().checked_sub(k).and_then(|i| self.index.get(ws[i]).copied());
        let mut out: Vec<u16> = Vec::new();
        let mut add = |list: Option<&Vec<u16>>| {
            for &w in list.into_iter().flatten() {
                if out.len() < n && !out.contains(&w) {
                    out.push(w);
                }
            }
        };
        if let (Some(a), Some(b)) = (id(2), id(1)) {
            add(self.tri.get(&(a, b)));
        }
        if let Some(b) = id(1) {
            add(self.bi.get(&b));
        }
        add(Some(&self.uni));
        out.into_iter().map(|w| self.words[w as usize].clone()).collect()
    }

    /// The model as `front-end/guesser/trigram.js` reads it, all little-endian: the bytes `TRG1`; u32 counts of words, bigram
    /// contexts, trigram contexts and word-list bytes; the words (most frequent first) joined by `\n`; then, each
    /// part starting at a multiple of 4 bytes: the unigram top 3 (u16 × 3), the bigram keys (u16, ascending) and
    /// their top 3s (u16 × 3 each), the trigram keys (u32 `a << 16 | b`, ascending) and their top 3s. A top 3 with
    /// fewer words is padded with 65535.
    pub fn to_bytes(&self) -> Vec<u8> {
        let list = self.words.join("\n");
        let mut out = b"TRG1".to_vec();
        for n in [self.words.len(), self.bi.len(), self.tri.len(), list.len()] {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(list.as_bytes());
        let align = |out: &mut Vec<u8>| out.resize(out.len().div_ceil(4) * 4, 0);
        let top3 = |out: &mut Vec<u8>, l: &[u16]| (0..3).for_each(|i| out.extend(l.get(i).copied().unwrap_or(u16::MAX).to_le_bytes()));
        align(&mut out);
        top3(&mut out, &self.uni);
        align(&mut out);
        let mut bi: Vec<_> = self.bi.iter().collect();
        bi.sort();
        bi.iter().for_each(|(k, _)| out.extend(k.to_le_bytes()));
        align(&mut out);
        bi.iter().for_each(|(_, l)| top3(&mut out, l));
        align(&mut out);
        let mut tri: Vec<_> = self.tri.iter().map(|(&(a, b), l)| ((a as u32) << 16 | b as u32, l)).collect();
        tri.sort();
        tri.iter().for_each(|(k, _)| out.extend(k.to_le_bytes()));
        tri.iter().for_each(|(_, l)| top3(&mut out, l));
        out
    }

    pub fn contexts(&self) -> (usize, usize) {
        (self.bi.len(), self.tri.len())
    }

    pub fn vocab(&self) -> usize {
        self.words.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_words() {
        assert_eq!(words("Don't stop, 42 times!"), ["Don", "t", "stop", "times"]);
        assert_eq!(words("café au lait"), ["café", "au", "lait"]);
    }

    #[test]
    fn predicts_with_backoff() {
        let text = "the cat sat on the mat. the cat sat on the rug. the dog sat on the mat. a cat ran.";
        let t = Trigram::build(&[text], 10_000);
        assert_eq!(t.predict("so the cat", 1), ["sat"]);
        assert_eq!(t.predict("the dog sat on the", 2), ["mat", "rug"]);
        // Unknown context: falls back to the most frequent words.
        assert_eq!(t.predict("zebra", 3)[0], "the");
        assert!(t.bytes <= 10_000);
    }

    #[test]
    fn respects_the_budget() {
        let text: String = (0..2000).map(|i| format!("w{} x{} y{} ", i % 97, i % 89, i % 83)).collect::<String>().replace(char::is_numeric, "a");
        let t = Trigram::build(&[&text], 300);
        assert!(t.bytes <= 300, "{}", t.bytes);
        let big = Trigram::build(&[&text], 100_000);
        assert!(big.contexts().1 >= t.contexts().1);
    }
}
