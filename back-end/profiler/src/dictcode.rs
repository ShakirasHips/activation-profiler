//! Matrices of small integers held at a fraction of a bit each, as the page multiplies them (docs/chat.md,
//! *Weights at any number of bits*; the format of ~/continuous-quantisation's SPEC.md, appendix G): 12-bit code
//! words, each standing for 1 to 8 consecutive integers of a row from a dictionary of the likeliest strings, up to
//! four dictionaries a matrix (rows grouped by their entropy), and the rare integer beyond ±R listed by its row.

use anyhow::{Context, Result, bail, ensure};
use std::collections::BinaryHeap;
use std::collections::HashMap;
use std::path::Path;

pub const MAGIC: u32 = 0x3251_4344;
const D: usize = 4096;
const S: usize = 8;
const ZEROS: usize = 240;
const HEADER: usize = 20;
const LANES: usize = 16;

/// A row's columns are coded as this many streams the decoder runs side by side (1 where the columns don't divide).
fn streams(d: usize) -> usize {
    let _ = d;
    1
}

struct Dict {
    syms: Vec<[i8; S]>,
    len: Vec<u8>,
    skip: Vec<u8>,
    child: Vec<i32>,
    ns: usize,
    r: i32,
}

#[derive(PartialEq)]
struct Cand(f64, u32, u32);
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0).then(o.1.cmp(&self.1)).then(o.2.cmp(&self.2))
    }
}

/// Every single value, then the likeliest string (the product of its values' chances `p`) whose prefix is in,
/// until the dictionary is full. A string is a run of zeros (`skip`, up to ZEROS) and then up to S values.
fn build(p: &[f64], r: i32) -> Dict {
    let ns = p.len();
    let mut ord: Vec<usize> = (0..ns).filter(|&s| p[s] > 0.0).collect();
    ord.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
    let (mut syms, mut len, mut skip, mut prob) = (vec![[0i8; S]; D], vec![0u8; D], vec![0u8; D], vec![0f64; D]);
    let mut child = vec![-1i32; D * ns];
    let mut heap = BinaryHeap::new();
    for s in 0..ns {
        syms[s][0] = (s as i32 - r) as i8;
        len[s] = 1;
        skip[s] = (s as i32 == r) as u8;
        prob[s] = p[s];
        if p[s] > 0.0 && !ord.is_empty() {
            heap.push(Cand(p[s] * p[ord[0]], s as u32, 0));
        }
    }
    let mut dn = ns;
    while dn < D {
        let Some(Cand(pr, parent, rank)) = heap.pop() else { break };
        let (parent, rank, e) = (parent as usize, rank as usize, dn);
        dn += 1;
        let s = ord[rank];
        syms[e] = syms[parent];
        (skip[e], len[e]) = (skip[parent], len[parent] + 1);
        if s as i32 == r && skip[parent] == len[parent] {
            skip[e] += 1;
        } else {
            syms[e][(len[parent] - skip[parent]) as usize] = (s as i32 - r) as i8;
        }
        prob[e] = pr;
        child[parent * ns + s] = e as i32;
        if rank + 1 < ord.len() {
            heap.push(Cand(prob[parent] * p[ord[rank + 1]], parent as u32, rank as u32 + 1));
        }
        if if skip[e] == len[e] { (len[e] as usize) < ZEROS } else { ((len[e] - skip[e]) as usize) < S } {
            heap.push(Cand(prob[e] * p[ord[0]], e as u32, 0));
        }
    }
    for e in dn..D {
        len[e] = 1;
    }
    Dict { syms, len, skip, child, ns, r }
}

/// Each entry's values after its zeros, then (a second table) each entry's zeros.
fn lens_of(dicts: &[Dict]) -> Vec<u8> {
    dicts.iter().flat_map(|x| x.len.iter().zip(&x.skip).map(|(l, z)| l - z)).chain(dicts.iter().flat_map(|x| x.skip.iter().copied())).collect()
}

fn row_entropy(w: &[i16]) -> f64 {
    let mut v = w.to_vec();
    v.sort_unstable();
    let (mut h, mut i, n) = (0.0, 0, v.len() as f64);
    while i < v.len() {
        let j = v[i..].iter().position(|&x| x != v[i]).map_or(v.len(), |k| i + k);
        let q = (j - i) as f64 / n;
        h -= q * q.log2();
        i = j;
    }
    h
}

pub struct Packed {
    pub bytes: Vec<u8>,
    pub groups: usize,
    pub limit: i32,
    pub codes: usize,
    pub escapes: usize,
}

fn pack_with(k: &[i16], n: usize, d: usize, row: &[f32], col: &[f32], order: &[usize], g: usize, r: i32) -> Packed {
    let ns = (2 * r + 1) as usize;
    let clip = |v: i16| if (v as i32) > r || (v as i32) < -r { 0 } else { v as i32 };
    let mut gid = vec![0u8; n];
    for (i, &o) in order.iter().enumerate() {
        gid[o] = (i * g / n) as u8;
    }
    let mut counts = vec![0f64; g * ns];
    for o in 0..n {
        let c = &mut counts[gid[o] as usize * ns..][..ns];
        for &v in &k[o * d..(o + 1) * d] {
            c[(clip(v) + r) as usize] += 1.0;
        }
    }
    let dicts: Vec<Dict> = (0..g)
        .map(|i| {
            let c = &counts[i * ns..][..ns];
            let t: f64 = c.iter().sum();
            build(&c.iter().map(|&x| if t > 0.0 { x / t } else { 0.0 }).collect::<Vec<_>>(), r)
        })
        .collect();
    encode(k, n, d, row, col, &dicts, &gid, true)
}

/// `own`: the dictionaries are the matrix's and go in with it; otherwise they are the file's shared ones, and the
/// header says 0 dictionaries.
fn encode(k: &[i16], n: usize, d: usize, row: &[f32], col: &[f32], dicts: &[Dict], gid: &[u8], own: bool) -> Packed {
    let g = if own { dicts.len() } else { 0 };
    let (mut codes, mut row_off, mut esc, mut esc_off) = (Vec::<u8>::new(), vec![0u32; n + 1], Vec::<u8>::new(), vec![0u32; n + 1]);
    let (mut words, mut n_codes) = (Vec::<u16>::new(), 0);
    let st = streams(d);
    let mut seg = Vec::<u8>::new();
    // A row in LANES runs of equal numbers of code words (the last short): a row's table is that number, then each
    // later run's first column. The GPU decodes a row with a thread a run, every thread the same number of steps
    // (runs of equal columns, header word 19 = 16, had a workgroup wait for its longest); the CPU walks it whole.
    let lanes = if d % LANES == 0 && st == 1 { LANES } else { 1 };
    let mut lane_at = Vec::<u8>::new();
    let mut starts = Vec::<u16>::new();
    for o in 0..n {
        let (w, x) = (&k[o * d..(o + 1) * d], &dicts[gid[o] as usize]);
        let r = x.r;
        let clip = |v: i16| if (v as i32) > r || (v as i32) < -r { 0 } else { v as i32 };
        for part in 0..st {
            words.clear();
            starts.clear();
            let (mut c, end) = (part * d / st, (part + 1) * d / st);
            while c < end {
                starts.push(c as u16);
                let (mut node, mut l) = ((clip(w[c]) + r) as usize, 1);
                while c + l < end {
                    let nx = x.child[node * x.ns + (clip(w[c + l]) + r) as usize];
                    if nx < 0 {
                        break;
                    }
                    node = nx as usize;
                    l += 1;
                }
                words.push(node as u16);
                c += l;
            }
            n_codes += words.len();
            if lanes > 1 {
                let per = words.len().div_ceil(lanes).max(1);
                lane_at.extend_from_slice(&u16::try_from(per).expect("a run under 65,536 code words").to_le_bytes());
                for l in 1..lanes {
                    lane_at.extend_from_slice(&starts.get(l * per).copied().unwrap_or(u16::try_from(d).expect("a row under 65,536 columns")).to_le_bytes());
                }
            }
            if words.len() % 2 == 1 {
                words.push(r as u16);
            }
            for p in words.chunks_exact(2) {
                let v = p[0] as u32 | (p[1] as u32) << 12;
                codes.extend_from_slice(&v.to_le_bytes()[..3]);
            }
            if part + 1 < st {
                seg.extend_from_slice(&u16::try_from(words.len() / 2 * 3).expect("a stream under 64 KB").to_le_bytes());
            }
        }
        row_off[o + 1] = codes.len() as u32;
        for (c, &v) in w.iter().enumerate() {
            if clip(v) != v as i32 {
                esc.extend_from_slice(&(c as u16).to_le_bytes());
                esc.extend_from_slice(&v.to_le_bytes());
            }
        }
        esc_off[o + 1] = (esc.len() / 4) as u32;
    }
    codes.extend_from_slice(&[0; 8]);
    let mut out = vec![0u8; HEADER * 4];
    let mut head = [0u32; HEADER];
    (head[0], head[1], head[2], head[3], head[4], head[15]) = (MAGIC, n as u32, d as u32, g as u32, S as u32, dicts.iter().map(|x| x.r).max().unwrap() as u32);
    let mut put = |slot: usize, bytes: &[u8], out: &mut Vec<u8>| {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        head[slot] = out.len() as u32;
        out.extend_from_slice(bytes);
    };
    let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let fl = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    if own {
        put(5, &dicts.iter().flat_map(|x| x.syms.iter().flat_map(|s| s.map(|b| b as u8))).collect::<Vec<u8>>(), &mut out);
        put(6, &lens_of(dicts), &mut out);
    }
    put(7, &gid, &mut out);
    put(8, &le(&row_off), &mut out);
    put(9, &codes, &mut out);
    put(10, &le(&esc_off), &mut out);
    put(11, &esc, &mut out);
    put(12, &fl(row), &mut out);
    put(13, &fl(col), &mut out);
    put(17, &seg, &mut out);
    put(18, &lane_at, &mut out);
    (head[16], head[19]) = (st as u32, if lanes > 1 { 18 } else { 1 });
    while out.len() % 8 != 0 {
        out.push(0);
    }
    head[14] = out.len() as u32;
    for (i, h) in head.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&h.to_le_bytes());
    }
    Packed { bytes: out, groups: g, limit: head[15] as i32, codes: n_codes, escapes: esc.len() / 4 }
}

/// `k` [n, d] packed with the number of dictionaries (1, 2 or 4) and the limit ±R (7 to 127) that make it smallest;
/// the stored weight is `k[o, c] · row[o] · col[c]`.
pub fn pack(k: &[i16], n: usize, d: usize, row: &[f32], col: &[f32]) -> Packed {
    assert!(k.len() == n * d && row.len() == n && col.len() == d && d < 65536);
    let ent: Vec<f64> = (0..n).map(|o| row_entropy(&k[o * d..(o + 1) * d])).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ent[a].total_cmp(&ent[b]));
    let mut best: Option<Packed> = None;
    for r in [7, 15, 31, 63, 127] {
        let mut better = false;
        for g in [1, 2, 4] {
            if g > n {
                continue;
            }
            let p = pack_with(k, n, d, row, col, &order, g, r);
            if best.as_ref().is_none_or(|b| p.bytes.len() < b.bytes.len()) {
                (best, better) = (Some(p), true);
            }
        }
        if !better {
            break;
        }
    }
    best.unwrap()
}

/// Dictionaries for a whole file: its rows in `count` groups by entropy (`ents`, a row's entropy with the matrix and
/// row it is), each group's limit the smallest that leaves under 5 in 100,000 of its integers to be listed apart.
/// Returns them and each group's highest entropy.
fn pool(mats: &[(&[i16], usize, usize)], ents: &[Vec<f64>], count: usize) -> (Vec<Dict>, Vec<f64>) {
    let mut all: Vec<f64> = ents.iter().flatten().copied().collect();
    all.sort_by(f64::total_cmp);
    let tops: Vec<f64> = (1..=count).map(|i| all[(i * all.len() / count).max(1) - 1]).collect();
    let mut hist = vec![0f64; count * 65536];
    for (&(k, _, d), e) in mats.iter().zip(ents) {
        for (o, &h) in e.iter().enumerate() {
            let c = &mut hist[group_of(&tops, h) * 65536..][..65536];
            for &v in &k[o * d..(o + 1) * d] {
                c[v as u16 as usize] += 1.0;
            }
        }
    }
    let dicts = (0..count)
        .map(|i| {
            let c = &hist[i * 65536..][..65536];
            let at = |v: i32| c[v as i16 as u16 as usize];
            let total: f64 = c.iter().sum::<f64>().max(1.0);
            let r = [7, 15, 31, 63, 127].into_iter().find(|&r| (-r..=r).map(at).sum::<f64>() >= total * (1.0 - 5e-5)).unwrap_or(127);
            let mut p: Vec<f64> = (-r..=r).map(at).collect();
            p[r as usize] += total - p.iter().sum::<f64>();
            let t: f64 = p.iter().sum();
            build(&p.iter().map(|x| x / t).collect::<Vec<_>>(), r)
        })
        .collect();
    (dicts, tops)
}

fn group_of(tops: &[f64], h: f64) -> usize {
    tops.iter().position(|&t| h <= t).unwrap_or(tops.len() - 1)
}

fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()) as usize
}

/// The integers of a packed matrix, as the page decodes them.
pub fn unpack(b: &[u8], pool: Option<(&[u8], &[u8])>) -> Result<(Vec<i16>, usize, usize)> {
    ensure!(b.len() >= HEADER * 4 && u32_at(b, 0) == MAGIC as usize && u32_at(b, 4) == S, "not a packed matrix");
    let (n, d) = (u32_at(b, 1), u32_at(b, 2));
    let (syms, len, gid, rows, codes, eoff, esc) = (u32_at(b, 5), u32_at(b, 6), u32_at(b, 7), u32_at(b, 8), u32_at(b, 9), u32_at(b, 10), u32_at(b, 11));
    let mut out = vec![0i16; n * d];
    let (st, seg) = (u32_at(b, 16), u32_at(b, 17));
    let mut tmp = vec![0i8; d + 2 * (S + ZEROS)];
    for o in 0..n {
        let g = b[gid + o] as usize;
        let (sy, ln, zs) = match pool {
            Some((sy, ln)) if u32_at(b, 3) == 0 => (&sy[g * D * S..], &ln[g * D..], &ln[ln.len() / 2 + g * D..]),
            _ => (&b[syms + g * D * S..], &b[len + g * D..], &b[len + (u32_at(b, 3) + g) * D..]),
        };
        let mut p = codes + u32_at(&b[rows..], o);
        let y = &mut out[o * d..(o + 1) * d];
        for part in 0..st {
            let (start, mut c, end) = (p, 0, d / st);
            while c < end {
                let w = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
                p += 3;
                for v in [(w & 0xfff) as usize, (w >> 12 & 0xfff) as usize] {
                    let z = zs[v] as usize;
                    tmp[c..c + z].fill(0);
                    c += z;
                    for j in 0..S {
                        tmp[c + j] = sy[v * S + j] as i8;
                    }
                    c += ln[v] as usize;
                }
            }
            if part + 1 < st {
                let at = seg + (o * (st - 1) + part) * 2;
                assert_eq!(p - start, u16::from_le_bytes([b[at], b[at + 1]]) as usize);
            }
            for (y, &t) in y[part * end..(part + 1) * end].iter_mut().zip(&tmp) {
                *y = t as i16;
            }
        }
        for e in u32_at(&b[eoff..], o)..u32_at(&b[eoff..], o + 1) {
            let q = &b[esc + e * 4..];
            y[u16::from_le_bytes([q[0], q[1]]) as usize] = i16::from_le_bytes([q[2], q[3]]);
        }
    }
    Ok((out, n, d))
}

fn entropy(k: &[i16]) -> f64 {
    let mut hist = vec![0u64; 65536];
    for &v in k {
        hist[v as u16 as usize] += 1;
    }
    let n = k.len() as f64;
    hist.iter().filter(|&&c| c > 0).map(|&c| -(c as f64 / n) * (c as f64 / n).log2()).sum()
}

/// Codes of a fixed size for a fixed number of integers ("FQ16"): each u16 names one of a book's 65,536 groups of
/// `g` integers (4, 5, 6 or 8 to a code), so every code sits at a known place and nothing is walked in order. A
/// group the book lacks takes the entry that differs in one place, or the all-zero one, and what is missing is
/// listed by row (column, the difference to add), as the dictionary codes list their outliers. The header is the
/// dictionary codes' with [3] = 0, [4] = g, [7] the book of each row, [9] the codes (u16, [16] to a row).
pub const MAGIC_FIXED: u32 = 0x3631_5146;
const BOOK: usize = 65536;
const WIDTHS: [usize; 4] = [4, 5, 6, 8];

pub struct Book {
    g: usize,
    pub entries: Vec<[i8; 8]>,
    whole: HashMap<u64, u16>,
    but_one: Vec<HashMap<u64, u16>>,
    zero: u16,
}

fn key_of(w: &[i16]) -> Option<u64> {
    let mut k = 0u64;
    for &v in w {
        if !(-127..=127).contains(&v) {
            return None;
        }
        k = k << 8 | v as i8 as u8 as u64;
    }
    Some(k)
}

fn without(key: u64, g: usize, p: usize) -> u64 {
    key & !(0xffu64 << (8 * (g - 1 - p)))
}

impl Book {
    fn new(g: usize, counts: HashMap<u64, u32>) -> Book {
        let mut top: Vec<(u64, u32)> = counts.into_iter().collect();
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        top.truncate(BOOK - 1);
        if !top.iter().any(|x| x.0 == 0) {
            top.push((0, 0));
        }
        let mut b = Book { g, entries: vec![[0; 8]; BOOK], whole: HashMap::new(), but_one: vec![HashMap::new(); g], zero: 0 };
        for (i, &(key, _)) in top.iter().enumerate() {
            for p in 0..g {
                b.entries[i][p] = (key >> (8 * (g - 1 - p))) as u8 as i8;
                b.but_one[p].entry(without(key, g, p)).or_insert(i as u16);
            }
            b.whole.insert(key, i as u16);
            if key == 0 {
                b.zero = i as u16;
            }
        }
        b
    }

    /// The code for `w` (g integers from column `at`), and what must be added to its entry to make them.
    fn code(&self, w: &[i16], at: usize, fix: &mut Vec<(u16, i16)>) -> u16 {
        let key = key_of(w);
        if let Some(&c) = key.and_then(|k| self.whole.get(&k)) {
            return c;
        }
        for p in 0..self.g {
            let mut rest = [0i16; 8];
            rest[..w.len()].copy_from_slice(w);
            rest[p] = 0;
            if let Some(&c) = key_of(&rest[..self.g]).and_then(|k| self.but_one[p].get(&k)) {
                if p < w.len() {
                    fix.push(((at + p) as u16, w[p] - self.entries[c as usize][p] as i16));
                }
                return c;
            }
        }
        for (p, &v) in w.iter().enumerate() {
            if v != 0 {
                fix.push(((at + p) as u16, v));
            }
        }
        self.zero
    }
}

/// `k` [n, d] as fixed codes of `g` integers, each row with the book `ids` names.
fn encode_fixed(k: &[i16], n: usize, d: usize, row: &[f32], col: &[f32], books: &[Book], ids: &[u8], g: usize) -> Packed {
    let per = d.div_ceil(g);
    let stride = per.div_ceil(2) * 2;
    let (mut codes, mut esc, mut esc_off) = (Vec::with_capacity(n * stride * 2 + 8), Vec::new(), vec![0u32; n + 1]);
    let mut fix = Vec::new();
    for o in 0..n {
        let (w, b) = (&k[o * d..(o + 1) * d], &books[ids[o] as usize]);
        fix.clear();
        for i in 0..stride {
            let c = if i < per {
                let mut grp = [0i16; 8];
                let end = (i * g + g).min(d);
                grp[..end - i * g].copy_from_slice(&w[i * g..end]);
                let before = fix.len();
                let c = b.code(&grp[..g], i * g, &mut fix);
                fix.retain(|x| (x.0 as usize) < d);
                let _ = before;
                c
            } else {
                b.zero
            };
            codes.extend_from_slice(&c.to_le_bytes());
        }
        for &(c, v) in &fix {
            esc.extend_from_slice(&c.to_le_bytes());
            esc.extend_from_slice(&v.to_le_bytes());
        }
        esc_off[o + 1] = (esc.len() / 4) as u32;
    }
    codes.extend_from_slice(&[0; 8]);
    let mut out = vec![0u8; HEADER * 4];
    let mut head = [0u32; HEADER];
    (head[0], head[1], head[2], head[4], head[16]) = (MAGIC_FIXED, n as u32, d as u32, g as u32, stride as u32);
    let mut put = |slot: usize, bytes: &[u8], out: &mut Vec<u8>| {
        while out.len() % 8 != 0 {
            out.push(0);
        }
        head[slot] = out.len() as u32;
        out.extend_from_slice(bytes);
    };
    let le = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let fl = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    put(7, ids, &mut out);
    put(9, &codes, &mut out);
    put(10, &le(&esc_off), &mut out);
    put(11, &esc, &mut out);
    put(12, &fl(row), &mut out);
    put(13, &fl(col), &mut out);
    while out.len() % 8 != 0 {
        out.push(0);
    }
    head[14] = out.len() as u32;
    for (i, h) in head.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&h.to_le_bytes());
    }
    Packed { bytes: out, groups: g, limit: 127, codes: n * per, escapes: esc.len() / 4 }
}

fn unpack_fixed(b: &[u8], books: &[Book]) -> Result<Vec<i16>> {
    ensure!(u32_at(b, 0) == MAGIC_FIXED as usize, "not fixed codes");
    let (n, d, g, stride) = (u32_at(b, 1), u32_at(b, 2), u32_at(b, 4), u32_at(b, 16));
    let (ids, codes, esc_off, esc) = (u32_at(b, 7), u32_at(b, 9), u32_at(b, 10), u32_at(b, 11));
    let mut k = vec![0i16; n * d];
    for o in 0..n {
        let book = &books[b[ids + o] as usize];
        ensure!(book.g == g, "a row's book is for another size of group");
        for c in 0..d {
            let code = u16::from_le_bytes([b[codes + 2 * (o * stride + c / g)], b[codes + 2 * (o * stride + c / g) + 1]]);
            k[o * d + c] = book.entries[code as usize][c % g] as i16;
        }
        for e in u32_at(b, esc_off / 4 + o)..u32_at(b, esc_off / 4 + o + 1) {
            let at = esc + 4 * e;
            k[o * d + u16::from_le_bytes([b[at], b[at + 1]]) as usize] += i16::from_le_bytes([b[at + 2], b[at + 3]]);
        }
    }
    Ok(k)
}

/// Books for every size of group and every class of row (by its integers' entropy, `tops`), from the groups of
/// about `sample` weights of `mats`.
fn books_of(mats: &[Loaded], ents: &[Vec<f64>], tops: &[f64], sample: usize) -> Vec<Book> {
    let total: usize = mats.iter().map(|m| m.n * m.d).sum();
    let every = (total / sample).max(1);
    let jobs: Vec<(usize, usize)> = WIDTHS.iter().flat_map(|&g| (0..tops.len()).map(move |c| (g, c))).collect();
    std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .iter()
            .map(|&(g, class)| {
                s.spawn(move || {
                    let mut counts: HashMap<u64, u32> = HashMap::new();
                    for (m, e) in mats.iter().zip(ents) {
                        for o in (0..m.n).step_by(every).filter(|&o| group_of(tops, e[o]) == class) {
                            for w in m.k[o * m.d..(o + 1) * m.d].chunks_exact(g) {
                                if let Some(key) = key_of(w) {
                                    *counts.entry(key).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                    Book::new(g, counts)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

struct Loaded {
    name: String,
    k: Vec<i16>,
    n: usize,
    d: usize,
    row: Vec<f32>,
    col: Vec<f32>,
}

/// `dict-pack`: every matrix of a `qwen35_study.py cq` file (`<name>.k` i16, `.row` and `.col` f32) packed, checked
/// to decode to exactly its integers, and written to `out` (a JSON index, then the matrices); says the size. With
/// `page`, a chat model file (`chat-export`'s): `out` is then that file with these matrices in place of its 4-bit
/// ones (dtype `dq`, the shared dictionaries as `dq.syms` and `dq.lens`), named by its hash in the folder `out`.
pub fn pack_file(codes: &Path, out: &Path, only: Option<&str>, shared: usize, page: Option<&Path>, fixed: usize) -> Result<()> {
    let map = std::fs::read(codes).with_context(|| format!("reading {}", codes.display()))?;
    let hn = u64::from_le_bytes(map[..8].try_into()?) as usize;
    let head: serde_json::Value = serde_json::from_slice(&map[8..8 + hn])?;
    let data = &map[8 + hn..];
    let tensor = |name: &str| -> Result<(&[u8], Vec<usize>)> {
        let t = head.get(name).with_context(|| format!("no {name}"))?;
        let o: Vec<usize> = t["data_offsets"].as_array().context("offsets")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
        Ok((&data[o[0]..o[1]], t["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap() as usize).collect()))
    };
    let mut names: Vec<String> = head.as_object().context("header")?.keys().filter_map(|k| k.strip_suffix(".k").map(str::to_string)).collect();
    names.retain(|n| only.is_none_or(|o| n.contains(o)));
    names.sort();
    ensure!(!names.is_empty(), "no matrices in {}", codes.display());
    ensure!(shared <= 256, "at most 256 shared dictionaries");
    let floats = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>();
    let mut mats = Vec::new();
    for name in &names {
        let (kb, shape) = tensor(&format!("{name}.k"))?;
        mats.push(Loaded {
            name: name.clone(),
            k: kb.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
            n: shape[0],
            d: shape[1],
            row: floats(tensor(&format!("{name}.row"))?.0),
            col: floats(tensor(&format!("{name}.col"))?.0),
        });
    }
    drop(map);
    // Named as the file it is made from, with its own hash.
    let page_slug = page.and_then(|p| p.file_stem()).and_then(|n| n.to_str()).and_then(|n| n.rsplit_once('-')).map_or("model", |(a, _)| a).to_string();
    let page = page.map(|p| read_page(p)).transpose()?;
    if let Some(pg) = &page {
        mats = page_names(mats, &pg.0)?;
    }
    let refs: Vec<(&[i16], usize, usize)> = mats.iter().map(|m| (&m.k[..], m.n, m.d)).collect();
    let ents: Vec<Vec<f64>> = if shared > 0 || fixed > 0 {
        std::thread::scope(|s| {
            let hs: Vec<_> = refs.iter().map(|&(k, n, d)| s.spawn(move || (0..n).map(|o| row_entropy(&k[o * d..(o + 1) * d])).collect::<Vec<f64>>())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        Vec::new()
    };
    let (dicts, tops) = if fixed > 0 {
        let mut all: Vec<f64> = ents.iter().flatten().copied().collect();
        all.sort_by(f64::total_cmp);
        (Vec::new(), (1..=fixed).map(|i| all[(i * all.len() / fixed).max(1) - 1]).collect())
    } else if shared > 0 {
        pool(&refs, &ents, shared)
    } else {
        (Vec::new(), Vec::new())
    };
    let books = if fixed > 0 { books_of(&mats, &ents, &tops, 400_000_000) } else { Vec::new() };
    let pool_syms: Vec<u8> = if fixed > 0 {
        books.iter().flat_map(|b| b.entries.iter().flat_map(|e| e.map(|v| v as u8))).collect()
    } else {
        dicts.iter().flat_map(|x| x.syms.iter().flat_map(|s| s.map(|b| b as u8))).collect()
    };
    let pool_lens: Vec<u8> = lens_of(&dicts);
    let work = std::sync::Mutex::new(mats.iter().enumerate().collect::<Vec<_>>());
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()).min(12) {
            s.spawn(|| {
                loop {
                    let Some((i, m)) = work.lock().unwrap().pop() else { break };
                    let r = (|| -> Result<_> {
                        let (k, n, d) = (&m.k, m.n, m.d);
                        if fixed > 0 {
                            let p = WIDTHS
                                .iter()
                                .enumerate()
                                .map(|(gi, &g)| {
                                    let ids: Vec<u8> = (0..n).map(|o| (gi * fixed + group_of(&tops, ents[i][o])) as u8).collect();
                                    encode_fixed(k, n, d, &m.row, &m.col, &books, &ids, g)
                                })
                                .min_by_key(|p| p.bytes.len())
                                .unwrap();
                            if &unpack_fixed(&p.bytes, &books)? != k {
                                bail!("{} does not decode to its integers", m.name);
                            }
                            return Ok((entropy(k), p));
                        }
                        let mut p = pack(k, n, d, &m.row, &m.col);
                        if !dicts.is_empty() {
                            let gid: Vec<u8> = (0..n).map(|o| group_of(&tops, row_entropy(&k[o * d..(o + 1) * d])) as u8).collect();
                            let q = encode(k, n, d, &m.row, &m.col, &dicts, &gid, false);
                            if page.is_some() || q.bytes.len() < p.bytes.len() {
                                p = q;
                            }
                        }
                        if &unpack(&p.bytes, Some((&pool_syms, &pool_lens)))?.0 != k {
                            bail!("{} does not decode to its integers", m.name);
                        }
                        Ok((entropy(k), p))
                    })();
                    done.lock().unwrap().push((i, r));
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|x| x.0);
    let (mut index, mut blobs, mut weights, mut ent_bits, mut escapes, mut codes_n) = (Vec::new(), Vec::<u8>::new(), 0usize, 0f64, 0usize, 0usize);
    let mut packed = std::collections::HashMap::new();
    for (i, r) in done {
        let (e, p) = r?;
        let (n, d) = (mats[i].n, mats[i].d);
        index.push(serde_json::json!({"name": mats[i].name, "offset": blobs.len(), "bytes": p.bytes.len(), "rows": n, "cols": d,
            "entropy": e, "bits": p.bytes.len() as f64 * 8.0 / (n * d) as f64, "dictionaries": p.groups, "limit": p.limit}));
        weights += n * d;
        ent_bits += e * (n * d) as f64;
        escapes += p.escapes;
        codes_n += p.codes;
        blobs.extend_from_slice(&p.bytes);
        packed.insert(mats[i].name.clone(), (p.bytes, n, d));
    }
    let pool_at = blobs.len();
    blobs.extend_from_slice(&pool_syms);
    blobs.extend_from_slice(&pool_lens);
    let (w, held) = (weights as f64, blobs.len() as f64 * 8.0);
    let said = format!(
        "{} matrices, {:.0}M weights, {}: entropy {:.3} bits a weight ({:.0} MB), held in memory {:.3} ({:.0} MB, {:+.1}%), {:.1} weights a code word, {:.4}% listed apart; every matrix decodes to exactly its integers",
        mats.len(), w / 1e6, if fixed > 0 { format!("fixed codes, {} books", books.len()) } else { format!("{shared} shared dictionaries") }, ent_bits / w, ent_bits / 8e6, held / w, held / 8e6, 100.0 * (held / ent_bits - 1.0), w / codes_n as f64, 100.0 * escapes as f64 / w
    );
    if let Some((header, bytes, base)) = page {
        ensure!(shared > 0 || fixed > 0, "a page file takes shared dictionaries");
        let mut extra: Vec<(String, &str, Vec<u8>)> = if fixed > 0 {
            vec![("fq.books".into(), "u8", pool_syms.clone())]
        } else {
            // (`dq.gpu`: each string with its length beside it, four words, so the GPU reads both in one place.)
            let joint: Vec<u8> = pool_syms.chunks_exact(S).zip(pool_lens.iter().zip(&pool_lens[pool_lens.len() / 2..])).flat_map(|(s, (&l, &z))| s.iter().copied().chain((l as u32).to_le_bytes()).chain((z as u32).to_le_bytes())).collect();
            vec![("dq.syms".into(), "u8", pool_syms.clone()), ("dq.lens".into(), "u8", pool_lens.clone()), ("dq.gpu".into(), "u8", joint)]
        };
        // For the GPU, which multiplies the codes as they are: the column steps where a matrix's input is made, in
        // the weights of the norm it reads (`.cq`) or by themselves (`.col`).
        let floats_of = |name: &str| -> Result<Vec<f32>> {
            let b = header["blobs"].as_array().and_then(|l| l.iter().find(|b| b["name"] == name)).with_context(|| format!("the page file has no {name}"))?;
            let at = base + b["offset"].as_u64().context("offset")? as usize;
            Ok(bytes[at..at + b["bytes"].as_u64().context("bytes")? as usize].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let fl = |v: Vec<f32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for m in mats.iter().filter(|_| fixed == 0) {
            let (layer, kind) = m.name.split_at(m.name.match_indices('.').nth(2).map_or(0, |x| x.0 + 1));
            let norm = match kind {
                "self_attn.q_proj.weight" | "linear_attn.qkv_proj.weight" => Some("input_layernorm.weight"),
                "mlp.gate_proj.weight" => Some("post_attention_layernorm.weight"),
                _ => None,
            };
            if let Some(norm) = norm {
                let w = floats_of(&format!("{layer}{norm}"))?;
                extra.push((format!("{layer}{norm}.cq"), "f32", fl(w.iter().zip(&m.col).map(|(a, b)| a * b).collect())));
            } else if matches!(kind, "self_attn.o_proj.weight" | "linear_attn.out_proj.weight" | "mlp.down_proj.weight") {
                extra.push((format!("{}.col", m.name), "f32", fl(m.col.clone())));
            }
        }
        let file = write_page(&header, &bytes, base, packed, &extra)?;
        let slug = page_slug;
        std::fs::create_dir_all(out)?;
        let path = out.join(format!("{slug}-{:08x}.bin", fnv64(&file) as u32));
        std::fs::write(&path, &file)?;
        println!("{said} -> {} ({} bytes; the file it was made from {})", path.display(), file.len(), bytes.len());
        return Ok(());
    }
    let json = serde_json::to_vec(&serde_json::json!({"matrices": index, "shared": {"offset": pool_at, "dictionaries": dicts.len()}}))?;
    let mut f = Vec::with_capacity(blobs.len() + json.len() + 16);
    f.extend_from_slice(b"DQPK");
    f.extend_from_slice(&(json.len() as u32).to_le_bytes());
    f.extend_from_slice(&json);
    while f.len() % 8 != 0 {
        f.push(0);
    }
    f.extend_from_slice(&blobs);
    std::fs::write(out, &f)?;
    println!("{said} -> {}", out.display());
    Ok(())
}

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

/// A chat model file's header, its bytes, and where its blobs begin.
fn read_page(path: &Path) -> Result<(serde_json::Value, Vec<u8>, usize)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(&bytes[..4] == b"TNYG", "{} is not a chat model file", path.display());
    let n = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
    let header = serde_json::from_slice(&bytes[8..8 + n])?;
    Ok((header, bytes, (8 + n).div_ceil(8) * 8))
}

/// The study's matrices under the page's names: `in_proj_qkv` and `in_proj_z` are its `qkv_proj` and `z_proj`, and
/// an attention layer's `q_proj` holds each head's queries, then its gate, which the page keeps as two matrices.
fn page_names(mats: Vec<Loaded>, header: &serde_json::Value) -> Result<Vec<Loaded>> {
    let c = &header["meta"]["config"];
    let (nh, hd) = (c["num_attention_heads"].as_u64().context("heads")? as usize, c["head_dim"].as_u64().context("head_dim")? as usize);
    let mut out = Vec::new();
    for m in mats {
        let (prefix, last) = m.name.rsplit_once('.').context("a matrix's name")?;
        if last == "q_proj" && m.n == nh * 2 * hd {
            for (j, page) in ["q_proj", "gate_proj"].into_iter().enumerate() {
                let rows: Vec<usize> = (0..nh).flat_map(|h| (0..hd).map(move |r| (h * 2 + j) * hd + r)).collect();
                out.push(Loaded {
                    name: format!("{prefix}.{page}.weight"),
                    k: rows.iter().flat_map(|&r| m.k[r * m.d..(r + 1) * m.d].iter().copied()).collect(),
                    n: nh * hd,
                    d: m.d,
                    row: rows.iter().map(|&r| m.row[r]).collect(),
                    col: m.col.clone(),
                });
            }
            continue;
        }
        let page = match last {
            "in_proj_qkv" => "qkv_proj",
            "in_proj_z" => "z_proj",
            other => other,
        };
        out.push(Loaded { name: format!("{prefix}.{page}.weight"), ..m });
    }
    Ok(out)
}

/// The page file with `packed` matrices in place of its own (their scales and tables dropped), the shared
/// dictionaries before the tokenizer's blobs, which stay last.
fn write_page(header: &serde_json::Value, bytes: &[u8], base: usize, mut packed: std::collections::HashMap<String, (Vec<u8>, usize, usize)>, extra: &[(String, &str, Vec<u8>)]) -> Result<Vec<u8>> {
    let old = header["blobs"].as_array().context("the page file's blobs")?;
    let gone: std::collections::HashSet<String> = packed.keys().flat_map(|n| [format!("{n}.scale"), format!("{n}.table")]).collect();
    let (mut list, mut body) = (Vec::new(), Vec::<u8>::new());
    let mut put = |name: &str, dtype: &str, shape: serde_json::Value, b: &[u8], body: &mut Vec<u8>| {
        while body.len() % 8 != 0 {
            body.push(0);
        }
        list.push(serde_json::json!({"name": name, "dtype": dtype, "shape": shape, "offset": body.len(), "bytes": b.len()}));
        body.extend_from_slice(b);
    };
    let is_tok = |b: &serde_json::Value| b["name"].as_str().is_some_and(|n| n.starts_with("tok."));
    for pass in [false, true] {
        if pass {
            for (name, dtype, b) in extra {
                put(name, dtype, serde_json::json!([b.len() / if *dtype == "f32" { 4 } else { 1 }]), b, &mut body);
            }
        }
        for b in old.iter().filter(|b| is_tok(b) == pass) {
            let name = b["name"].as_str().context("a blob's name")?;
            if gone.contains(name) {
                continue;
            }
            if let Some((p, n, d)) = packed.remove(name) {
                put(name, "dq", serde_json::json!([n, d]), &p, &mut body);
                continue;
            }
            let (at, len) = (base + b["offset"].as_u64().context("offset")? as usize, b["bytes"].as_u64().context("bytes")? as usize);
            put(name, b["dtype"].as_str().context("dtype")?, b["shape"].clone(), &bytes[at..at + len], &mut body);
        }
    }
    ensure!(packed.is_empty(), "the page file has no {}", packed.keys().next().unwrap());
    let json = serde_json::to_vec(&serde_json::json!({"meta": header["meta"], "blobs": list}))?;
    let mut f = Vec::with_capacity(body.len() + json.len() + 16);
    f.extend_from_slice(b"TNYG");
    f.extend_from_slice(&(json.len() as u32).to_le_bytes());
    f.extend_from_slice(&json);
    while f.len() % 8 != 0 {
        f.push(b' ');
    }
    f.extend_from_slice(&body);
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_integers_decode_exactly() {
        let (n, d) = (300, 640);
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let k: Vec<i16> = (0..n * d)
            .map(|i| {
                let u = next() % 1000;
                let wide = if (i / d) % 3 == 0 { 2 } else { 1 };
                let v = match u {
                    0..600 => 0,
                    600..850 => 1,
                    850..960 => 2 * wide,
                    960..998 => 5 * wide,
                    _ => 300,
                };
                if next() % 2 == 0 { v } else { -v }
            })
            .collect();
        let (row, col) = (vec![0.5f32; n], vec![2.0f32; d]);
        let p = pack(&k, n, d, &row, &col);
        let (back, n2, d2) = unpack(&p.bytes, None).unwrap();
        assert_eq!((n2, d2), (n, d));
        assert_eq!(back, k);
        assert!(p.escapes > 0 && (p.bytes.len() * 8) < n * d * 8);
    }
}
