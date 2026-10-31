//! Voice mode's speech recogniser: Moonshine tiny (voice/stt_export.py's stt.bin), raw 16 kHz audio in, text out,
//! greedy decoding as transformers.js runs it. Three strided convolutions bring the audio to one row per 24 ms (the
//! first takes 127 samples every 64, so one row of samples is one matrix row; the others read contiguous runs of
//! time-major rows), then 6 encoder layers, then the decoder writes tokens one at a time, reading the encoder's rows
//! through cross-attention (their keys and values worked out once) and its own earlier tokens through a cache.
//! Attention uses rotary positions on the first `rot` dimensions of each head, in interleaved pairs, as Moonshine does.

use crate::{Lin, Norm, Reader, gelu, gemm, layer_norm, pool, up4};
use core::arch::wasm32::*;

/// An attention to share out by head: its arguments as raw pointers, and a row of `tk` scores for each head.
struct Attend {
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    s: *mut f32,
    tq: usize,
    tk: usize,
    d: usize,
    hd: usize,
}

/// `Σ a[i] b[i]` for `n` values, four at a time.
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut acc = f32x4_splat(0.0);
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            acc = f32x4_add(acc, f32x4_mul(v128_load(a.add(i) as *const v128), v128_load(b.add(i) as *const v128)));
            i += 4;
        }
        let mut r = f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc) + f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc);
        while i < n {
            r += *a.add(i) * *b.add(i);
            i += 1;
        }
        r
    }
}

/// Head `h` of an attention: every query row's softmax over the keys, and its weighted sum of the values.
unsafe fn attend_head(a: &Attend, h: usize) {
    let (d, hd, tk) = (a.d, a.hd, a.tk);
    let scale = 1.0 / (hd as f32).sqrt();
    let s = unsafe { std::slice::from_raw_parts_mut(a.s.add(h * tk), tk) };
    for i in 0..a.tq {
        let qi = unsafe { a.q.add(i * d + h * hd) };
        let mut max = f32::NEG_INFINITY;
        for (j, sj) in s.iter_mut().enumerate() {
            *sj = unsafe { dot(qi, a.k.add(j * d + h * hd), hd) } * scale;
            max = max.max(*sj);
        }
        let mut sum = 0.0;
        for x in s.iter_mut() {
            *x = (*x - max).exp();
            sum += *x;
        }
        let o = unsafe { a.out.add(i * d + h * hd) };
        for (j, sj) in s.iter().enumerate() {
            let p = f32x4_splat(sj / sum);
            let vj = unsafe { a.v.add(j * d + h * hd) };
            let mut c = 0;
            unsafe {
                while c + 4 <= hd {
                    v128_store(o.add(c) as *mut v128, f32x4_add(v128_load(o.add(c) as *const v128), f32x4_mul(p, v128_load(vj.add(c) as *const v128))));
                    c += 4;
                }
                while c < hd {
                    *o.add(c) += sj / sum * *vj.add(c);
                    c += 1;
                }
            }
        }
    }
}

struct EncLayer {
    n1: Norm,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    n2: Norm,
    fc1: Lin,
    fc2: Lin,
}

struct DecLayer {
    n1: Norm,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    n2: Norm,
    cq: Lin,
    ck: Lin,
    cv: Lin,
    co: Lin,
    n3: Norm,
    fc1: Lin,
    fc2: Lin,
}

pub struct Stt {
    d: usize,
    heads: usize,
    inter: usize,
    rot: usize,
    theta: f32,
    positions: usize,
    vocab: usize,
    conv1: Lin,
    gn: Norm,
    conv2: Lin,
    conv3: Lin,
    enc: Vec<EncLayer>,
    enc_norm: Norm,
    embed: Lin,
    dec: Vec<DecLayer>,
    dec_norm: Norm,
    pieces: Vec<Vec<u8>>,
}

/// A norm with only a weight (Moonshine's LayerNorms have no bias).
fn norm_w(r: &mut Reader, n: usize) -> Norm {
    Norm { w: r.vec(n, up4(n)), b: vec![0.0; up4(n)] }
}

/// A linear layer without a bias.
fn lin_nb(r: &mut Reader, rows: usize, cols: usize) -> Lin {
    Lin { m: r.mat(rows, 1, cols), b: vec![0.0; up4(rows)] }
}

impl Stt {
    pub fn new(b: &[u8]) -> Result<Stt, u32> {
        if b.len() < 44 || &b[..4] != b"STT1" {
            return Err(1);
        }
        let mut r = Reader { b, at: 4 };
        let h: Vec<usize> = (0..10).map(|_| r.u32() as usize).collect();
        let [vocab, d, heads, enc_layers, dec_layers, inter, rot, theta, positions, n_pieces] = h[..] else { return Err(2) };
        let theta = f32::from_bits(theta as u32);
        if d % 16 != 0 || inter % 16 != 0 || d % heads != 0 || rot > d / heads || rot % 2 != 0 {
            return Err(3);
        }
        let conv1 = lin_nb(&mut r, d, 127);
        let gn = Norm::read(&mut r, d);
        let conv2 = Lin::read(&mut r, 2 * d, 7, d);
        let conv3 = Lin::read(&mut r, d, 3, 2 * d);
        let enc = (0..enc_layers)
            .map(|_| EncLayer {
                n1: norm_w(&mut r, d),
                q: lin_nb(&mut r, d, d),
                k: lin_nb(&mut r, d, d),
                v: lin_nb(&mut r, d, d),
                o: lin_nb(&mut r, d, d),
                n2: norm_w(&mut r, d),
                fc1: Lin::read(&mut r, inter, 1, d),
                fc2: Lin::read(&mut r, d, 1, inter),
            })
            .collect();
        let enc_norm = norm_w(&mut r, d);
        let embed = lin_nb(&mut r, vocab, d);
        let dec = (0..dec_layers)
            .map(|_| DecLayer {
                n1: norm_w(&mut r, d),
                q: lin_nb(&mut r, d, d),
                k: lin_nb(&mut r, d, d),
                v: lin_nb(&mut r, d, d),
                o: lin_nb(&mut r, d, d),
                n2: norm_w(&mut r, d),
                cq: lin_nb(&mut r, d, d),
                ck: lin_nb(&mut r, d, d),
                cv: lin_nb(&mut r, d, d),
                co: lin_nb(&mut r, d, d),
                n3: norm_w(&mut r, d),
                fc1: Lin::read(&mut r, 2 * inter, 1, d),
                fc2: Lin::read(&mut r, d, 1, inter),
            })
            .collect();
        let dec_norm = norm_w(&mut r, d);
        let mut pieces = Vec::with_capacity(n_pieces);
        for _ in 0..n_pieces {
            let n = u16::from_le_bytes([*b.get(r.at).ok_or(4u32)?, *b.get(r.at + 1).ok_or(4u32)?]) as usize;
            pieces.push(b.get(r.at + 2..r.at + 2 + n).ok_or(4u32)?.to_vec());
            r.at += 2 + n;
        }
        if r.at != b.len() {
            return Err(4);
        }
        Ok(Stt { d, heads, inter, rot, theta, positions, vocab, conv1, gn, conv2, conv3, enc, enc_norm, embed, dec, dec_norm, pieces })
    }

    /// `x` [t, d] through a linear layer (rows of `x` `d` apart).
    fn lin(&self, l: &Lin, x: &[f32], cols: usize, t: usize) -> Vec<f32> {
        let os = up4(l.m.rows);
        let mut out = vec![0.0; t * os];
        gemm(l, x, cols, t, &mut out, os);
        out
    }

    /// Rotary positions on each head's first `rot` dimensions of `x` [t, d], in interleaved pairs, the row i at
    /// position `from + i`.
    fn rotate(&self, x: &mut [f32], from: usize) {
        let (d, hd) = (self.d, self.d / self.heads);
        for (i, row) in x.chunks_exact_mut(d).enumerate() {
            let pos = (from + i) as f32;
            for j in 0..self.rot / 2 {
                let inv = 1.0 / self.theta.powf((2 * j) as f32 / self.rot as f32);
                let (s, c) = (pos * inv).sin_cos();
                for h in 0..self.heads {
                    let (a, b) = (row[h * hd + 2 * j], row[h * hd + 2 * j + 1]);
                    row[h * hd + 2 * j] = a * c - b * s;
                    row[h * hd + 2 * j + 1] = b * c + a * s;
                }
            }
        }
    }

    /// Attention of `q` [tq, d] over `k`, `v` [tk, d], a head at a time (shared between threads when there is enough).
    fn attend(&self, q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize) -> Vec<f32> {
        let (d, hd) = (self.d, self.d / self.heads);
        let mut out = vec![0.0; tq * d];
        let mut scratch = vec![0.0f32; self.heads * tk];
        let a = Attend { q: q.as_ptr(), k: k.as_ptr(), v: v.as_ptr(), out: out.as_mut_ptr(), s: scratch.as_mut_ptr(), tq, tk, d, hd };
        let ctx = &a as *const Attend as *const ();
        if tq * tk * d >= 1 << 16 {
            pool::par(self.heads, ctx, |ctx, h| unsafe { attend_head(&*(ctx as *const Attend), h) });
        } else {
            (0..self.heads).for_each(|h| unsafe { attend_head(&a, h) });
        }
        out
    }

    /// The encoder's rows for 16 kHz audio: [t, d] and t.
    fn encode(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let d = self.d;
        // conv1: 127 samples every 64 (one more read as the padded row's last, whose weight is zero), then tanh and
        // a GroupNorm over everything (one group).
        let t1 = if audio.len() >= 127 { (audio.len() - 127) / 64 + 1 } else { 0 };
        let mut x = audio.to_vec();
        x.resize(audio.len() + 64, 0.0);
        let mut h = vec![0.0; t1 * d];
        gemm(&self.conv1, &x, 64, t1, &mut h, d);
        h.iter_mut().for_each(|v| *v = v.tanh());
        let n = (t1 * d).max(1) as f32;
        let mean = h.iter().sum::<f32>() / n;
        let var = h.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for row in h.chunks_exact_mut(d) {
            for (c, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * self.gn.w[c] + self.gn.b[c];
            }
        }
        // conv2 (7 rows every 3) and conv3 (3 rows every 2), each with GELU.
        let t2 = if t1 >= 7 { (t1 - 7) / 3 + 1 } else { 0 };
        let mut h2 = vec![0.0; t2 * 2 * d];
        gemm(&self.conv2, &h, 3 * d, t2, &mut h2, 2 * d);
        gelu(&mut h2);
        let t = if t2 >= 3 { (t2 - 3) / 2 + 1 } else { 0 };
        let mut x = vec![0.0; t * d];
        gemm(&self.conv3, &h2, 2 * 2 * d, t, &mut x, d);
        gelu(&mut x);
        for l in &self.enc {
            let mut a = x.clone();
            layer_norm(&mut a, d, d, &l.n1);
            let (mut q, mut k, v) = (self.lin(&l.q, &a, d, t), self.lin(&l.k, &a, d, t), self.lin(&l.v, &a, d, t));
            self.rotate(&mut q, 0);
            self.rotate(&mut k, 0);
            let o = self.lin(&l.o, &self.attend(&q, &k, &v, t, t), d, t);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let mut m = x.clone();
            layer_norm(&mut m, d, d, &l.n2);
            let mut f = self.lin(&l.fc1, &m, d, t);
            gelu(&mut f);
            let f = self.lin(&l.fc2, &f, self.inter, t);
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        layer_norm(&mut x, d, d, &self.enc_norm);
        (x, t)
    }

    /// Greedy decoding: the token ids after the start token, up to the end token or `max` of them.
    pub fn transcribe(&self, audio: &[f32], max: usize) -> Vec<u32> {
        let d = self.d;
        let (enc, te) = self.encode(audio);
        if te == 0 {
            return vec![];
        }
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self.dec.iter().map(|l| (self.lin(&l.ck, &enc, d, te), self.lin(&l.cv, &enc, d, te))).collect();
        let mut cache: Vec<(Vec<f32>, Vec<f32>)> = vec![(vec![], vec![]); self.dec.len()];
        let mut out = vec![];
        let mut token = 1u32;
        let mut logits = vec![0.0; up4(self.vocab)];
        for pos in 0..max.min(self.positions) {
            // The token's embedding, from the int8 table.
            let k = self.embed.m.k;
            let s = self.embed.m.scale[token as usize];
            let row = unsafe { std::slice::from_raw_parts(self.embed.m.q.add(token as usize * k), d) };
            let mut x: Vec<f32> = row.iter().map(|&q| q as f32 * s).collect();
            for (l, ((ck, cv), (kc, vc))) in self.dec.iter().zip(cross.iter().zip(cache.iter_mut())) {
                let mut a = x.clone();
                layer_norm(&mut a, d, d, &l.n1);
                let (mut q, mut kk, v) = (self.lin(&l.q, &a, d, 1), self.lin(&l.k, &a, d, 1), self.lin(&l.v, &a, d, 1));
                self.rotate(&mut q, pos);
                self.rotate(&mut kk, pos);
                kc.extend_from_slice(&kk);
                vc.extend_from_slice(&v);
                let o = self.lin(&l.o, &self.attend(&q, kc, vc, 1, pos + 1), d, 1);
                x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                let mut a = x.clone();
                layer_norm(&mut a, d, d, &l.n2);
                let q = self.lin(&l.cq, &a, d, 1);
                let o = self.lin(&l.co, &self.attend(&q, ck, cv, 1, te), d, 1);
                x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                let mut a = x.clone();
                layer_norm(&mut a, d, d, &l.n3);
                let f = self.lin(&l.fc1, &a, d, 1);
                // The first half is the value, the second the gate (SiLU).
                let g: Vec<f32> = (0..self.inter).map(|i| f[i] * f[self.inter + i] / (1.0 + (-f[self.inter + i]).exp())).collect();
                let f = self.lin(&l.fc2, &g, self.inter, 1);
                x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
            }
            layer_norm(&mut x, d, d, &self.dec_norm);
            gemm(&self.embed, &x, d, 1, &mut logits, up4(self.vocab));
            let best = (0..self.vocab).fold(0, |b, i| if logits[i] > logits[b] { i } else { b }) as u32;
            if best == 2 {
                break;
            }
            out.push(best);
            token = best;
        }
        out
    }

    /// The text of `ids`: SentencePiece pieces, ▁ as a space and <0xNN> as a byte, special tokens left out, the
    /// first space dropped.
    pub fn text(&self, ids: &[u32]) -> Vec<u8> {
        let mut b = vec![];
        for &id in ids {
            let p = &self.pieces[id as usize];
            if id < 3 || (p.starts_with(b"<<") && p.ends_with(b">>")) {
                continue;
            }
            if p.len() == 6 && p.starts_with(b"<0x") && p[5] == b'>' {
                if let Ok(x) = u8::from_str_radix(std::str::from_utf8(&p[3..5]).unwrap_or(""), 16) {
                    b.push(x);
                    continue;
                }
            }
            let mut i = 0;
            while i < p.len() {
                if p[i..].starts_with("▁".as_bytes()) {
                    b.push(b' ');
                    i += "▁".len();
                } else {
                    b.push(p[i]);
                    i += 1;
                }
            }
        }
        if b.first() == Some(&b' ') {
            b.remove(0);
        }
        b
    }
}

// ------------------------------------------------------------------------------------------- exports

struct State {
    stt: Option<Stt>,
    audio: Vec<f32>,
    ids: Vec<u32>,
    text: Vec<u8>,
}

static mut STATE: State = State { stt: None, audio: Vec::new(), ids: Vec::new(), text: Vec::new() };

fn state() -> &'static mut State {
    // One thread, and JavaScript calls one export at a time.
    unsafe { &mut *(&raw mut STATE) }
}

/// Sets the recogniser up from stt.bin at `ptr` (from `alloc`; keep it, since the recogniser reads its weights
/// there). Answers 0, or what was wrong with the file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stt_init(ptr: *const u8, len: usize) -> u32 {
    let b = unsafe { std::slice::from_raw_parts(ptr, len) };
    match Stt::new(b) {
        Ok(s) => {
            state().stt = Some(s);
            0
        }
        Err(e) => e,
    }
}

/// Where to write `n` samples of 16 kHz audio for `stt_run`.
#[unsafe(no_mangle)]
pub extern "C" fn stt_input(n: usize) -> *mut f32 {
    let a = &mut state().audio;
    a.resize(n, 0.0);
    a.as_mut_ptr()
}

/// Transcribes the audio at `stt_input()`, at most `max` tokens; answers the text's length in bytes, at `stt_text()`
/// (UTF-8), and the token ids are at `stt_ids()` (`stt_count()` of them).
#[unsafe(no_mangle)]
pub extern "C" fn stt_run(max: usize) -> usize {
    let st = state();
    let s = st.stt.as_ref().expect("stt_init first");
    st.ids = s.transcribe(&st.audio, max);
    st.text = s.text(&st.ids);
    st.text.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn stt_text() -> *const u8 {
    state().text.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn stt_ids() -> *const u32 {
    state().ids.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn stt_count() -> usize {
    state().ids.len()
}
