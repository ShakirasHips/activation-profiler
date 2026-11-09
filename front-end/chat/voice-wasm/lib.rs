#![cfg_attr(target_feature = "atomics", feature(stdarch_wasm_atomic_wait))]
//! The chat's student voice (voice/student.py, distilled from Kokoro-82M) in WebAssembly SIMD: phoneme ids in,
//! 24 kHz audio out, in one call. Also voice mode's speech detector, Silero VAD v5 (`Vad`, below), and its speech
//! recogniser, Moonshine tiny (stt.rs). Build: sh
//! ../build-voice-wasm.sh, which writes ../voice-wasm.js.
//!
//! JavaScript copies voice.bin (voice/export.py) into memory from `alloc` and calls `init`; then for each sentence
//! writes its phoneme ids into the `input` buffer and calls `speak`, which answers how many samples it made, at
//! `audio()`. The stages are student.py's: the encoder (transformer blocks with convolutional feed-forwards), the
//! durations, each phoneme's features held for its frames (two hops a frame), pitch and loudness (ConvNeXt
//! blocks), then the decoder (ConvNeXt blocks) giving each hop's spectrum, and an inverse FFT with overlap-add.
//!
//! Activations are time-major, a row per phoneme or hop, with the row's length padded to a multiple of 4 (the
//! padding stays zero), and to 16 where a matrix reads it. Matrices stay int8 as voice.bin has them (13.5 MB; a
//! phone's tab has little memory to spare), with a scale per output row, as [out, kernel × row]: a convolution
//! with kernel k over rows that have k / 2 zero rows before and after reads, for output row t, the contiguous rows
//! t .. t + k, so linear layers and convolutions are the same matrix product (`gemm`), which widens 16 weights at a
//! time.

use core::arch::wasm32::*;
use std::alloc::{Layout, alloc as heap_alloc};

// Voice mode's speech recogniser (Moonshine tiny).
mod stt;

const RATE_HOP: usize = 300;

fn up4(n: usize) -> usize {
    n.div_ceil(4) * 4
}

fn up16(n: usize) -> usize {
    n.div_ceil(16) * 16
}

// ------------------------------------------------------------------------------------------- reading voice.bin

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.at..self.at + 4].try_into().unwrap());
        self.at += 4;
        v
    }

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        let v = (0..n).map(|i| f32::from_le_bytes(self.b[self.at + 4 * i..self.at + 4 * i + 4].try_into().unwrap())).collect();
        self.at += 4 * n;
        v
    }

    /// A vector of `n` padded with zeros to `pad`.
    fn vec(&mut self, n: usize, pad: usize) -> Vec<f32> {
        let mut v = self.f32s(n);
        v.resize(pad, 0.0);
        v
    }

    /// A matrix [rows, taps, cols] as voice.bin stores it (int8, then an f32 scale per row), laid out as
    /// [up4(rows), taps × up16(cols)] int8.
    ///
    /// A matrix that needs no padding (rows a multiple of 4, columns of 16) is read where it is in the file, which
    /// must then stay in memory as long as the model: a copy would double what the weights take, since WebAssembly
    /// memory never shrinks.
    fn mat(&mut self, rows: usize, taps: usize, cols: usize) -> Mat {
        let (cs, n) = (up16(cols), rows * taps * cols);
        let src = &self.b[self.at..self.at + n];
        let (q, own) = if rows % 4 == 0 && cols % 16 == 0 {
            (src.as_ptr() as *const i8, Vec::new())
        } else {
            let mut own = vec![0i8; up4(rows) * taps * cs];
            for r in 0..rows {
                for j in 0..taps {
                    for c in 0..cols {
                        own[(r * taps + j) * cs + c] = src[(r * taps + j) * cols + c] as i8;
                    }
                }
            }
            (own.as_ptr(), own)
        };
        self.at += n;
        self.at += (4 - self.at % 4) % 4;
        let scale = self.vec(rows, up4(rows));
        Mat { q, _own: own, scale, rows, k: taps * cs, taps }
    }
}

struct Mat {
    /// The weights: in the file, or in `_own` when they needed padding.
    q: *const i8,
    _own: Vec<i8>,
    scale: Vec<f32>,
    rows: usize,
    /// Inputs a row reads: taps × the padded input row.
    k: usize,
    taps: usize,
}

struct Lin {
    m: Mat,
    b: Vec<f32>,
}

impl Lin {
    fn read(r: &mut Reader, rows: usize, taps: usize, cols: usize) -> Lin {
        let m = r.mat(rows, taps, cols);
        Lin { b: r.vec(rows, up4(rows)), m }
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn read(r: &mut Reader, n: usize) -> Norm {
        Norm { w: r.vec(n, up4(n)), b: r.vec(n, up4(n)) }
    }
}

struct Block {
    n1: Norm,
    qkv: Lin,
    o: Lin,
    n2: Norm,
    ff1: Lin,
    ff2: Lin,
}

struct ConvNext {
    dw: Vec<f32>, // [dim, 7]
    dw_b: Vec<f32>,
    norm: Norm,
    up: Lin,
    down: Lin,
    gamma: Vec<f32>,
}

impl ConvNext {
    fn read(r: &mut Reader, dim: usize, mult: usize) -> ConvNext {
        ConvNext {
            dw: r.f32s(dim * 7),
            dw_b: r.vec(dim, up4(dim)),
            norm: Norm::read(r, dim),
            up: Lin::read(r, dim * mult, 1, dim),
            down: Lin::read(r, dim, 1, dim * mult),
            gamma: r.vec(dim, up4(dim)),
        }
    }
}

struct Model {
    dim: usize,
    heads: usize,
    hidden: usize,
    dec_dim: usize,
    mult: usize,
    n_fft: usize,
    positions: usize,
    embed: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    dur: [Lin; 3],
    hop_in: Lin,
    prosody: Vec<ConvNext>,
    prosody_out: Lin,
    dec_in: Lin,
    dec_norm: Norm,
    dec: Vec<ConvNext>,
    dec_out_norm: Norm,
    head: Lin,
    window: Vec<f32>,
    /// e^{2πi k / n_fft}, for the inverse FFT.
    twiddle: Vec<(f32, f32)>,
    factors: Vec<usize>,
}

impl Model {
    fn new(b: &[u8]) -> Result<Model, u32> {
        if b.len() < 52 || &b[..4] != b"VOX1" {
            return Err(1);
        }
        let mut r = Reader { b, at: 4 };
        let h: Vec<usize> = (0..12).map(|_| r.u32() as usize).collect();
        let [vocab, dim, layers, heads, hidden, prosody_layers, dec_dim, dec_layers, mult, n_fft, hop, positions] = h[..] else {
            return Err(2);
        };
        if hop != RATE_HOP || dim % 16 != 0 || dec_dim % 16 != 0 || hidden % 16 != 0 || dim % heads != 0 {
            return Err(3);
        }
        let embed = r.f32s(vocab * dim);
        let pos = r.f32s(positions * dim);
        let blocks = (0..layers)
            .map(|_| Block {
                n1: Norm::read(&mut r, dim),
                qkv: Lin::read(&mut r, 3 * dim, 1, dim),
                o: Lin::read(&mut r, dim, 1, dim),
                n2: Norm::read(&mut r, dim),
                ff1: Lin::read(&mut r, hidden, 3, dim),
                ff2: Lin::read(&mut r, dim, 3, hidden),
            })
            .collect();
        let norm = Norm::read(&mut r, dim);
        let dur = [Lin::read(&mut r, dim, 3, dim), Lin::read(&mut r, dim, 3, dim), Lin::read(&mut r, 1, 1, dim)];
        let hop_in = Lin::read(&mut r, dim, 1, dim + 1);
        let prosody = (0..prosody_layers).map(|_| ConvNext::read(&mut r, dim, mult)).collect();
        let prosody_out = Lin::read(&mut r, 2, 1, dim);
        let dec_in = Lin::read(&mut r, dec_dim, 7, dim + 2);
        let dec_norm = Norm::read(&mut r, dec_dim);
        let dec = (0..dec_layers).map(|_| ConvNext::read(&mut r, dec_dim, mult)).collect();
        let dec_out_norm = Norm::read(&mut r, dec_dim);
        let head = Lin::read(&mut r, 2 * (n_fft / 2 + 1), 1, dec_dim);
        if r.at != b.len() {
            return Err(4);
        }
        let tau = 2.0 * std::f64::consts::PI;
        let window = (0..n_fft).map(|i| (0.5 - 0.5 * (tau * i as f64 / n_fft as f64).cos()) as f32).collect();
        let twiddle = (0..n_fft).map(|i| {
            let a = tau * i as f64 / n_fft as f64;
            (a.cos() as f32, a.sin() as f32)
        });
        let mut factors = vec![];
        let mut n = n_fft;
        for p in [4, 2, 3, 5] {
            while n % p == 0 {
                factors.push(p);
                n /= p;
            }
        }
        if n != 1 {
            return Err(5);
        }
        Ok(Model {
            dim, heads, hidden, dec_dim, mult, n_fft, positions, embed, pos, blocks, norm, dur, hop_in, prosody, prosody_out,
            dec_in, dec_norm, dec, dec_out_norm, head, window, twiddle: twiddle.collect(), factors,
        })
    }
}

// ------------------------------------------------------------------------------------------- kernels

#[inline(always)]
fn hsum(a: v128) -> f32 {
    f32x4_extract_lane::<0>(a) + f32x4_extract_lane::<1>(a) + f32x4_extract_lane::<2>(a) + f32x4_extract_lane::<3>(a)
}

/// Sixteen int8 values as four lanes of f32 each.
#[inline(always)]
fn widen(b: v128) -> [v128; 4] {
    let (lo, hi) = (i16x8_extend_low_i8x16(b), i16x8_extend_high_i8x16(b));
    [
        f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)),
        f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)),
        f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)),
        f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)),
    ]
}

/// `out[t, o] = b[o] + s[o] Σ_j W[o, j] · x[t · xs + j]` for `t` rows (`out` rows `os` apart). `x` must hold
/// (t − 1) · xs + l.m.k values; W's rows are padded to a multiple of 4, as `out`'s rows must be.
fn gemm(l: &Lin, x: &[f32], xs: usize, t: usize, out: &mut [f32], os: usize) {
    let (k, rows) = (l.m.k, up4(l.m.rows));
    assert!(t == 0 || (x.len() >= (t - 1) * xs + k && out.len() >= (t - 1) * os + rows && k % 16 == 0));
    let g = Gemm { l, x: x.as_ptr(), xs, t, out: out.as_mut_ptr(), os };
    // Shared out between threads (pool::par) in chunks of output rows, when there is enough to share.
    let chunks = rows.div_ceil(GEMM_CHUNK);
    if chunks > 1 && rows * k * t.max(1) >= 1 << 17 {
        pool::par(chunks, &g as *const Gemm as *const (), |ctx, c| unsafe {
            let g = &*(ctx as *const Gemm);
            let o0 = c * GEMM_CHUNK;
            gemm_part(g, o0, (o0 + GEMM_CHUNK).min(up4((*g.l).m.rows)));
        });
    } else {
        unsafe { gemm_part(&g, 0, rows) };
    }
}

/// Output rows a thread takes at a time (a multiple of 4).
const GEMM_CHUNK: usize = 32;

/// A `gemm` to share out: its arguments as raw pointers.
struct Gemm {
    l: *const Lin,
    x: *const f32,
    xs: usize,
    t: usize,
    out: *mut f32,
    os: usize,
}

/// `gemm`'s output rows `o0..o1` (multiples of 4) for every input row.
unsafe fn gemm_part(g: &Gemm, o0: usize, o1: usize) {
    let l = unsafe { &*g.l };
    let (k, t, xs, os, out) = (l.m.k, g.t, g.xs, g.os, g.out);
    let w = l.m.q;
    let xp = g.x;
    unsafe {
        // One row (the recogniser's decoder, a token at a time): four outputs at a time against it, not the same row
        // four times over.
        if t == 1 {
            for o0 in (o0..o1).step_by(4) {
                let mut acc = [f32x4_splat(0.0); 4];
                let mut j = 0;
                while j < k {
                    let xv = [0, 1, 2, 3].map(|g| v128_load(xp.add(j + 4 * g) as *const v128));
                    for (i, a) in acc.iter_mut().enumerate() {
                        let wv = widen(v128_load(w.add((o0 + i) * k + j) as *const v128));
                        *a = f32x4_add(*a, f32x4_add(f32x4_add(f32x4_mul(xv[0], wv[0]), f32x4_mul(xv[1], wv[1])), f32x4_add(f32x4_mul(xv[2], wv[2]), f32x4_mul(xv[3], wv[3]))));
                    }
                    j += 16;
                }
                for i in 0..4 {
                    *out.add(o0 + i) = hsum(acc[i]) * l.m.scale[o0 + i] + l.b[o0 + i];
                }
            }
            return;
        }
        let mut t0 = 0;
        while t0 < t {
            // Four rows of x at a time (the last block repeats its last row and stores only the real ones).
            let tr = [t0, (t0 + 1).min(t - 1), (t0 + 2).min(t - 1), (t0 + 3).min(t - 1)];
            let xr = tr.map(|r| xp.add(r * xs));
            for o0 in (o0..o1).step_by(4) {
                let wr = [0, 1, 2, 3].map(|i| w.add((o0 + i) * k));
                let mut acc = [[f32x4_splat(0.0); 4]; 4];
                let mut j = 0;
                while j < k {
                    // Each row's 16 weights widened once, against the same 16 inputs of four rows (reloaded,
                    // which costs less than widening again).
                    for (i, wp) in wr.iter().enumerate() {
                        let wv = widen(v128_load(wp.add(j) as *const v128));
                        for (r, p) in xr.iter().enumerate() {
                            let xp = p.add(j) as *const v128;
                            let a = f32x4_add(f32x4_mul(v128_load(xp), wv[0]), f32x4_mul(v128_load(xp.add(1)), wv[1]));
                            let b = f32x4_add(f32x4_mul(v128_load(xp.add(2)), wv[2]), f32x4_mul(v128_load(xp.add(3)), wv[3]));
                            acc[r][i] = f32x4_add(acc[r][i], f32x4_add(a, b));
                        }
                    }
                    j += 16;
                }
                for r in 0..4 {
                    if t0 + r < t {
                        for i in 0..4 {
                            *out.add((t0 + r) * os + o0 + i) = hsum(acc[r][i]) * l.m.scale[o0 + i] + l.b[o0 + i];
                        }
                    }
                }
            }
            t0 += 4;
        }
    }
}

/// Work shared between threads. With shared memory (the threaded build, voice-wasm-mt.js), `par(n, ctx, f)` runs
/// `f(ctx, i)` for every i below n on the calling thread and the helper threads (the same module in other workers on
/// the same memory, each running `thread_main` with a stack of its own), which claim items from one counter holding
/// the job's generation, item count and next item in a 64-bit word, so a helper only claims items of the job it
/// read, and the job stays put until every item claimed is done. Helpers spin about a millisecond between jobs
/// before they sleep. Without it, a loop. `f` mustn't call `par` itself.
pub mod pool {
    #[cfg(target_feature = "atomics")]
    mod threads {
        use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
        use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

        type Task = unsafe fn(*const (), usize);
        const SPIN: u32 = 300_000;
        static mut TASK: (Option<Task>, *const ()) = (None, core::ptr::null());
        static GEN: AtomicU32 = AtomicU32::new(0);
        /// Generation (16 bits), items (24), the next item to claim (24).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        static DONE: AtomicU32 = AtomicU32::new(0);
        static HELPERS: AtomicU32 = AtomicU32::new(0);

        fn claim(g: u32) -> Option<usize> {
            let mut v = NEXT.load(Acquire);
            loop {
                let (vg, n, next) = ((v >> 48) as u32, ((v >> 24) & 0xff_ffff) as u32, (v & 0xff_ffff) as u32);
                if vg != g || next >= n {
                    return None;
                }
                match NEXT.compare_exchange_weak(v, v + 1, AcqRel, Acquire) {
                    Ok(_) => return Some(next as usize),
                    Err(now) => v = now,
                }
            }
        }

        unsafe fn work(g: u32) {
            while let Some(i) = claim(g) {
                // The task can't change while an item of it is claimed and not done.
                let (f, ctx) = unsafe { *(&raw const TASK) };
                unsafe { f.unwrap()(ctx, i) };
                DONE.fetch_add(1, Release);
            }
        }

        pub fn par(n: usize, ctx: *const (), f: Task) {
            if HELPERS.load(Relaxed) == 0 || n < 2 {
                for i in 0..n {
                    unsafe { f(ctx, i) };
                }
                return;
            }
            assert!(n < 1 << 24);
            let g = (GEN.load(Relaxed) + 1) & 0xffff;
            unsafe { *(&raw mut TASK) = (Some(f), ctx) };
            DONE.store(0, Relaxed);
            NEXT.store(((g as u64) << 48) | ((n as u64) << 24), Release);
            GEN.store(g, Release);
            unsafe { memory_atomic_notify(GEN.as_ptr() as *mut i32, u32::MAX) };
            unsafe { work(g) };
            while DONE.load(Acquire) < n as u32 {
                core::hint::spin_loop();
            }
        }

        /// A helper thread's life: wait for a job, share it, again. Called once by chat-thread.js; never returns.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn thread_main() {
            let mut seen = GEN.load(Acquire);
            loop {
                let mut spins = 0u32;
                while GEN.load(Acquire) == seen {
                    if spins < SPIN {
                        spins += 1;
                        core::hint::spin_loop();
                    } else {
                        unsafe { memory_atomic_wait32(GEN.as_ptr() as *mut i32, seen as i32, -1) };
                    }
                }
                seen = GEN.load(Acquire);
                unsafe { work(seen) };
            }
        }

        /// How many helper threads run `thread_main` (0: everything on the calling thread).
        #[unsafe(no_mangle)]
        pub extern "C" fn set_helpers(n: u32) {
            HELPERS.store(n, Release);
        }
    }
    #[cfg(target_feature = "atomics")]
    pub use threads::par;

    #[cfg(not(target_feature = "atomics"))]
    pub fn par(n: usize, ctx: *const (), f: unsafe fn(*const (), usize)) {
        for i in 0..n {
            unsafe { f(ctx, i) };
        }
    }
}

/// A convolution (or linear layer, taps 1) over `t` rows of `x` [t, cs]: the rows copied between taps / 2 zero
/// rows each side, then `gemm`. Answers [t, up4(rows)].
fn conv(l: &Lin, x: &[f32], cs: usize, t: usize) -> Vec<f32> {
    let os = up4(l.m.rows);
    let mut out = vec![0.0; t * os];
    if l.m.taps == 1 {
        gemm(l, x, cs, t, &mut out, os);
    } else {
        let pad = l.m.taps / 2;
        let mut p = vec![0.0; (t + 2 * pad) * cs];
        p[pad * cs..(pad + t) * cs].copy_from_slice(&x[..t * cs]);
        gemm(l, &p, cs, t, &mut out, os);
    }
    out
}

/// LayerNorm (ε 1e-5) over the first `n` of each `cs`-long row, in place.
fn layer_norm(x: &mut [f32], cs: usize, n: usize, nm: &Norm) {
    for row in x.chunks_exact_mut(cs) {
        let mean = row[..n].iter().sum::<f32>() / n as f32;
        let var = row[..n].iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..n {
            row[i] = (row[i] - mean) * inv * nm.w[i] + nm.b[i];
        }
    }
}

/// erf, with an error under 1.2e-7 (Numerical Recipes' erfc by Chebyshev fitting).
fn erf(x: f32) -> f32 {
    let z = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223
        + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
        + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp();
    let e = 1.0 - r;
    (if x < 0.0 { -e } else { e }) as f32
}

/// GELU as PyTorch's default (exact, with erf), in place; in chunks shared between threads when long.
fn gelu(x: &mut [f32]) {
    const CHUNK: usize = 8192;
    let f = |x: &mut [f32]| {
        for v in x {
            *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
        }
    };
    if x.len() < 2 * CHUNK {
        return f(x);
    }
    let all = (x.as_mut_ptr(), x.len());
    pool::par(all.1.div_ceil(CHUNK), &all as *const (*mut f32, usize) as *const (), |ctx, c| unsafe {
        let (p, n) = *(ctx as *const (*mut f32, usize));
        let at = c * CHUNK;
        for v in std::slice::from_raw_parts_mut(p.add(at), CHUNK.min(n - at)) {
            *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
        }
    });
}

// ------------------------------------------------------------------------------------------- the stages

impl Model {
    /// The phonemes' features [t, dim] and log(1 + frames) for each.
    fn encode(&self, ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let (d, t) = (self.dim, ids.len());
        let mut x = vec![0.0; t * d];
        for (i, &id) in ids.iter().enumerate() {
            for c in 0..d {
                x[i * d + c] = self.embed[id as usize * d + c] + self.pos[i * d + c];
            }
        }
        let (hd, scale) = (d / self.heads, 1.0 / ((d / self.heads) as f32).sqrt());
        for b in &self.blocks {
            let mut h = x.clone();
            layer_norm(&mut h, d, d, &b.n1);
            let qkv = conv(&b.qkv, &h, d, t); // [t, 3d]: q, then k, then v, each heads × hd
            let mut a = vec![0.0; t * d];
            let mut s = vec![0.0; t];
            for hh in 0..self.heads {
                for i in 0..t {
                    let q = &qkv[i * 3 * d + hh * hd..][..hd];
                    let mut max = f32::NEG_INFINITY;
                    for j in 0..t {
                        let k = &qkv[j * 3 * d + d + hh * hd..][..hd];
                        s[j] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max = max.max(s[j]);
                    }
                    let mut sum = 0.0;
                    for v in s.iter_mut() {
                        *v = (*v - max).exp();
                        sum += *v;
                    }
                    let out = &mut a[i * d + hh * hd..][..hd];
                    for j in 0..t {
                        let v = &qkv[j * 3 * d + 2 * d + hh * hd..][..hd];
                        let p = s[j] / sum;
                        for c in 0..hd {
                            out[c] += p * v[c];
                        }
                    }
                }
            }
            let o = conv(&b.o, &a, d, t);
            for (xv, ov) in x.iter_mut().zip(&o) {
                *xv += ov;
            }
            let mut y = x.clone();
            layer_norm(&mut y, d, d, &b.n2);
            let mut f = conv(&b.ff1, &y, d, t);
            gelu(&mut f);
            let f = conv(&b.ff2, &f, up4(self.hidden), t);
            for (xv, fv) in x.iter_mut().zip(&f) {
                *xv += fv;
            }
        }
        layer_norm(&mut x, d, d, &self.norm);
        let mut h = conv(&self.dur[0], &x, d, t);
        gelu(&mut h);
        let mut h = conv(&self.dur[1], &h, d, t);
        gelu(&mut h);
        let o = conv(&self.dur[2], &h, d, t);
        (x, (0..t).map(|i| o[i * 4]).collect())
    }

    /// A ConvNeXt block over [t, cs] rows of `dim`, in place.
    fn convnext(&self, b: &ConvNext, x: &mut [f32], dim: usize, t: usize) {
        let cs = up4(dim);
        let mut y = vec![0.0; t * cs];
        for i in 0..t {
            for c in 0..dim {
                let mut v = b.dw_b[c];
                for j in 0..7 {
                    let s = i as isize + j as isize - 3;
                    if s >= 0 && (s as usize) < t {
                        v += b.dw[c * 7 + j] * x[s as usize * cs + c];
                    }
                }
                y[i * cs + c] = v;
            }
        }
        layer_norm(&mut y, cs, dim, &b.norm);
        let mut u = conv(&b.up, &y, cs, t);
        gelu(&mut u);
        let z = conv(&b.down, &u, up4(dim * self.mult), t);
        for i in 0..t {
            for c in 0..dim {
                x[i * cs + c] += b.gamma[c] * z[i * cs + c];
            }
        }
    }

    /// Audio for phoneme ids, everything predicted; `logdur` gets the durations' outputs. `range` widens the
    /// predicted pitch's movement around its own mean (log F0, voiced hops only; 1: as predicted).
    fn speak(&self, ids: &[u32], speed: f32, range: f32, logdur_out: &mut Vec<f32>) -> Vec<f32> {
        let d = self.dim;
        let (x, logdur) = self.encode(ids);
        let dur: Vec<usize> = logdur.iter().map(|&l| ((l.exp_m1() / speed).round_ties_even().max(1.0)) as usize).collect();
        *logdur_out = logdur;
        // Each phoneme's features held for its frames, with how far into the phoneme each frame is, two hops a frame.
        let hops = 2 * dur.iter().sum::<usize>();
        let cs = up16(d + 1);
        let mut hx = vec![0.0; hops * cs];
        let mut at = 0;
        for (i, &n) in dur.iter().enumerate() {
            for f in 0..n {
                let within = (f as f32 + 0.5) / n as f32;
                for _ in 0..2 {
                    hx[at * cs..at * cs + d].copy_from_slice(&x[i * d..(i + 1) * d]);
                    hx[at * cs + d] = within;
                    at += 1;
                }
            }
        }
        let mut h = conv(&self.hop_in, &hx, cs, hops);
        for b in &self.prosody {
            self.convnext(b, &mut h, d, hops);
        }
        let mut f0n = conv(&self.prosody_out, &h, d, hops); // [hops, 4]: pitch / 100, loudness
        if range.is_finite() && range > 0.0 && (range - 1.0).abs() > 1e-6 {
            widen_pitch(&mut f0n, 4, range);
        }
        // The decoder reads the hop features with pitch and loudness.
        let cs = up16(d + 2);
        let mut dx = vec![0.0; hops * cs];
        for i in 0..hops {
            dx[i * cs..i * cs + d].copy_from_slice(&h[i * d..(i + 1) * d]);
            dx[i * cs + d] = f0n[i * 4];
            dx[i * cs + d + 1] = f0n[i * 4 + 1];
        }
        drop(h);
        let dd = self.dec_dim;
        let mut y = conv(&self.dec_in, &dx, cs, hops);
        drop(dx);
        layer_norm(&mut y, dd, dd, &self.dec_norm);
        for b in &self.dec {
            self.convnext(b, &mut y, dd, hops);
        }
        layer_norm(&mut y, dd, dd, &self.dec_out_norm);
        let spec = conv(&self.head, &y, dd, hops);
        drop(y);
        self.istft(&spec, up4(self.head.m.rows), hops)
    }

    /// The inverse STFT of each hop's spectrum (log magnitudes, then phases, `n_fft / 2 + 1` each, rows `ss`
    /// apart): each hop's frame windowed and overlap-added, normalised by the summed squared window, "same"
    /// padded, so exactly hops × hop samples.
    fn istft(&self, spec: &[f32], ss: usize, hops: usize) -> Vec<f32> {
        let (n, bins) = (self.n_fft, self.n_fft / 2 + 1);
        let len = (hops - 1) * RATE_HOP + n;
        let (mut y, mut env) = (vec![0.0f32; len], vec![0.0f32; len]);
        let mut full = vec![(0.0f32, 0.0f32); n];
        let mut frame = vec![(0.0f32, 0.0f32); n];
        let mut scratch = vec![(0.0f32, 0.0f32); n];
        for h in 0..hops {
            let row = &spec[h * ss..];
            for k in 0..bins {
                let m = row[k].min(7.0).exp();
                let p = row[bins + k];
                // irfft ignores the imaginary part at 0 and n / 2.
                full[k] = if k == 0 || k == n / 2 { (m * p.cos(), 0.0) } else { (m * p.cos(), m * p.sin()) };
            }
            for k in 1..n / 2 {
                full[n - k] = (full[k].0, -full[k].1);
            }
            fft(&full, 1, n, &mut frame, &mut scratch, &self.factors, &self.twiddle, 1);
            for i in 0..n {
                let w = self.window[i];
                y[h * RATE_HOP + i] += frame[i].0 / n as f32 * w;
                env[h * RATE_HOP + i] += w * w;
            }
        }
        let pad = (n - RATE_HOP) / 2;
        (0..hops * RATE_HOP).map(|i| y[pad + i] / env[pad + i].max(1e-8)).collect()
    }
}

/// Pitch (the first of every `stride` values, F0 / 100) moved `k` times as far from its mean, in log F0 over the
/// voiced hops (above 60 Hz: Kokoro's pitch is near 0 where there is no voice), kept within 50 to 500 Hz. The
/// student's audio moves its pitch about 79% as much as Kokoro's (measured with YIN on 40 held-out clips,
/// 2026-11-09), though the pitch it predicts moves 94% as much: its decoder flattens it.
fn widen_pitch(f0n: &mut [f32], stride: usize, k: f32) {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for v in f0n.iter().step_by(stride) {
        if *v > 0.6 {
            sum += (*v as f64).ln();
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    let mu = (sum / n as f64) as f32;
    for v in f0n.iter_mut().step_by(stride) {
        if *v > 0.6 {
            *v = (mu + k * (v.ln() - mu)).exp().clamp(0.5, 5.0);
        }
    }
}

/// The inverse DFT (e^{+2πi jk / n}, unscaled) of `x[0], x[xs], ...` (n values) into `out`, by mixed-radix
/// decimation in time over `factors`; `tw[i]` is e^{2πi · i / N} for the full size N, and `ts` is N / n.
#[allow(clippy::too_many_arguments)]
fn fft(x: &[(f32, f32)], xs: usize, n: usize, out: &mut [(f32, f32)], scratch: &mut [(f32, f32)], factors: &[usize], tw: &[(f32, f32)], ts: usize) {
    if n == 1 {
        out[0] = x[0];
        return;
    }
    let p = factors[0];
    let m = n / p;
    // Each of the p interleaved subsequences into its own block of `scratch`, using `out` as their scratch.
    for r in 0..p {
        fft(&x[r * xs..], xs * p, m, &mut scratch[r * m..(r + 1) * m], &mut out[r * m..(r + 1) * m], &factors[1..], tw, ts * p);
    }
    let big = tw.len();
    for k in 0..m {
        for q in 0..p {
            let idx = k + q * m;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for r in 0..p {
                let (a, b) = scratch[r * m + k];
                let (c, s) = tw[(r * idx * ts) % big];
                re += a * c - b * s;
                im += a * s + b * c;
            }
            out[idx] = (re, im);
        }
    }
}

// ------------------------------------------------------------------------------------------- the speech detector

/// Silero VAD v5 at 16 kHz (voice/vad_export.py's vad.bin): for each 32 ms frame (512 samples, after the last 64 of
/// the one before), the chance it is speech, an LSTM's state carried from frame to frame. A fixed STFT (256-sample
/// windows, hop 128, as a convolution, the input reflected 64 samples on the right) gives 4 frames of 129
/// magnitudes; four convolutions (kernel 3, the middle two at stride 2) bring them to one vector of 128; one LSTM
/// step; then ReLU, a weighted sum and a sigmoid.
struct Vad {
    basis: Vec<f32>, // [258, 256]
    enc: Vec<(Vec<f32>, Vec<f32>, usize, usize, usize)>, // weights [out, in, 3], biases, in, out, stride
    w: Vec<f32>,     // [512, 128]
    r: Vec<f32>,     // [512, 128]
    b: Vec<f32>,     // [512]
    out_w: Vec<f32>, // [128]
    out_b: f32,
    h: Vec<f32>,
    c: Vec<f32>,
}

const VAD_IN: usize = 576;

impl Vad {
    fn new(b: &[u8]) -> Result<Vad, u32> {
        if b.len() < 4 || &b[..4] != b"VAD1" {
            return Err(1);
        }
        let mut r = Reader { b, at: 4 };
        let basis = r.f32s(258 * 256);
        let enc = [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].map(|(i, o, s)| (r.f32s(o * i * 3), r.f32s(o), i, o, s)).to_vec();
        let (w, rr, bb, out_w) = (r.f32s(512 * 128), r.f32s(512 * 128), r.f32s(512), r.f32s(128));
        let out_b = r.f32s(1)[0];
        if r.at != b.len() {
            return Err(2);
        }
        Ok(Vad { basis, enc, w, r: rr, b: bb, out_w, out_b, h: vec![0.0; 128], c: vec![0.0; 128] })
    }

    fn reset(&mut self) {
        self.h.iter_mut().for_each(|v| *v = 0.0);
        self.c.iter_mut().for_each(|v| *v = 0.0);
    }

    /// The chance that `x` (576 samples) is speech.
    fn frame(&mut self, x: &[f32]) -> f32 {
        // Reflected 64 samples on the right: x[575 - 1 - k] for the k-th sample past the end.
        let n = VAD_IN + 64;
        let xp: Vec<f32> = (0..n).map(|i| if i < VAD_IN { x[i] } else { x[2 * (VAD_IN - 1) - i] }).collect();
        let frames = (n - 256) / 128 + 1; // 4
        // Magnitudes [129, frames], channels first as the convolutions read them.
        let mut e = vec![0.0f32; 129 * frames];
        for t in 0..frames {
            let seg = &xp[t * 128..t * 128 + 256];
            for k in 0..129 {
                let re: f32 = self.basis[k * 256..(k + 1) * 256].iter().zip(seg).map(|(a, b)| a * b).sum();
                let im: f32 = self.basis[(129 + k) * 256..(130 + k) * 256].iter().zip(seg).map(|(a, b)| a * b).sum();
                e[k * frames + t] = (re * re + im * im).sqrt();
            }
        }
        let mut t_in = frames;
        for (wt, bias, cin, cout, stride) in &self.enc {
            let t_out = (t_in + 2 - 3) / stride + 1;
            let mut o = vec![0.0f32; cout * t_out];
            for oc in 0..*cout {
                for t in 0..t_out {
                    let mut v = bias[oc];
                    for ic in 0..*cin {
                        for k in 0..3 {
                            let s = (t * stride + k) as isize - 1;
                            if s >= 0 && (s as usize) < t_in {
                                v += wt[(oc * cin + ic) * 3 + k] * e[ic * t_in + s as usize];
                            }
                        }
                    }
                    o[oc * t_out + t] = v.max(0.0);
                }
            }
            e = o;
            t_in = t_out;
        }
        // One LSTM step on the single vector left (gates: input, output, forget, cell).
        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        let mut g = self.b.clone();
        for (j, gv) in g.iter_mut().enumerate() {
            *gv += self.w[j * 128..(j + 1) * 128].iter().zip(&e).map(|(a, b)| a * b).sum::<f32>()
                + self.r[j * 128..(j + 1) * 128].iter().zip(&self.h).map(|(a, b)| a * b).sum::<f32>();
        }
        for u in 0..128 {
            let (i, o, f, cc) = (sig(g[u]), sig(g[128 + u]), sig(g[256 + u]), g[384 + u].tanh());
            self.c[u] = f * self.c[u] + i * cc;
            self.h[u] = o * self.c[u].tanh();
        }
        sig(self.out_b + self.out_w.iter().zip(&self.h).map(|(a, b)| a * b.max(0.0)).sum::<f32>())
    }
}

// ------------------------------------------------------------------------------------------- exports

struct State {
    model: Option<Model>,
    vad: Option<Vad>,
    input: Vec<u32>,
    audio: Vec<f32>,
    logdur: Vec<f32>,
    vad_in: Vec<f32>,
}

static mut STATE: State = State { model: None, vad: None, input: Vec::new(), audio: Vec::new(), logdur: Vec::new(), vad_in: Vec::new() };

fn state() -> &'static mut State {
    // One thread, and JavaScript calls one export at a time.
    unsafe { &mut *(&raw mut STATE) }
}

/// `bytes` of memory (16-byte aligned) for JavaScript, e.g. for voice.bin.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    unsafe { heap_alloc(Layout::from_size_align_unchecked(bytes.max(1), 16)) }
}

/// Frees memory from `alloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn free(ptr: *mut u8, bytes: usize) {
    unsafe { std::alloc::dealloc(ptr, Layout::from_size_align_unchecked(bytes.max(1), 16)) }
}

/// Sets the model up from voice.bin at `ptr` (from `alloc`; keep it, since the model reads its weights there).
/// Answers 0, or what was wrong with the file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn init(ptr: *const u8, len: usize) -> u32 {
    let b = unsafe { std::slice::from_raw_parts(ptr, len) };
    match Model::new(b) {
        Ok(m) => {
            state().model = Some(m);
            0
        }
        Err(e) => e,
    }
}

/// The most phonemes `speak` takes at once (with the opening and closing 0).
#[unsafe(no_mangle)]
pub extern "C" fn positions() -> usize {
    state().model.as_ref().map_or(0, |m| m.positions)
}

/// A buffer of `words` 32-bit values for the phoneme ids. It moves when it grows.
#[unsafe(no_mangle)]
pub extern "C" fn input(words: usize) -> *mut u32 {
    let b = &mut state().input;
    b.resize(words, 0);
    b.as_mut_ptr()
}

/// Speaks the `n` phoneme ids in `input` (opening and closing with 0, as Kokoro's), faster for `speed` over 1, its
/// pitch moving `range` times as much as predicted (1, or not a number: as predicted). Answers how many samples
/// (24 kHz) are at `audio()`.
#[unsafe(no_mangle)]
pub extern "C" fn speak(n: usize, speed: f32, range: f32) -> usize {
    let st = state();
    let m = st.model.as_ref().expect("init first");
    let ids = &st.input[..n.min(m.positions)];
    st.audio = m.speak(ids, speed, range, &mut st.logdur);
    st.audio.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn audio() -> *const f32 {
    state().audio.as_ptr()
}

/// The last `speak`'s duration outputs, log(1 + frames) a phoneme.
#[unsafe(no_mangle)]
pub extern "C" fn logdur() -> *const f32 {
    state().logdur.as_ptr()
}

/// Sets the speech detector up from vad.bin at `ptr` (from `alloc`; free it afterwards). Answers 0, or what was
/// wrong with the file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vad_init(ptr: *const u8, len: usize) -> u32 {
    let b = unsafe { std::slice::from_raw_parts(ptr, len) };
    match Vad::new(b) {
        Ok(v) => {
            state().vad = Some(v);
            0
        }
        Err(e) => e,
    }
}

/// Where to write a frame for `vad_frame`: the last 64 samples of the one before, then 512 new ones.
#[unsafe(no_mangle)]
pub extern "C" fn vad_input() -> *mut f32 {
    let b = &mut state().vad_in;
    b.resize(VAD_IN, 0.0);
    b.as_mut_ptr()
}

/// The chance that the frame at `vad_input()` is speech; the detector's state carries on to the next.
#[unsafe(no_mangle)]
pub extern "C" fn vad_frame() -> f32 {
    let st = state();
    let x = st.vad_in.clone();
    st.vad.as_mut().expect("vad_init first").frame(&x)
}

/// Forgets the detector's state (a new conversation, or the microphone restarted).
#[unsafe(no_mangle)]
pub extern "C" fn vad_reset() {
    if let Some(v) = state().vad.as_mut() {
        v.reset();
    }
}
