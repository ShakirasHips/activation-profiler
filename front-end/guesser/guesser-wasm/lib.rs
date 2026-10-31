#![cfg_attr(target_feature = "atomics", feature(stdarch_wasm_atomic_wait))]
//! The browser guesser's forward pass in WebAssembly SIMD: the student's layers, its keys and values, and the
//! output layer, so a step runs in one call instead of many between JavaScript and small kernels. guesser.js
//! (`WasmModel`) keeps the tokenizer, the word search and which sequence is which; this keeps the numbers.
//! Build: sh ../build-wasm.sh, which writes ../guesser-wasm.js.
//!
//! JavaScript copies guesser.bin into memory from `alloc`, writes a description of the model (see `init`) into the
//! `input` buffer, and calls `init`. Sequences (`seq_new`) each hold their keys and values for every layer; a
//! beam holds only its own positions and reads the rest from the context it continues, as in guesser.js. Matrices
//! are int8 with a scale per row, or 4-bit in groups of 32 with an f16 scale per group (`weight_bits` 4).
//! A sequence can also carry a LoRA update (`lora_new`, `seq_set_lora`; the chat's domain packages): every
//! projection of its rows then adds `scale · B (A x)`. A package can also hold a fact book (`memory::FactBook` in
//! the profiler): at its layer, a row whose FFN input is within a fact's limit (cosine) of the fact's key gets the
//! fact's edit added to the FFN's output.

use core::arch::wasm32::*;
use std::alloc::{Layout, alloc as heap_alloc};

// ------------------------------------------------------------------------------------------- kernels

#[derive(Clone, Copy)]
struct Mat {
    /// 8 (int8 weights [n, d], f32 scale per row) or 4 (packed weights [n, d / 2], f16 scale per 32 weights).
    bits: u32,
    q: *const u8,
    s: *const u8,
    n: usize,
    d: usize,
}

#[inline(always)]
fn hsum(a: v128) -> f32 {
    f32x4_extract_lane::<0>(a) + f32x4_extract_lane::<1>(a) + f32x4_extract_lane::<2>(a) + f32x4_extract_lane::<3>(a)
}

/// Four lanes each of eight int8 values as f32 (low half of `b` first).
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

/// Σ w · x over 16 values, as four lanes.
#[inline(always)]
unsafe fn mac16(w: &[v128; 4], x: *const f32) -> v128 {
    unsafe {
        let p = x as *const v128;
        f32x4_add(
            f32x4_add(f32x4_mul(w[0], v128_load(p)), f32x4_mul(w[1], v128_load(p.add(1)))),
            f32x4_add(f32x4_mul(w[2], v128_load(p.add(2))), f32x4_mul(w[3], v128_load(p.add(3)))),
        )
    }
}

/// An f16 scale as f32 (exact; scales are never infinite or NaN).
#[inline(always)]
fn half(h: u16) -> f32 {
    let (e, m) = ((h >> 10) as u32 & 31, h as u32 & 1023);
    if e == 0 {
        let f = m as f32 * (1.0 / 16777216.0);
        return if h & 0x8000 != 0 { -f } else { f };
    }
    f32::from_bits(((h as u32 & 0x8000) << 16) | ((e + 112) << 23) | (m << 13))
}

/// `out[r, o] = Σ_c W[o, c] · x[r, c]` for `rows` rows of `x` [rows, d], `T` rows at a time so each weight is
/// widened once for `T` products.
unsafe fn matvec_rows<const T: usize>(m: &Mat, x: *const f32, r0: usize, out: *mut f32, o0: usize, o1: usize) {
    let (n, d) = (m.n, m.d);
    let xs: [*const f32; T] = core::array::from_fn(|i| unsafe { x.add((r0 + i) * d) });
    unsafe {
        if m.bits == 4 {
            let groups = d / 32;
            let (mask, eight) = (i8x16_splat(15), i8x16_splat(8));
            for o in o0..o1 {
                let w = m.q.add(o * (d / 2));
                let s = (m.s as *const u16).add(o * groups);
                let mut acc = [f32x4_splat(0.0); T];
                for g in 0..groups {
                    // Byte j holds weight j in its low four bits and weight j + 16 in its high four, each + 8.
                    let b = v128_load(w.add(g * 16) as *const v128);
                    let lo = widen(i8x16_sub(v128_and(b, mask), eight));
                    let hi = widen(i8x16_sub(u8x16_shr(b, 4), eight));
                    let sc = f32x4_splat(half(*s.add(g)));
                    for i in 0..T {
                        let xc = xs[i].add(g * 32);
                        acc[i] = f32x4_add(acc[i], f32x4_mul(f32x4_add(mac16(&lo, xc), mac16(&hi, xc.add(16))), sc));
                    }
                }
                for i in 0..T {
                    *out.add((r0 + i) * n + o) = hsum(acc[i]);
                }
            }
        } else {
            let body = d - d % 16;
            for o in o0..o1 {
                let w = m.q.add(o * d) as *const i8;
                let mut acc = [f32x4_splat(0.0); T];
                for c in (0..body).step_by(16) {
                    let wv = widen(v128_load(w.add(c) as *const v128));
                    for i in 0..T {
                        acc[i] = f32x4_add(acc[i], mac16(&wv, xs[i].add(c)));
                    }
                }
                let sc = *(m.s as *const f32).add(o);
                for i in 0..T {
                    let mut t = hsum(acc[i]);
                    for c in body..d {
                        t += *w.add(c) as f32 * *xs[i].add(c);
                    }
                    *out.add((r0 + i) * n + o) = t * sc;
                }
            }
        }
    }
}

/// `out[r, o] = Σ_c W[o, c] · x[r, c]` with `x` as i16 in groups of 32 (`xq`, `xs`: a scale per group, from
/// `quantize`), `T` rows at a time: integer products eight at a time (`i32x4_dot_i16x8`) instead of widening every
/// weight to f32. Each group's sum is exact in i32; rounding x to 16 bits is the only error (2⁻¹⁶ of its group's
/// largest value).
unsafe fn matvec_rows_q<const T: usize>(m: &Mat, xq: *const i16, xs: *const f32, r0: usize, out: *mut f32, o0: usize, o1: usize) {
    let (n, d) = (m.n, m.d);
    let groups = d / 32;
    let xq: [*const v128; T] = core::array::from_fn(|i| unsafe { xq.add((r0 + i) * d) as *const v128 });
    let xs: [*const f32; T] = core::array::from_fn(|i| unsafe { xs.add((r0 + i) * groups) });
    unsafe {
        if m.bits == 4 {
            let (mask, eight) = (i8x16_splat(15), i8x16_splat(8));
            for o in o0..o1 {
                let w = m.q.add(o * (d / 2));
                let s = (m.s as *const u16).add(o * groups);
                let mut acc = [f32x4_splat(0.0); T];
                for g in 0..groups {
                    // Byte j holds weight j in its low four bits and weight j + 16 in its high four, each + 8.
                    let b = v128_load(w.add(g * 16) as *const v128);
                    let (lo, hi) = (i8x16_sub(v128_and(b, mask), eight), i8x16_sub(u8x16_shr(b, 4), eight));
                    let wv = [i16x8_extend_low_i8x16(lo), i16x8_extend_high_i8x16(lo), i16x8_extend_low_i8x16(hi), i16x8_extend_high_i8x16(hi)];
                    let sw = half(*s.add(g));
                    for i in 0..T {
                        let x = xq[i].add(g * 4);
                        let dot = i32x4_add(
                            i32x4_add(i32x4_dot_i16x8(wv[0], v128_load(x)), i32x4_dot_i16x8(wv[1], v128_load(x.add(1)))),
                            i32x4_add(i32x4_dot_i16x8(wv[2], v128_load(x.add(2))), i32x4_dot_i16x8(wv[3], v128_load(x.add(3)))),
                        );
                        acc[i] = f32x4_add(acc[i], f32x4_mul(f32x4_convert_i32x4(dot), f32x4_splat(sw * *xs[i].add(g))));
                    }
                }
                for i in 0..T {
                    *out.add((r0 + i) * n + o) = hsum(acc[i]);
                }
            }
        } else {
            for o in o0..o1 {
                let w = m.q.add(o * d) as *const v128;
                let mut acc = [f32x4_splat(0.0); T];
                for g in 0..groups {
                    let (b0, b1) = (v128_load(w.add(2 * g)), v128_load(w.add(2 * g + 1)));
                    let wv = [i16x8_extend_low_i8x16(b0), i16x8_extend_high_i8x16(b0), i16x8_extend_low_i8x16(b1), i16x8_extend_high_i8x16(b1)];
                    for i in 0..T {
                        let x = xq[i].add(g * 4);
                        let dot = i32x4_add(
                            i32x4_add(i32x4_dot_i16x8(wv[0], v128_load(x)), i32x4_dot_i16x8(wv[1], v128_load(x.add(1)))),
                            i32x4_add(i32x4_dot_i16x8(wv[2], v128_load(x.add(2))), i32x4_dot_i16x8(wv[3], v128_load(x.add(3)))),
                        );
                        acc[i] = f32x4_add(acc[i], f32x4_mul(f32x4_convert_i32x4(dot), f32x4_splat(*xs[i].add(g))));
                    }
                }
                let sc = *(m.s as *const f32).add(o);
                for i in 0..T {
                    *out.add((r0 + i) * n + o) = hsum(acc[i]) * sc;
                }
            }
        }
    }
}

/// `x` [rows, d] (d a multiple of 32) as i16 in groups of 32, each scaled so its largest magnitude is 32,767
/// (int8 weights reach ±127, so eight products of a lane stay far inside i32), and the scales.
fn quantize(x: &[f32], rows: usize, d: usize, xq: &mut Vec<i16>, xs: &mut Vec<f32>) {
    xq.resize(rows * d, 0);
    xs.resize(rows * d / 32, 0.0);
    for (g, (xg, qg)) in x[..rows * d].chunks_exact(32).zip(xq.chunks_exact_mut(32)).enumerate() {
        let max = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (s, inv) = if max > 0.0 { (max / 32767.0, 32767.0 / max) } else { (0.0, 0.0) };
        xs[g] = s;
        for (q, v) in qg.iter_mut().zip(xg) {
            *q = (v * inv).round() as i16;
        }
    }
}

/// Scratch for `quantize`, shared by every matvec (on the calling thread; helpers only read it).
static mut XQ: Vec<i16> = Vec::new();
static mut XS: Vec<f32> = Vec::new();

/// A matrix product to do: the matrix, its input (as i16 in groups with their scales, from `quantize`, or as f32 when
/// `q` is null) for `rows` rows, and where the output goes.
#[derive(Clone, Copy)]
struct Job {
    m: *const Mat,
    q: *const i16,
    s: *const f32,
    x: *const f32,
    rows: usize,
    out: *mut f32,
}

/// `job`'s output rows `o0..o1`, for every input row, four input rows at a time.
unsafe fn run(job: &Job, o0: usize, o1: usize) {
    let m = unsafe { &*job.m };
    let (rows, out) = (job.rows, job.out);
    let mut r = 0;
    unsafe {
        if !job.q.is_null() {
            let (q, s) = (job.q, job.s);
            while r + 4 <= rows {
                matvec_rows_q::<4>(m, q, s, r, out, o0, o1);
                r += 4;
            }
            match rows - r {
                3 => matvec_rows_q::<3>(m, q, s, r, out, o0, o1),
                2 => matvec_rows_q::<2>(m, q, s, r, out, o0, o1),
                1 => matvec_rows_q::<1>(m, q, s, r, out, o0, o1),
                _ => {}
            }
            return;
        }
        let x = job.x;
        while r + 4 <= rows {
            matvec_rows::<4>(m, x, r, out, o0, o1);
            r += 4;
        }
        match rows - r {
            3 => matvec_rows::<3>(m, x, r, out, o0, o1),
            2 => matvec_rows::<2>(m, x, r, out, o0, o1),
            1 => matvec_rows::<1>(m, x, r, out, o0, o1),
            _ => {}
        }
    }
}

fn matvec(m: &Mat, x: &[f32], rows: usize, out: &mut [f32]) {
    assert!(x.len() >= rows * m.d && out.len() >= rows * m.n && (m.bits != 4 || m.d % 32 == 0));
    let mut job = Job { m, q: core::ptr::null(), s: core::ptr::null(), x: x.as_ptr(), rows, out: out.as_mut_ptr() };
    unsafe {
        if m.d % 32 == 0 {
            let (xq, xs) = (&mut *(&raw mut XQ), &mut *(&raw mut XS));
            quantize(x, rows, m.d, xq, xs);
            (job.q, job.s) = (xq.as_ptr(), xs.as_ptr());
        }
        #[cfg(target_feature = "atomics")]
        if threads::parallel(&job) {
            return;
        }
        run(&job, 0, m.n);
    }
}

/// With shared memory (the threaded build, guesser-wasm-mt.js), helper threads share each matrix product: the same
/// module instantiated in other workers on the same memory, each running `thread_main` with a stack of its own.
/// The output rows are cut into chunks of CHUNK, which the calling thread and the helpers claim from one counter
/// until none are left. The counter (`NEXT`) holds the job's generation and chunk count with the next chunk, in one
/// 64-bit word, so a helper can only claim a chunk of the job it read, and the job stays put until every chunk
/// claimed is done (the caller waits for that). Products come back to back within a step, so helpers spin a while
/// before they sleep.
#[cfg(target_feature = "atomics")]
mod threads {
    use super::{Job, run};
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

    const CHUNK: usize = 16;
    /// About a millisecond of spinning before a helper sleeps.
    const SPIN: u32 = 300_000;
    static mut JOB: Job = Job { m: core::ptr::null(), q: core::ptr::null(), s: core::ptr::null(), x: core::ptr::null(), rows: 0, out: core::ptr::null_mut() };
    static GEN: AtomicU32 = AtomicU32::new(0);
    /// Generation (16 bits), chunks (24), the next chunk to claim (24).
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU32 = AtomicU32::new(0);
    pub static HELPERS: AtomicU32 = AtomicU32::new(0);

    fn pack(g: u32, chunks: u32, next: u32) -> u64 {
        ((g as u64) << 48) | ((chunks as u64) << 24) | next as u64
    }

    /// A chunk of generation `g`'s job, if one is left.
    fn claim(g: u32) -> Option<usize> {
        let mut v = NEXT.load(Acquire);
        loop {
            let (vg, chunks, next) = ((v >> 48) as u32, ((v >> 24) & 0xff_ffff) as u32, (v & 0xff_ffff) as u32);
            if vg != g || next >= chunks {
                return None;
            }
            match NEXT.compare_exchange_weak(v, v + 1, AcqRel, Acquire) {
                Ok(_) => return Some(next as usize),
                Err(now) => v = now,
            }
        }
    }

    /// Claims and does chunks of generation `g` until none are left.
    unsafe fn work(g: u32) {
        while let Some(c) = claim(g) {
            // The job can't change while a chunk of it is claimed and not done.
            let job = unsafe { *(&raw const JOB) };
            let n = unsafe { (*job.m).n };
            let o0 = c * CHUNK;
            unsafe { run(&job, o0, (o0 + CHUNK).min(n)) };
            DONE.fetch_add(1, Release);
        }
    }

    /// Shares `job` with the helpers and does it with them; false if there are none, or it is too small to share.
    pub unsafe fn parallel(job: &Job) -> bool {
        let m = unsafe { &*job.m };
        if HELPERS.load(Relaxed) == 0 || m.n < 2 * CHUNK || m.n * m.d * job.rows < 1 << 17 {
            return false;
        }
        let chunks = m.n.div_ceil(CHUNK) as u32;
        let g = (GEN.load(Relaxed) + 1) & 0xffff;
        unsafe { *(&raw mut JOB) = *job };
        DONE.store(0, Relaxed);
        NEXT.store(pack(g, chunks, 0), Release);
        GEN.store(g, Release);
        unsafe { memory_atomic_notify(GEN.as_ptr() as *mut i32, u32::MAX) };
        unsafe { work(g) };
        while DONE.load(Acquire) < chunks {
            core::hint::spin_loop();
        }
        true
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

    /// How many helper threads are running `thread_main` (0: every product on the calling thread).
    #[unsafe(no_mangle)]
    pub extern "C" fn set_helpers(n: u32) {
        HELPERS.store(n, Release);
    }
}

/// Row `i` of `m` as f32.
fn mat_row(m: &Mat, i: usize, out: &mut [f32]) {
    unsafe {
        if m.bits == 4 {
            let w = m.q.add(i * (m.d / 2));
            for (c, y) in out[..m.d].iter_mut().enumerate() {
                let (g, k) = (c / 32, c % 32);
                let b = *w.add(g * 16 + k % 16);
                let v = if k < 16 { b & 15 } else { b >> 4 } as f32 - 8.0;
                *y = v * half(*(m.s as *const u16).add(i * (m.d / 32) + g));
            }
        } else {
            let (w, sc) = (m.q.add(i * m.d) as *const i8, *(m.s as *const f32).add(i));
            for (c, y) in out[..m.d].iter_mut().enumerate() {
                *y = *w.add(c) as f32 * sc;
            }
        }
    }
}

/// Σ a · b over `n` values.
#[inline(always)]
unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    unsafe {
        let mut acc = f32x4_splat(0.0);
        let body = n - n % 4;
        for c in (0..body).step_by(4) {
            acc = f32x4_add(acc, f32x4_mul(v128_load(a.add(c) as *const v128), v128_load(b.add(c) as *const v128)));
        }
        let mut t = hsum(acc);
        for c in body..n {
            t += *a.add(c) * *b.add(c);
        }
        t
    }
}

/// `out += p · v` over `n` values.
#[inline(always)]
unsafe fn axpy(p: f32, v: *const f32, out: *mut f32, n: usize) {
    unsafe {
        let pv = f32x4_splat(p);
        let body = n - n % 4;
        for c in (0..body).step_by(4) {
            let o = out.add(c) as *mut v128;
            v128_store(o, f32x4_add(v128_load(o), f32x4_mul(pv, v128_load(v.add(c) as *const v128))));
        }
        for c in body..n {
            *out.add(c) += p * *v.add(c);
        }
    }
}

/// One head's attention for one row, head size 4 · `V`: scores of query `q` against the keys of positions
/// 0..p.len() (`at(j)`: where position j's key and value are), their softmax in `p`, and the weighted sum of values
/// into `out`. The query and the sum stay in registers, and four positions' scores are summed together.
#[inline(always)]
unsafe fn attend_head<const V: usize>(q: *const f32, at: impl Fn(usize) -> (*const f32, *const f32), scale: f32, p: &mut [f32], out: *mut f32) {
    unsafe {
        let qv: [v128; V] = core::array::from_fn(|c| v128_load(q.add(4 * c) as *const v128));
        let dot = |k: *const f32| {
            let mut a = f32x4_splat(0.0);
            for c in 0..V {
                a = f32x4_add(a, f32x4_mul(qv[c], v128_load(k.add(4 * c) as *const v128)));
            }
            a
        };
        let n = p.len();
        let sc = f32x4_splat(scale);
        let mut j = 0;
        while j + 4 <= n {
            let [a0, a1, a2, a3] = [dot(at(j).0), dot(at(j + 1).0), dot(at(j + 2).0), dot(at(j + 3).0)];
            // [Σa0, Σa1, Σa2, Σa3] by two rounds of pairing lanes.
            let s01 = f32x4_add(i32x4_shuffle::<0, 4, 1, 5>(a0, a1), i32x4_shuffle::<2, 6, 3, 7>(a0, a1));
            let s23 = f32x4_add(i32x4_shuffle::<0, 4, 1, 5>(a2, a3), i32x4_shuffle::<2, 6, 3, 7>(a2, a3));
            let s = f32x4_add(i32x4_shuffle::<0, 1, 4, 5>(s01, s23), i32x4_shuffle::<2, 3, 6, 7>(s01, s23));
            v128_store(p[j..].as_mut_ptr() as *mut v128, f32x4_mul(s, sc));
            j += 4;
        }
        for j in j..n {
            p[j] = hsum(dot(at(j).0)) * scale;
        }
        softmax(p);
        let mut o = [f32x4_splat(0.0); V];
        for (j, &pj) in p.iter().enumerate() {
            let (pv, v) = (f32x4_splat(pj), at(j).1);
            for c in 0..V {
                o[c] = f32x4_add(o[c], f32x4_mul(pv, v128_load(v.add(4 * c) as *const v128)));
            }
        }
        for c in 0..V {
            v128_store(out.add(4 * c) as *mut v128, o[c]);
        }
    }
}

fn rms_norm(x: &[f32], rows: usize, d: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    for r in 0..rows {
        let (x, out) = (&x[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d]);
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        for c in 0..d {
            out[c] = x[c] * inv * w[c];
        }
    }
}

/// e^x in four lanes, as Cephes' `expf` (within 2 ulp; 0 below −87): x = n·ln 2 + r, then 2^n times a polynomial
/// in r. Rust's `f32::exp` is libm in software here, several times slower.
#[inline(always)]
fn exp4(x: v128) -> v128 {
    let x = f32x4_max(f32x4_min(x, f32x4_splat(88.37)), f32x4_splat(-87.33));
    let n = f32x4_nearest(f32x4_mul(x, f32x4_splat(core::f32::consts::LOG2_E)));
    let r = f32x4_sub(f32x4_sub(x, f32x4_mul(n, f32x4_splat(0.693_359_4))), f32x4_mul(n, f32x4_splat(-2.121_944_4e-4)));
    let mut p = f32x4_splat(1.987_569_1e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        p = f32x4_add(f32x4_mul(p, r), f32x4_splat(c));
    }
    let p = f32x4_add(f32x4_add(f32x4_mul(f32x4_mul(p, r), r), r), f32x4_splat(1.0));
    f32x4_mul(p, i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(n), i32x4_splat(127)), 23))
}

/// `f` applied four values at a time to `x`, the last few through a padded lane.
#[inline(always)]
fn map4(x: &mut [f32], f: impl Fn(v128) -> v128) {
    let mut chunks = x.chunks_exact_mut(4);
    for c in &mut chunks {
        let p = c.as_mut_ptr() as *mut v128;
        unsafe { v128_store(p, f(v128_load(p))) };
    }
    let rest = chunks.into_remainder();
    let mut pad = [0.0f32; 4];
    pad[..rest.len()].copy_from_slice(rest);
    let y = f(unsafe { v128_load(pad.as_ptr() as *const v128) });
    unsafe { v128_store(pad.as_mut_ptr() as *mut v128, y) };
    let n = rest.len();
    rest.copy_from_slice(&pad[..n]);
}

/// Softmax of `p` in place.
fn softmax(p: &mut [f32]) {
    let max = f32x4_splat(p.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)));
    map4(p, |v| exp4(f32x4_sub(v, max)));
    let inv = 1.0 / p.iter().sum::<f32>();
    for v in p.iter_mut() {
        *v *= inv;
    }
}

// ------------------------------------------------------------------------------------------- model

#[derive(Clone, Copy)]
struct Layer {
    ln1: *const f32,
    ln2: *const f32,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// One sequence's keys and values, [run, position − its start, kv_dim] each, and the update its rows use (null:
/// none).
pub struct Seq {
    cap: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    lora: *const Lora,
}

/// A LoRA update of every layer's q, k, v, o, gate, up and down: per matrix, A [rank, in] and B [out, rank] (f32,
/// in memory from `alloc`), and the package's fact book if it has one.
pub struct Lora {
    rank: usize,
    scale: f32,
    /// [layer][matrix] = (A, B).
    mats: Vec<[(*const f32, *const f32); 7]>,
    facts: Option<Facts>,
}

/// A fact book: `n` facts' unit keys and edits [n, hidden] and limits [n] (f32), at `layer`.
struct Facts {
    layer: usize,
    n: usize,
    keys: *const f32,
    values: *const f32,
    limits: *const f32,
}

/// Adds to `out[r]` the edit of every fact whose key `x[r]` (the FFN's input) is within its limit of, for the rows
/// at layer `l` whose sequence has a fact book there.
unsafe fn fact_rows(args: &[u32], l: usize, x: &[f32], h: usize, out: &mut [f32]) {
    for r in 0..args.len() / 6 {
        let s = unsafe { &*(args[6 * r + 1] as *const Seq) };
        let Some(f) = (unsafe { s.lora.as_ref() }).and_then(|lo| lo.facts.as_ref()).filter(|f| f.layer == l) else { continue };
        let xr = x[r * h..].as_ptr();
        let norm = unsafe { dot(xr, xr, h) }.sqrt() + 1e-12;
        // Only the nearest key that fires counts, as `memory::FactBook::add`.
        let mut best: Option<(f32, usize)> = None;
        for i in 0..f.n {
            let cos = unsafe { dot(f.keys.add(i * h), xr, h) } / norm;
            if cos >= unsafe { *f.limits.add(i) } && best.is_none_or(|(b, _)| cos > b) {
                best = Some((cos, i));
            }
        }
        if let Some((_, i)) = best {
            let v = unsafe { core::slice::from_raw_parts(f.values.add(i * h), h) };
            for (o, v) in out[r * h..(r + 1) * h].iter_mut().zip(v) {
                *o += v;
            }
        }
    }
}

/// Adds `out[r] += scale · B (A x[r])` (x [rows, d], out [rows, n]) for the rows whose sequence has an update.
unsafe fn lora_rows(args: &[u32], l: usize, m: usize, x: &[f32], d: usize, out: &mut [f32], n: usize) {
    let mut t = [0f32; 64];
    for r in 0..args.len() / 6 {
        let s = unsafe { &*(args[6 * r + 1] as *const Seq) };
        if s.lora.is_null() {
            continue;
        }
        let lo = unsafe { &*s.lora };
        if lo.rank == 0 {
            continue;
        }
        let (a, b) = lo.mats[l][m];
        let k = lo.rank.min(64);
        let xr = x[r * d..].as_ptr();
        for j in 0..k {
            t[j] = unsafe { dot(a.add(j * d), xr, d) } * lo.scale;
        }
        let o = &mut out[r * n..(r + 1) * n];
        for (i, y) in o.iter_mut().enumerate() {
            let bi = unsafe { core::slice::from_raw_parts(b.add(i * lo.rank), k) };
            *y += bi.iter().zip(&t[..k]).map(|(p, q)| p * q).sum::<f32>();
        }
    }
}

struct Model {
    h: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    kv: usize,
    inter: usize,
    vocab: usize,
    max_pos: usize,
    eps: f32,
    embed: Mat,
    head: Mat,
    norm: *const f32,
    /// One entry per run of a layer (a stored layer appears `layer_repeat` times in a row).
    layers: Vec<Layer>,
    /// Rotary tables [position, hd / 2].
    cos: Vec<f32>,
    sin: Vec<f32>,
    // Working memory.
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    p: Vec<f32>,
    rows: Vec<f32>,
    logits: Vec<f32>,
    /// What one row did (`forward`'s `rec_row`): FFN activations [run, inter], the residual stream after each run
    /// [run, h], then each head's attention [run, head, position].
    rec: Vec<f32>,
}

fn slice<'a>(p: *const f32, n: usize) -> &'a [f32] {
    unsafe { core::slice::from_raw_parts(p, n) }
}

impl Model {
    /// From the description `init` documents.
    fn new(w: &[u32]) -> Model {
        let at = |i: usize| w[i] as usize;
        let mat = |i: usize| Mat { bits: w[i], q: w[i + 1] as *const u8, s: w[i + 2] as *const u8, n: at(i + 3), d: at(i + 4) };
        let (h, nh, nkv, hd, inter, vocab, stored, repeat, max_pos) = (at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8));
        let (eps, theta) = (f32::from_bits(w[9]), f32::from_bits(w[10]));
        let mut layers = Vec::new();
        for l in 0..stored {
            let b = 22 + 37 * l;
            let ly = Layer {
                ln1: w[b] as *const f32,
                ln2: w[b + 1] as *const f32,
                q: mat(b + 2),
                k: mat(b + 7),
                v: mat(b + 12),
                o: mat(b + 17),
                gate: mat(b + 22),
                up: mat(b + 27),
                down: mat(b + 32),
            };
            layers.extend(std::iter::repeat_n(ly, repeat.max(1)));
        }
        // As guesser.js computes them: the frequency in f32, the angle rounded to f32, its cosine in f64.
        let half = hd / 2;
        let (mut cos, mut sin) = (vec![0.0; max_pos * half], vec![0.0; max_pos * half]);
        for i in 0..half {
            let f = (1.0 / (theta as f64).powf((2 * i) as f64 / hd as f64)) as f32;
            for p in 0..max_pos {
                let a = (p as f32 * f) as f64;
                cos[p * half + i] = a.cos() as f32;
                sin[p * half + i] = a.sin() as f32;
            }
        }
        Model {
            h,
            nh,
            nkv,
            hd,
            kv: nkv * hd,
            inter,
            vocab,
            max_pos,
            eps,
            embed: mat(12),
            head: mat(17),
            norm: w[11] as *const f32,
            layers,
            cos,
            sin,
            x: Vec::new(),
            xn: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            att: Vec::new(),
            o: Vec::new(),
            g: Vec::new(),
            u: Vec::new(),
            p: Vec::new(),
            rows: Vec::new(),
            logits: Vec::new(),
            rec: Vec::new(),
        }
    }

    fn rope(&self, y: &mut [f32], pos: usize) {
        let half = self.hd / 2;
        let (cos, sin) = (&self.cos[pos * half..(pos + 1) * half], &self.sin[pos * half..(pos + 1) * half]);
        for i in 0..half {
            let (a, b) = (y[i], y[half + i]);
            y[i] = a * cos[i] - b * sin[i];
            y[half + i] = b * cos[i] + a * sin[i];
        }
    }

    /// Runs one token per row (`args`: token, sequence, parent sequence or 0, the parent's start, the sequence's
    /// start, position; six words a row) and adds their keys and values. Returns the logits of the rows in `want`,
    /// [want, vocab]. With `rec_row` ≥ 0, fills in `rec` for that row.
    unsafe fn forward(&mut self, args: &[u32], want: &[u32], rec_row: i32) -> &[f32] {
        let (h, nh, hd, kv, inter) = (self.h, self.nh, self.hd, self.kv, self.inter);
        let rows = args.len() / 6;
        let (rep, scale) = (nh / self.nkv, 1.0 / (hd as f32).sqrt());
        let row = |r: usize| {
            let a = &args[6 * r..6 * r + 6];
            (a[0] as usize, a[1] as *mut Seq, a[2] as *const Seq, a[3] as usize, a[4] as usize, a[5] as usize)
        };
        for (buf, n) in [
            (&mut self.x, h),
            (&mut self.xn, h),
            (&mut self.q, nh * hd),
            (&mut self.k, kv),
            (&mut self.v, kv),
            (&mut self.att, nh * hd),
            (&mut self.o, h),
            (&mut self.g, inter),
            (&mut self.u, inter),
        ] {
            buf.resize(rows * n, 0.0);
        }
        self.p.resize(nh * self.max_pos, 0.0);
        let runs = self.layers.len();
        let rec = usize::try_from(rec_row).ok().filter(|&r| r < rows);
        let rec_n = rec.map_or(0, |r| row(r).5 + 1);
        self.rec.resize(runs * (inter + h + nh * rec_n), 0.0);
        let attn_at = runs * (inter + h);

        for r in 0..rows {
            mat_row(&self.embed, row(r).0, &mut self.x[r * h..(r + 1) * h]);
        }
        for l in 0..runs {
            let ly = self.layers[l];
            rms_norm(&self.x, rows, h, slice(ly.ln1, h), self.eps, &mut self.xn);
            matvec(&ly.q, &self.xn, rows, &mut self.q);
            matvec(&ly.k, &self.xn, rows, &mut self.k);
            matvec(&ly.v, &self.xn, rows, &mut self.v);
            unsafe {
                lora_rows(args, l, 0, &self.xn, h, &mut self.q, nh * hd);
                lora_rows(args, l, 1, &self.xn, h, &mut self.k, kv);
                lora_rows(args, l, 2, &self.xn, h, &mut self.v, kv);
            }
            // Rotate, then store every row's key and value before any row attends (rows of one sequence read each
            // other's).
            for r in 0..rows {
                let (_, s, _, _, start, pos) = row(r);
                let mut q = std::mem::take(&mut self.q);
                for hh in 0..nh {
                    self.rope(&mut q[(r * nh + hh) * hd..][..hd], pos);
                }
                self.q = q;
                let mut k = std::mem::take(&mut self.k);
                for hh in 0..self.nkv {
                    self.rope(&mut k[(r * kv + hh * hd)..][..hd], pos);
                }
                self.k = k;
                let s = unsafe { &mut *s };
                let at = (l * s.cap + pos - start) * kv;
                s.k[at..at + kv].copy_from_slice(&self.k[r * kv..(r + 1) * kv]);
                s.v[at..at + kv].copy_from_slice(&self.v[r * kv..(r + 1) * kv]);
            }
            // Each row attends to its sequence's positions up to its own: the parent's [0, start), then its own.
            for r in 0..rows {
                let (_, s, parent, pstart, start, pos) = row(r);
                let n = pos + 1;
                let s = unsafe { &*s };
                let at = |j: usize| -> (*const f32, *const f32) {
                    if !parent.is_null() && j < start {
                        let ps = unsafe { &*parent };
                        let i = (l * ps.cap + j - pstart) * kv;
                        (ps.k[i..].as_ptr(), ps.v[i..].as_ptr())
                    } else {
                        let i = (l * s.cap + j - start) * kv;
                        (s.k[i..].as_ptr(), s.v[i..].as_ptr())
                    }
                };
                let q = self.q[r * nh * hd..].as_ptr();
                let out = &mut self.att[r * nh * hd..(r + 1) * nh * hd];
                out.fill(0.0);
                let out = out.as_mut_ptr();
                for hh in 0..nh {
                    let (q, p, out) = (unsafe { q.add(hh * hd) }, &mut self.p[hh * n..(hh + 1) * n], unsafe { out.add(hh * hd) });
                    let kvh = (hh / rep) * hd;
                    let at = |j: usize| {
                        let (k, v) = at(j);
                        unsafe { (k.add(kvh), v.add(kvh)) }
                    };
                    unsafe {
                        match hd {
                            32 => attend_head::<8>(q, at, scale, p, out),
                            64 => attend_head::<16>(q, at, scale, p, out),
                            _ => {
                                for (j, pj) in p.iter_mut().enumerate() {
                                    *pj = dot(q, at(j).0, hd) * scale;
                                }
                                softmax(p);
                                for (j, &pj) in p.iter().enumerate() {
                                    axpy(pj, at(j).1, out, hd);
                                }
                            }
                        }
                    }
                }
                if rec == Some(r) {
                    let to = attn_at + l * nh * n;
                    self.rec[to..to + nh * n].copy_from_slice(&self.p[..nh * n]);
                }
            }
            matvec(&ly.o, &self.att, rows, &mut self.o);
            unsafe { lora_rows(args, l, 3, &self.att, nh * hd, &mut self.o, h) };
            for (x, o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
            rms_norm(&self.x, rows, h, slice(ly.ln2, h), self.eps, &mut self.xn);
            matvec(&ly.gate, &self.xn, rows, &mut self.g);
            matvec(&ly.up, &self.xn, rows, &mut self.u);
            unsafe {
                lora_rows(args, l, 4, &self.xn, h, &mut self.g, inter);
                lora_rows(args, l, 5, &self.xn, h, &mut self.u, inter);
            }
            // SiLU(gate) · up.
            let one = f32x4_splat(1.0);
            map4(&mut self.g, |g| f32x4_div(g, f32x4_add(one, exp4(f32x4_neg(g)))));
            for (g, u) in self.g.iter_mut().zip(&self.u) {
                *g *= u;
            }
            if let Some(r) = rec {
                self.rec[l * inter..(l + 1) * inter].copy_from_slice(&self.g[r * inter..(r + 1) * inter]);
            }
            matvec(&ly.down, &self.g, rows, &mut self.o);
            unsafe {
                lora_rows(args, l, 6, &self.g, inter, &mut self.o, h);
                fact_rows(args, l, &self.xn, h, &mut self.o);
            }
            for (x, o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
            if let Some(r) = rec {
                let to = runs * inter + l * h;
                self.rec[to..to + h].copy_from_slice(&self.x[r * h..(r + 1) * h]);
            }
        }
        // The output layer for all wanted rows at once.
        self.rows.resize(want.len() * h, 0.0);
        for (i, &r) in want.iter().enumerate() {
            let r = r as usize;
            rms_norm(&self.x[r * h..(r + 1) * h], 1, h, slice(self.norm, h), self.eps, &mut self.rows[i * h..(i + 1) * h]);
        }
        self.logits.resize(want.len() * self.vocab, 0.0);
        matvec(&self.head, &self.rows, want.len(), &mut self.logits);
        &self.logits
    }
}

// ------------------------------------------------------------------------------------------- exports

struct State {
    input: Vec<u32>,
    model: Option<Model>,
}

static mut STATE: State = State { input: Vec::new(), model: None };

fn state() -> &'static mut State {
    // One thread, and JavaScript calls one export at a time.
    unsafe { &mut *(&raw mut STATE) }
}

fn model() -> &'static mut Model {
    state().model.as_mut().expect("init first")
}

/// `bytes` of memory (16-byte aligned) for JavaScript, e.g. for guesser.bin.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    unsafe { heap_alloc(Layout::from_size_align_unchecked(bytes.max(1), 16)) }
}

/// A buffer of `words` 32-bit values for JavaScript to fill before a call that reads it (`init`, `forward`,
/// `head_logits`). It moves when it grows.
#[unsafe(no_mangle)]
pub extern "C" fn input(words: usize) -> *mut u32 {
    let b = &mut state().input;
    b.resize(words, 0);
    b.as_mut_ptr()
}

/// Sets up the model from the `input` buffer: hidden size, heads, KV heads, head size, FFN size, vocabulary,
/// stored layers, `layer_repeat`, positions, RMSNorm ε (f32 bits), rotary θ (f32 bits), the final norm's weights,
/// then the embedding and output matrices and each layer's two norm weights and q, k, v, o, gate, up and down
/// matrices. A matrix is five words: bits (8 or 4), weights, scales, rows, columns. Addresses are into memory
/// from `alloc`.
#[unsafe(no_mangle)]
pub extern "C" fn init() {
    let st = state();
    st.model = Some(Model::new(&st.input));
}

/// A sequence with room for `cap` positions of its own, in every layer.
#[unsafe(no_mangle)]
pub extern "C" fn seq_new(cap: usize) -> *mut Seq {
    let m = model();
    let n = m.layers.len() * cap * m.kv;
    Box::into_raw(Box::new(Seq { cap, k: vec![0.0; n], v: vec![0.0; n], lora: core::ptr::null() }))
}

/// Copies the first `used` positions of `src` into `dst`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_copy(dst: *mut Seq, src: *const Seq, used: usize) {
    let kv = model().kv;
    let (dst, src) = unsafe { (&mut *dst, &*src) };
    for l in 0..model().layers.len() {
        let (a, b) = (l * dst.cap * kv, l * src.cap * kv);
        dst.k[a..a + used * kv].copy_from_slice(&src.k[b..b + used * kv]);
        dst.v[a..a + used * kv].copy_from_slice(&src.v[b..b + used * kv]);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_free(s: *mut Seq) {
    drop(unsafe { Box::from_raw(s) });
}

/// A LoRA update from the `input` buffer: rank, scale (f32 bits), then for each run of a layer and each of q, k, v,
/// o, gate, up, down the addresses of A [rank, in] and B [out, rank] (f32; anything at rank 0), then the fact
/// book's layer (u32::MAX: none), its number of facts and the addresses of its keys, edits and limits (f32).
#[unsafe(no_mangle)]
pub extern "C" fn lora_new() -> *mut Lora {
    let w = &state().input;
    let (rank, scale) = (w[0] as usize, f32::from_bits(w[1]));
    let layers = model().layers.len();
    let mats = (0..layers).map(|l| core::array::from_fn(|m| (w[2 + 14 * l + 2 * m] as *const f32, w[3 + 14 * l + 2 * m] as *const f32))).collect();
    let f = &w[2 + 14 * layers..];
    let facts = (f[0] != u32::MAX && f[1] > 0).then(|| Facts { layer: f[0] as usize, n: f[1] as usize, keys: f[2] as *const f32, values: f[3] as *const f32, limits: f[4] as *const f32 });
    Box::into_raw(Box::new(Lora { rank, scale, mats, facts }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lora_free(l: *mut Lora) {
    drop(unsafe { Box::from_raw(l) });
}

/// Rows of `s` use `lora` from now on (null: none). Positions already run keep what they had.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_set_lora(s: *mut Seq, lora: *const Lora) {
    unsafe { (*s).lora = lora };
}

/// `Model::forward` with `rows` rows of arguments, then the indices of the wanted rows, from the `input` buffer.
/// Returns where the logits are, until the next call.
#[unsafe(no_mangle)]
pub extern "C" fn forward(rows: usize, rec_row: i32) -> *const f32 {
    let st = state();
    let (args, want) = st.input.split_at(6 * rows);
    let m = st.model.as_mut().expect("init first");
    unsafe { m.forward(args, want, rec_row).as_ptr() }
}

/// Where `forward` recorded its `rec_row`.
#[unsafe(no_mangle)]
pub extern "C" fn record() -> *const f32 {
    model().rec.as_ptr()
}

static mut SUMS: [f32; 2] = [0.0; 2];

/// For the `n` logits in the `input` buffer (as f32): Σ e^((l − max) / temperature), and the same over the tokens
/// `mask` marks (one byte each, or 0 for none). Returns where the two sums are.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn exp_sums(n: usize, max: f32, temperature: f32, mask: *const u8) -> *const f32 {
    let l = slice(state().input.as_ptr() as *const f32, n);
    let (max, inv) = (f32x4_splat(max), f32x4_splat(1.0 / temperature));
    let (mut sum, mut marked) = (f32x4_splat(0.0), f32x4_splat(0.0));
    let body = n - n % 4;
    unsafe {
        for i in (0..body).step_by(4) {
            let e = exp4(f32x4_mul(f32x4_sub(v128_load(l[i..].as_ptr() as *const v128), max), inv));
            sum = f32x4_add(sum, e);
            if !mask.is_null() {
                let m = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(v128_load32_zero(mask.add(i) as *const u32)));
                marked = f32x4_add(marked, f32x4_mul(e, f32x4_convert_u32x4(m)));
            }
        }
        let (mut s, mut k) = (hsum(sum), hsum(marked));
        for i in body..n {
            let e = f32x4_extract_lane::<0>(exp4(f32x4_splat((l[i] - f32x4_extract_lane::<0>(max)) / temperature)));
            s += e;
            if !mask.is_null() && *mask.add(i) != 0 {
                k += e;
            }
        }
        let sums = &mut *(&raw mut SUMS);
        *sums = [s, k];
        sums.as_ptr()
    }
}

/// Logits for the hidden-size vector in the `input` buffer (as f32): through the final norm when `normalize`,
/// else only multiplied by its weights.
#[unsafe(no_mangle)]
pub extern "C" fn head_logits(normalize: u32) -> *const f32 {
    let st = state();
    let m = st.model.as_mut().expect("init first");
    let v = slice(st.input.as_ptr() as *const f32, m.h);
    let norm = slice(m.norm, m.h);
    m.rows.resize(m.h, 0.0);
    if normalize != 0 {
        rms_norm(v, 1, m.h, norm, m.eps, &mut m.rows);
    } else {
        for c in 0..m.h {
            m.rows[c] = v[c] * norm[c];
        }
    }
    m.logits.resize(m.vocab, 0.0);
    matvec(&m.head, &m.rows, 1, &mut m.logits);
    m.logits.as_ptr()
}
