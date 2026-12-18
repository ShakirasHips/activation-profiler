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
    /// 8 (int8 weights [n, d], f32 scale per row) or 4 (packed weights [n, d / 2], a scale per 32 weights: f16, or
    /// with `t` a byte each into the matrix's table of 256 f32 scales, 2026-11-06), or 12 (`q` a packed matrix of
    /// dictionary codes, `matvec_rows_d`).
    bits: u32,
    q: *const u8,
    s: *const u8,
    n: usize,
    d: usize,
    t: *const f32,
}

impl Mat {
    /// Scale `g` of a 4-bit matrix (groups numbered over the whole matrix, row by row).
    #[inline(always)]
    unsafe fn scale(&self, g: usize) -> f32 {
        unsafe {
            if self.t.is_null() {
                half(*(self.s as *const u16).add(g))
            } else {
                *self.t.add(*self.s.add(g) as usize)
            }
        }
    }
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
                let mut acc = [f32x4_splat(0.0); T];
                for g in 0..groups {
                    // Byte j holds weight j in its low four bits and weight j + 16 in its high four, each + 8.
                    let b = v128_load(w.add(g * 16) as *const v128);
                    let lo = widen(i8x16_sub(v128_and(b, mask), eight));
                    let hi = widen(i8x16_sub(u8x16_shr(b, 4), eight));
                    let sc = f32x4_splat(m.scale(o * groups + g));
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
                let mut acc = [f32x4_splat(0.0); T];
                for g in 0..groups {
                    // Byte j holds weight j in its low four bits and weight j + 16 in its high four, each + 8.
                    let b = v128_load(w.add(g * 16) as *const v128);
                    let (lo, hi) = (i8x16_sub(v128_and(b, mask), eight), i8x16_sub(u8x16_shr(b, 4), eight));
                    let wv = [i16x8_extend_low_i8x16(lo), i16x8_extend_high_i8x16(lo), i16x8_extend_low_i8x16(hi), i16x8_extend_high_i8x16(hi)];
                    let sw = m.scale(o * groups + g);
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

/// A packed matrix's header word `i` (dictcode.rs in the profiler writes it: rows, columns, dictionaries, string
/// length 8, then where its parts start).
#[inline(always)]
unsafe fn dq(m: &Mat, i: usize) -> usize {
    unsafe { *(m.q as *const u32).add(i) as usize }
}

/// Row `o` of a packed matrix as int8 at `tmp` (room for d + 528): a code word copies its entry's 8 values and moves
/// on by the entry's length. The integers beyond the dictionary's range are 0 here (`matvec_rows_d` and `dq_unpack`
/// add them from their list). The dictionaries are the matrix's own, or the file's shared ones in `s` (the strings)
/// and `t` (their lengths).
#[inline(always)]
unsafe fn dq_row(m: &Mat, o: usize, tmp: *mut i8) {
    unsafe {
        let b = m.q;
        let (syms, lens) = if dq(m, 3) == 0 { (m.s, m.t as *const u8) } else { (b.add(dq(m, 5)), b.add(dq(m, 6))) };
        let g = *b.add(dq(m, 7) + o) as usize;
        let (sy, ln) = (syms.add(g * 4096 * 8), lens.add(g * 4096));
        let mut p = b.add(dq(m, 9) + *(b.add(dq(m, 8)) as *const u32).add(o) as usize);
        let (mut c, end) = (tmp, tmp.add(m.d));
        // Layouts 1 and 18: an entry is a run of zeros (a second table after the lengths) and then its 8 values.
        if dq(m, 19) % 17 == 1 {
            let zs = ln.add(4096 * if dq(m, 3) == 0 { 16 } else { dq(m, 3) });
            core::ptr::write_bytes(tmp, 0, m.d);
            while c < end {
                let w = (p as *const u32).read_unaligned();
                p = p.add(3);
                let (v0, v1) = ((w & 0xfff) as usize, (w >> 12 & 0xfff) as usize);
                c = c.add(*zs.add(v0) as usize);
                (c as *mut u64).write_unaligned((sy.add(v0 * 8) as *const u64).read_unaligned());
                c = c.add(*ln.add(v0) as usize + *zs.add(v1) as usize);
                (c as *mut u64).write_unaligned((sy.add(v1 * 8) as *const u64).read_unaligned());
                c = c.add(*ln.add(v1) as usize);
            }
            return;
        }
        while c < end {
            let w = (p as *const u32).read_unaligned();
            p = p.add(3);
            let (v0, v1) = ((w & 0xfff) as usize, (w >> 12 & 0xfff) as usize);
            (c as *mut u64).write_unaligned((sy.add(v0 * 8) as *const u64).read_unaligned());
            c = c.add(*ln.add(v0) as usize);
            (c as *mut u64).write_unaligned((sy.add(v1 * 8) as *const u64).read_unaligned());
            c = c.add(*ln.add(v1) as usize);
        }
    }
}

/// `matvec_rows_q` for a matrix of integers held as 12-bit dictionary codes (`bits` 12): the stored weight is
/// `k[o, c] · row[o] · col[c]`, so `x` comes already multiplied by `col` (`xf`, and as i16 in groups `xq`, `xs`).
/// Each output row is decoded once into int8 and multiplied with every input row.
unsafe fn matvec_rows_d(m: &Mat, xq: *const i16, xs: *const f32, xf: *const f32, rows: usize, out: *mut f32, o0: usize, o1: usize) {
    let (n, d) = (m.n, m.d);
    let groups = d / 32;
    unsafe {
        let b = m.q;
        let (esc_off, esc) = (b.add(dq(m, 10)) as *const u32, b.add(dq(m, 11)) as *const u16);
        let gain = b.add(dq(m, 12)) as *const f32;
        let mut tmp = vec![0i8; d + 528];
        for o in o0..o1 {
            dq_row(m, o, tmp.as_mut_ptr());
            let w = tmp.as_ptr() as *const v128;
            let (e0, e1, sc) = (*esc_off.add(o) as usize, *esc_off.add(o + 1) as usize, *gain.add(o));
            for r in 0..rows {
                let (x, s) = (xq.add(r * d) as *const v128, xs.add(r * groups));
                let mut acc = f32x4_splat(0.0);
                for g in 0..groups {
                    let (b0, b1) = (v128_load(w.add(2 * g)), v128_load(w.add(2 * g + 1)));
                    let x = x.add(g * 4);
                    let dot = i32x4_add(
                        i32x4_add(i32x4_dot_i16x8(i16x8_extend_low_i8x16(b0), v128_load(x)), i32x4_dot_i16x8(i16x8_extend_high_i8x16(b0), v128_load(x.add(1)))),
                        i32x4_add(i32x4_dot_i16x8(i16x8_extend_low_i8x16(b1), v128_load(x.add(2))), i32x4_dot_i16x8(i16x8_extend_high_i8x16(b1), v128_load(x.add(3)))),
                    );
                    acc = f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(dot), f32x4_splat(*s.add(g))));
                }
                let mut y = hsum(acc);
                for e in e0..e1 {
                    y += *(esc.add(2 * e + 1) as *const i16) as f32 * *xf.add(r * d + *esc.add(2 * e) as usize);
                }
                *out.add(r * n + o) = y * sc;
            }
        }
    }
}

/// `matvec_rows_q` for 4-bit weights with `x` as i8 in groups of 32 (`xq`, `xs` its scales, `xc` each group's
/// correction from `quantize8`; d a multiple of 128), with relaxed SIMD's i8 · i7 dot product: a weight's four bits as
/// they are stored (0 to 15, so the i7 operand, and the result the same in every engine), sixteen products at once.
/// Four groups go together: each one's sum is exact in i32 (8 · Σ x taken off for the + 8 the stored weights carry),
/// the four are gathered into one vector, and their four scales are widened at once and applied together. Rounding x
/// to 8 bits is the error (2⁻⁸ of its group's largest value): KL 0.0009 on Qwen3.5's answers.
#[cfg(target_feature = "relaxed-simd")]
unsafe fn matvec_rows_q8<const T: usize>(m: &Mat, xq: *const i8, xs: *const f32, xc: *const i32, r0: usize, out: *mut f32, o0: usize, o1: usize) {
    let (n, d) = (m.n, m.d);
    let groups = d / 32;
    let xq: [*const v128; T] = core::array::from_fn(|i| unsafe { xq.add((r0 + i) * d) as *const v128 });
    let xs: [*const f32; T] = core::array::from_fn(|i| unsafe { xs.add((r0 + i) * groups) });
    let xc: [*const i32; T] = core::array::from_fn(|i| unsafe { xc.add((r0 + i) * groups) });
    let (mask, zero) = (u8x16_splat(15), i32x4_splat(0));
    unsafe {
        for o in o0..o1 {
            let w = m.q.add(o * (d / 2));
            let s = (m.s as *const u16).add(o * groups);
            let sb = m.s.add(o * groups);
            let mut acc = [f32x4_splat(0.0); T];
            for g in (0..groups).step_by(4) {
                let sw = if m.t.is_null() {
                    unhalf8(v128_load64_zero(s.add(g) as *const u64)).0
                } else {
                    f32x4(*m.t.add(*sb.add(g) as usize), *m.t.add(*sb.add(g + 1) as usize), *m.t.add(*sb.add(g + 2) as usize), *m.t.add(*sb.add(g + 3) as usize))
                };
                // Byte j holds weight j in its low four bits and weight j + 16 in its high four, each + 8.
                let wv: [(v128, v128); 4] = core::array::from_fn(|j| {
                    let b = v128_load(w.add((g + j) * 16) as *const v128);
                    (v128_and(b, mask), u8x16_shr(b, 4))
                });
                for i in 0..T {
                    let x = xq[i].add(2 * g);
                    let [d0, d1, d2, d3]: [v128; 4] = core::array::from_fn(|j| {
                        let lo = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(x.add(2 * j)), wv[j].0, zero);
                        i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(x.add(2 * j + 1)), wv[j].1, lo)
                    });
                    // [Σd0, Σd1, Σd2, Σd3] by two rounds of pairing lanes.
                    let s01 = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(d0, d1), i32x4_shuffle::<2, 6, 3, 7>(d0, d1));
                    let s23 = i32x4_add(i32x4_shuffle::<0, 4, 1, 5>(d2, d3), i32x4_shuffle::<2, 6, 3, 7>(d2, d3));
                    let sum = i32x4_add(i32x4_shuffle::<0, 1, 4, 5>(s01, s23), i32x4_shuffle::<2, 3, 6, 7>(s01, s23));
                    let sum = i32x4_sub(sum, v128_load(xc[i].add(g) as *const v128));
                    let sc = f32x4_mul(sw, v128_load(xs[i].add(g) as *const v128));
                    acc[i] = f32x4_add(acc[i], f32x4_mul(f32x4_convert_i32x4(sum), sc));
                }
            }
            for i in 0..T {
                *out.add((r0 + i) * n + o) = hsum(acc[i]);
            }
        }
    }
}

/// `x` [rows, d] (d a multiple of 32) as i8 in groups of 32, each scaled so its largest magnitude is 127 (rounded as
/// `quantize` does), the scales, and per group what `matvec_rows_q8` takes off: 8 · Σ x.
#[cfg(target_feature = "relaxed-simd")]
fn quantize8(x: &[f32], rows: usize, d: usize, xq: &mut Vec<i8>, xs: &mut Vec<f32>, xc: &mut Vec<i32>) {
    xq.resize(rows * d, 0);
    xs.resize(rows * d / 32, 0.0);
    xc.resize(rows * d / 32, 0);
    for (g, (xg, qg)) in x[..rows * d].chunks_exact(32).zip(xq.chunks_exact_mut(32)).enumerate() {
        unsafe {
            let v: [v128; 8] = core::array::from_fn(|c| v128_load(xg.as_ptr().add(4 * c) as *const v128));
            let m = v.iter().fold(f32x4_splat(0.0), |m, &v| f32x4_max(m, f32x4_abs(v)));
            let max = f32x4_extract_lane::<0>(m).max(f32x4_extract_lane::<1>(m)).max(f32x4_extract_lane::<2>(m)).max(f32x4_extract_lane::<3>(m));
            let (s, inv) = if max > 0.0 { (max / 127.0, 127.0 / max) } else { (0.0, 0.0) };
            xs[g] = s;
            let inv = f32x4_splat(inv);
            let q = |c: usize| i32x4_trunc_sat_f32x4(round4(f32x4_mul(v[c], inv)));
            let h = |c: usize| i16x8_narrow_i32x4(q(2 * c), q(2 * c + 1));
            let (b0, b1) = (i8x16_narrow_i16x8(h(0), h(1)), i8x16_narrow_i16x8(h(2), h(3)));
            v128_store(qg.as_mut_ptr() as *mut v128, b0);
            v128_store(qg.as_mut_ptr().add(16) as *mut v128, b1);
            let eight = i8x16_splat(8);
            let c = i32x4_relaxed_dot_i8x16_i7x16_add(b1, eight, i32x4_relaxed_dot_i8x16_i7x16_add(b0, eight, i32x4_splat(0)));
            xc[g] = i32x4_extract_lane::<0>(c) + i32x4_extract_lane::<1>(c) + i32x4_extract_lane::<2>(c) + i32x4_extract_lane::<3>(c);
        }
    }
}

/// Whether a hybrid model's 4-bit products take their inputs at 8 bits (`matvec_rows_q8`; set by `init_hybrid` in a
/// build with relaxed SIMD). SmolLM2 and the guesser keep 16.
static mut I8_INPUTS: bool = false;

/// Which kernels this build has: 1 with relaxed SIMD's i8 dot product (a hybrid model's inputs at 8 bits), else 0.
#[unsafe(no_mangle)]
pub extern "C" fn relaxed() -> u32 {
    cfg!(target_feature = "relaxed-simd") as u32
}

/// `x` [rows, d] (d a multiple of 32) as i16 in groups of 32, each scaled so its largest magnitude is 32,767
/// (int8 weights reach ±127, so eight products of a lane stay far inside i32), and the scales.
/// Rounded half away from zero, as `f32::round`, in four lanes: v − trunc(v) is exact.
#[inline(always)]
fn round4(v: v128) -> v128 {
    let t = f32x4_trunc(v);
    let up = f32x4_ge(f32x4_abs(f32x4_sub(v, t)), f32x4_splat(0.5));
    let sign_one = v128_or(v128_and(v, f32x4_splat(-0.0)), f32x4_splat(1.0));
    f32x4_add(t, v128_and(up, sign_one))
}

fn quantize(x: &[f32], rows: usize, d: usize, xq: &mut Vec<i16>, xs: &mut Vec<f32>) {
    xq.resize(rows * d, 0);
    xs.resize(rows * d / 32, 0.0);
    for (g, (xg, qg)) in x[..rows * d].chunks_exact(32).zip(xq.chunks_exact_mut(32)).enumerate() {
        unsafe {
            let v: [v128; 8] = core::array::from_fn(|c| v128_load(xg.as_ptr().add(4 * c) as *const v128));
            let m = v.iter().fold(f32x4_splat(0.0), |m, &v| f32x4_max(m, f32x4_abs(v)));
            let max = f32x4_extract_lane::<0>(m).max(f32x4_extract_lane::<1>(m)).max(f32x4_extract_lane::<2>(m)).max(f32x4_extract_lane::<3>(m));
            let (s, inv) = if max > 0.0 { (max / 32767.0, 32767.0 / max) } else { (0.0, 0.0) };
            xs[g] = s;
            // As `(v * inv).round() as i16` (which saturates; so does the narrowing).
            let inv = f32x4_splat(inv);
            let q = |c: usize| i32x4_trunc_sat_f32x4(round4(f32x4_mul(v[c], inv)));
            for c in 0..4 {
                v128_store(qg.as_mut_ptr().add(8 * c) as *mut v128, i16x8_narrow_i32x4(q(2 * c), q(2 * c + 1)));
            }
        }
    }
}

/// Scratch for `quantize`, shared by every matvec (on the calling thread; helpers only read it).
static mut XQ: Vec<i16> = Vec::new();
static mut XS: Vec<f32> = Vec::new();
static mut XD: Vec<f32> = Vec::new();
#[cfg(target_feature = "relaxed-simd")]
static mut XQ8: Vec<i8> = Vec::new();
#[cfg(target_feature = "relaxed-simd")]
static mut XS8: Vec<f32> = Vec::new();
#[cfg(target_feature = "relaxed-simd")]
static mut XC8: Vec<i32> = Vec::new();

/// Work to share between threads: up to four matrix products of one input (`mats`, `outs`; the input as i16 in
/// groups with their scales, from `quantize`, or as f32 when `q` is null) for `rows` rows, or, when `each` is set,
/// `n` calls of it (`each(ctx, i)`, as the function `each` makes them; only the threaded build shares those).
#[derive(Clone, Copy)]
#[cfg_attr(not(target_feature = "atomics"), allow(dead_code))]
struct Job {
    mats: [*const Mat; 4],
    outs: [*mut f32; 4],
    k: usize,
    q: *const i16,
    s: *const f32,
    /// The input also as i8, with its scales and each group's correction (`quantize8`), for the 4-bit products, when
    /// not null.
    #[cfg_attr(not(target_feature = "relaxed-simd"), allow(dead_code))]
    q8: *const i8,
    #[cfg_attr(not(target_feature = "relaxed-simd"), allow(dead_code))]
    s8: *const f32,
    #[cfg_attr(not(target_feature = "relaxed-simd"), allow(dead_code))]
    c8: *const u8,
    x: *const f32,
    rows: usize,
    each: Option<unsafe fn(*const u8, usize)>,
    ctx: *const u8,
    n: usize,
}

impl Job {
    const NONE: Job = Job {
        mats: [core::ptr::null(); 4],
        outs: [core::ptr::null_mut(); 4],
        k: 0,
        q: core::ptr::null(),
        s: core::ptr::null(),
        q8: core::ptr::null(),
        s8: core::ptr::null(),
        c8: core::ptr::null(),
        x: core::ptr::null(),
        rows: 0,
        each: None,
        ctx: core::ptr::null(),
        n: 0,
    };
}

/// Product `i` of `job`: its output rows `o0..o1`, for every input row, four input rows at a time.
unsafe fn run(job: &Job, i: usize, o0: usize, o1: usize) {
    let m = unsafe { &*job.mats[i] };
    let (rows, out) = (job.rows, job.outs[i]);
    let mut r = 0;
    unsafe {
        if m.bits == 12 {
            return matvec_rows_d(m, job.q, job.s, job.x, rows, out, o0, o1);
        }
        #[cfg(target_feature = "relaxed-simd")]
        if !job.q8.is_null() && m.bits == 4 {
            let (q, s, c) = (job.q8, job.s8, job.c8 as *const i32);
            while r + 4 <= rows {
                matvec_rows_q8::<4>(m, q, s, c, r, out, o0, o1);
                r += 4;
            }
            match rows - r {
                3 => matvec_rows_q8::<3>(m, q, s, c, r, out, o0, o1),
                2 => matvec_rows_q8::<2>(m, q, s, c, r, out, o0, o1),
                1 => matvec_rows_q8::<1>(m, q, s, c, r, out, o0, o1),
                _ => {}
            }
            return;
        }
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
    matvecs(x, rows, &mut [(m, out)]);
}

/// `matvec` of up to four matrices of the same input as one job: the input is rounded once, and the threads meet
/// once at the end instead of after each product.
fn matvecs(x: &[f32], rows: usize, products: &mut [(&Mat, &mut [f32])]) {
    let d = products[0].0.d;
    assert!(products.len() <= 4 && x.len() >= rows * d);
    // Packed matrices of one input share its column steps: the input takes them once. Others beside them (a
    // DeltaNet's two small matrices) are a job of their own.
    let packed = products.iter().filter(|(m, _)| m.bits == 12).count();
    if packed > 0 && packed < products.len() {
        products.sort_by_key(|(m, _)| m.bits != 12);
        let (a, b) = products.split_at_mut(packed);
        matvecs(x, rows, a);
        return matvecs(x, rows, b);
    }
    let x = if products[0].0.bits == 12 {
        let m = products[0].0;
        assert!(d % 32 == 0);
        let xd = unsafe { &mut *(&raw mut XD) };
        xd.clear();
        let col = unsafe { core::slice::from_raw_parts(m.q.add(dq(m, 13)) as *const f32, d) };
        for r in x[..rows * d].chunks_exact(d) {
            xd.extend(r.iter().zip(col).map(|(a, b)| a * b));
        }
        &xd[..]
    } else {
        x
    };
    let mut job = Job { x: x.as_ptr(), rows, k: products.len(), ..Job::NONE };
    for (i, (m, out)) in products.iter_mut().enumerate() {
        assert!(m.d == d && out.len() >= rows * m.n && (m.bits != 4 || d % 32 == 0));
        (job.mats[i], job.outs[i]) = (*m as *const Mat, out.as_mut_ptr());
    }
    unsafe {
        // 4-bit products of a hybrid model take the input at 8 bits where the build can; the rest at 16.
        #[cfg(target_feature = "relaxed-simd")]
        let (eight, sixteen) = if *(&raw const I8_INPUTS) && d % 128 == 0 {
            (products.iter().any(|(m, _)| m.bits == 4), products.iter().any(|(m, _)| m.bits != 4))
        } else {
            (false, true)
        };
        #[cfg(not(target_feature = "relaxed-simd"))]
        let sixteen = true;
        #[cfg(target_feature = "relaxed-simd")]
        if eight {
            let (xq, xs, xc) = (&mut *(&raw mut XQ8), &mut *(&raw mut XS8), &mut *(&raw mut XC8));
            quantize8(x, rows, d, xq, xs, xc);
            (job.q8, job.s8, job.c8) = (xq.as_ptr(), xs.as_ptr(), xc.as_ptr() as *const u8);
        }
        if sixteen && d % 32 == 0 {
            let (xq, xs) = (&mut *(&raw mut XQ), &mut *(&raw mut XS));
            quantize(x, rows, d, xq, xs);
            (job.q, job.s) = (xq.as_ptr(), xs.as_ptr());
        }
        #[cfg(target_feature = "atomics")]
        if threads::parallel(&job) {
            return;
        }
        for i in 0..job.k {
            run(&job, i, 0, (*job.mats[i]).n);
        }
    }
}

/// `f(i)` for every i in 0..n, shared with the helper threads where there are any: in no set order and at once, so
/// `f(i)` writes only what is its own and reads nothing another i writes.
fn each<F: Fn(usize)>(n: usize, f: F) {
    #[cfg(target_feature = "atomics")]
    {
        unsafe fn call<F: Fn(usize)>(ctx: *const u8, i: usize) {
            unsafe { (*(ctx as *const F))(i) }
        }
        let job = Job { each: Some(call::<F>), ctx: &f as *const F as *const u8, n, ..Job::NONE };
        if unsafe { threads::parallel(&job) } {
            return;
        }
    }
    for i in 0..n {
        f(i);
    }
}

/// With shared memory (the threaded build, guesser-wasm-mt.js), helper threads share each job: the same module
/// instantiated in other workers on the same memory, each running `thread_main` with a stack of its own. A job is
/// cut into chunks (CHUNK output rows of a product, or one call of `each`'s function), which the calling thread and
/// the helpers claim from one counter until none are left. The counter (`NEXT`) holds the job's generation and
/// chunk count with the next chunk, in one 64-bit word, so a helper can only claim a chunk of the job it read, and
/// the job stays put until every chunk claimed is done (the caller waits for that). Jobs come back to back within a
/// step, so helpers spin a while before they sleep.
#[cfg(target_feature = "atomics")]
mod threads {
    use super::{Job, run};
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

    const CHUNK: usize = 16;
    /// About a millisecond of spinning before a helper sleeps.
    const SPIN: u32 = 300_000;
    static mut JOB: Job = Job::NONE;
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

    /// Chunk `c` of `job`: one call of its function, or CHUNK output rows of one of its products (each product's
    /// chunks after the ones before it).
    unsafe fn chunk(job: &Job, mut c: usize) {
        if let Some(f) = job.each {
            return unsafe { f(job.ctx, c) };
        }
        for i in 0..job.k {
            let n = unsafe { (*job.mats[i]).n };
            let chunks = n.div_ceil(CHUNK);
            if c < chunks {
                return unsafe { run(job, i, c * CHUNK, ((c + 1) * CHUNK).min(n)) };
            }
            c -= chunks;
        }
    }

    /// Claims and does chunks of generation `g` until none are left.
    unsafe fn work(g: u32) {
        while let Some(c) = claim(g) {
            // The job can't change while a chunk of it is claimed and not done.
            unsafe { chunk(&*(&raw const JOB), c) };
            DONE.fetch_add(1, Release);
        }
    }

    /// Shares `job` with the helpers and does it with them; false if there are none, or it is too small to share.
    pub unsafe fn parallel(job: &Job) -> bool {
        if HELPERS.load(Relaxed) == 0 {
            return false;
        }
        let chunks = if job.each.is_some() {
            if job.n < 2 {
                return false;
            }
            job.n
        } else {
            let mats = || job.mats[..job.k].iter().map(|&m| unsafe { &*m });
            if mats().map(|m| m.n * m.d * job.rows).sum::<usize>() < 1 << 17 || mats().map(|m| m.n).sum::<usize>() < 2 * CHUNK {
                return false;
            }
            mats().map(|m| m.n.div_ceil(CHUNK)).sum()
        } as u32;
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
                *y = v * m.scale(i * (m.d / 32) + g);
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

/// Rotary tables [position, rot / 2] for rotating `rot` dimensions of a head, as guesser.js computes them: the
/// frequency in f32, the angle rounded to f32, its cosine in f64.
fn rope_tables(rot: usize, theta: f32, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot / 2;
    let (mut cos, mut sin) = (vec![0.0; max_pos * half], vec![0.0; max_pos * half]);
    for i in 0..half {
        let f = (1.0 / (theta as f64).powf((2 * i) as f64 / rot as f64)) as f32;
        for p in 0..max_pos {
            let a = (p as f32 * f) as f64;
            cos[p * half + i] = a.cos() as f32;
            sin[p * half + i] = a.sin() as f32;
        }
    }
    (cos, sin)
}

/// RMS norm of `y` in place, with weights `w`.
fn norm_in_place(y: &mut [f32], w: &[f32], eps: f32) {
    let inv = 1.0 / (unsafe { dot(y.as_ptr(), y.as_ptr(), y.len()) } / y.len() as f32 + eps).sqrt();
    for (y, w) in y.iter_mut().zip(w) {
        *y *= inv * w;
    }
}

/// `y` scaled to length `to` (as the DeltaNet's l2norm: ε 1e-6 added to the squares' sum).
fn l2_norm(y: &mut [f32], to: f32) {
    let s = to / (unsafe { dot(y.as_ptr(), y.as_ptr(), y.len()) } + 1e-6).sqrt();
    unsafe { scale_by(s, y.as_mut_ptr(), y.len()) };
}

/// `x *= p` over `n` values.
#[inline(always)]
unsafe fn scale_by(p: f32, x: *mut f32, n: usize) {
    unsafe {
        let pv = f32x4_splat(p);
        let body = n - n % 4;
        for c in (0..body).step_by(4) {
            let o = x.add(c) as *mut v128;
            v128_store(o, f32x4_mul(v128_load(o), pv));
        }
        for c in body..n {
            *x.add(c) *= p;
        }
    }
}

/// Positions in a block of a hybrid model's attention (`attend_block`). A row's blocks depend only on its position,
/// so it gets the same numbers whether it is run alone or with others, at the start of a prompt or after a state
/// was loaded.
const BLOCK: usize = 128;
/// The widest head, and the most heads sharing a KV head, that `attend_block`'s callers keep a block's parts of on the
/// stack.
const MAX_HD: usize = 256;
const MAX_GROUP: usize = 8;

/// `x` as IEEE half precision (rounded to nearest, ties to even), saturating at ±65,504 (a NaN too): a hybrid
/// model's keys and values are kept this way.
fn to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let (sign, a) = (((b >> 16) & 0x8000) as u16, b & 0x7fff_ffff);
    if a > 0x477f_e000 {
        return sign | 0x7bff;
    }
    if a < 0x3880_0000 {
        // Below 2^-14: a subnormal half, m · 2^-24 (m = 1,024 is the least normal one, as it should be).
        return sign | (f32::from_bits(a) * 16_777_216.0).round_ties_even() as u16;
    }
    let (e, m) = ((a >> 23) - 112, a & 0x7f_ffff);
    let (h, rest) = ((e << 10) | (m >> 13), m & 0x1fff);
    // A carry out of the mantissa moves to the next exponent, as it should.
    sign | (h + (rest > 0x1000 || (rest == 0x1000 && h & 1 == 1)) as u32) as u16
}

/// Eight halves (`to_half`) as two f32x4, exactly (subnormals too): each moved to the top of a lane, shifted so its
/// exponent and mantissa sit where an f32's do (the sign stays), then times 2^112 for the exponents' bias.
#[inline(always)]
fn unhalf8(h: v128) -> (v128, v128) {
    let z = i32x4_splat(0);
    let lo = i8x16_shuffle::<16, 16, 0, 1, 16, 16, 2, 3, 16, 16, 4, 5, 16, 16, 6, 7>(h, z);
    let hi = i8x16_shuffle::<16, 16, 8, 9, 16, 16, 10, 11, 16, 16, 12, 13, 16, 16, 14, 15>(h, z);
    let f = |w: v128| f32x4_mul(v128_and(i32x4_shr(w, 3), i32x4_splat(0x8fff_e000u32 as i32)), f32x4_splat(f32::from_bits(0x7780_0000)));
    (f(lo), f(hi))
}

/// The attention of the `G` heads that share a KV head (`qs`: each one's query) to positions j0..j0 + n (`at(j)`:
/// where position j's key and value are, as halves, 8 · `V8` of each) for one row: each key and value is read and
/// widened once for the group. Per head e, its scores in `p[e]`, and into `parts[e]` [o (hd), m, s] their largest m,
/// s = Σ e^(score − m) and o = Σ e^(score − m) · value (`fold` puts a row's blocks together).
#[inline(never)]
unsafe fn attend_group<const V8: usize, const G: usize>(qs: &[*const f32; MAX_GROUP], at: &dyn Fn(usize) -> (*const u16, *const u16), j0: usize, n: usize, scale: f32, p: &mut [[f32; BLOCK]; MAX_GROUP], parts: &[*mut f32; MAX_GROUP]) {
    unsafe {
        for j in 0..n {
            let k = at(j0 + j).0;
            let mut acc = [f32x4_splat(0.0); G];
            for c in 0..V8 {
                let (k0, k1) = unhalf8(v128_load(k.add(8 * c) as *const v128));
                for e in 0..G {
                    let q = qs[e].add(8 * c);
                    acc[e] = f32x4_add(f32x4_add(acc[e], f32x4_mul(v128_load(q as *const v128), k0)), f32x4_mul(v128_load(q.add(4) as *const v128), k1));
                }
            }
            for e in 0..G {
                p[e][j] = hsum(acc[e]) * scale;
            }
        }
        let mut pv = [f32x4_splat(0.0); G];
        for e in 0..G {
            let p = &mut p[e][..n];
            let m = p.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mv = f32x4_splat(m);
            map4(p, |v| exp4(f32x4_sub(v, mv)));
            *parts[e].add(8 * V8) = m;
            *parts[e].add(8 * V8 + 1) = p.iter().sum::<f32>();
            core::slice::from_raw_parts_mut(parts[e], 8 * V8).fill(0.0);
        }
        for j in 0..n {
            let v = at(j0 + j).1;
            for e in 0..G {
                pv[e] = f32x4_splat(p[e][j]);
            }
            for c in 0..V8 {
                let (v0, v1) = unhalf8(v128_load(v.add(8 * c) as *const v128));
                for e in 0..G {
                    let o = parts[e].add(8 * c) as *mut v128;
                    v128_store(o, f32x4_add(v128_load(o), f32x4_mul(pv[e], v0)));
                    v128_store(o.add(1), f32x4_add(v128_load(o.add(1)), f32x4_mul(pv[e], v1)));
                }
            }
        }
    }
}

/// `attend_group` for `g` heads of size `hd` (sizes `hybrid_attention` allows).
#[inline(always)]
unsafe fn attend_block(hd: usize, g: usize, qs: &[*const f32; MAX_GROUP], at: &dyn Fn(usize) -> (*const u16, *const u16), j0: usize, n: usize, scale: f32, p: &mut [[f32; BLOCK]; MAX_GROUP], parts: &[*mut f32; MAX_GROUP]) {
    macro_rules! go {
        ($($hd:literal => $v8:literal),*) => {
            match (hd, g) {
                $(
                    ($hd, 1) => attend_group::<$v8, 1>(qs, at, j0, n, scale, p, parts),
                    ($hd, 2) => attend_group::<$v8, 2>(qs, at, j0, n, scale, p, parts),
                    ($hd, 4) => attend_group::<$v8, 4>(qs, at, j0, n, scale, p, parts),
                    ($hd, 8) => attend_group::<$v8, 8>(qs, at, j0, n, scale, p, parts),
                )*
                _ => unreachable!("checked by hybrid_attention"),
            }
        };
    }
    unsafe { go!(64 => 8, 128 => 16, 256 => 32) }
}

/// Whether `attend_block` has a kernel for heads of size `hd`, `g` to a KV head.
fn hybrid_attention(hd: usize, g: usize) -> bool {
    [64, 128, 256].contains(&hd) && [1, 2, 4, 8].contains(&g)
}

/// A DeltaNet head's memory read for key `k` after it decays: `read` = Σ_j k[j] · (decay · M[j]) over its rows M[j]
/// (dv wide; the same sums as the forward's, which stores decay · M[j] first), the memory left as it is.
#[inline(always)]
unsafe fn delta_read(mem: *const f32, k: &[f32], decay: f32, dv: usize, read: *mut f32) {
    unsafe {
        let dc = f32x4_splat(decay);
        for c in (0..dv).step_by(4) {
            v128_store(read.add(c) as *mut v128, f32x4_splat(0.0));
        }
        for (j, &kj) in k.iter().enumerate() {
            let (m, kv) = (mem.add(j * dv), f32x4_splat(kj));
            for c in (0..dv).step_by(4) {
                let o = read.add(c) as *mut v128;
                v128_store(o, f32x4_add(v128_load(o), f32x4_mul(kv, f32x4_mul(v128_load(m.add(c) as *const v128), dc))));
            }
        }
    }
}

/// A DeltaNet head's output for query `q` from its memory as it would be after an update (decay · M[j] + k[j] · δ),
/// the memory left as it is: `out` = Σ_j q[j] · that, the same sums as the forward's.
#[inline(always)]
unsafe fn delta_peek(mem: *const f32, k: &[f32], decay: f32, delta: *const f32, q: &[f32], dv: usize, out: *mut f32) {
    unsafe {
        let dc = f32x4_splat(decay);
        for c in (0..dv).step_by(4) {
            v128_store(out.add(c) as *mut v128, f32x4_splat(0.0));
        }
        for j in 0..k.len() {
            let (m, kv, qv) = (mem.add(j * dv), f32x4_splat(k[j]), f32x4_splat(q[j]));
            for c in (0..dv).step_by(4) {
                let nm = f32x4_add(f32x4_mul(v128_load(m.add(c) as *const v128), dc), f32x4_mul(kv, v128_load(delta.add(c) as *const v128)));
                let o = out.add(c) as *mut v128;
                v128_store(o, f32x4_add(v128_load(o), f32x4_mul(qv, nm)));
            }
        }
    }
}

/// A DeltaNet head's memory updated: M[j] = decay · M[j] + k[j] · δ, as the forward computes it.
#[inline(always)]
unsafe fn delta_apply(mem: *mut f32, k: &[f32], decay: f32, delta: *const f32, dv: usize) {
    unsafe {
        let dc = f32x4_splat(decay);
        for (j, &kj) in k.iter().enumerate() {
            let (m, kv) = (mem.add(j * dv), f32x4_splat(kj));
            for c in (0..dv).step_by(4) {
                let mp = m.add(c) as *mut v128;
                v128_store(mp, f32x4_add(f32x4_mul(v128_load(mp), dc), f32x4_mul(kv, v128_load(delta.add(c) as *const v128))));
            }
        }
    }
}

/// e^x for one value, as `exp4`.
fn exp1(x: f32) -> f32 {
    f32x4_extract_lane::<0>(exp4(f32x4_splat(x)))
}

/// Folds the next block's `part` [o (hd), m, s] (`attend_block`) into `run`, the blocks before it folded the same way
/// (the first block's part as it is).
unsafe fn fold(hd: usize, run: *mut f32, part: *const f32) {
    unsafe {
        let (m0, m1) = (*run.add(hd), *part.add(hd));
        let m = m0.max(m1);
        let (a, c) = (exp1(m0 - m), exp1(m1 - m));
        *run.add(hd + 1) = *run.add(hd + 1) * a + *part.add(hd + 1) * c;
        *run.add(hd) = m;
        let (av, cv) = (f32x4_splat(a), f32x4_splat(c));
        let body = hd - hd % 4;
        for i in (0..body).step_by(4) {
            let (r, p) = (run.add(i) as *mut v128, part.add(i) as *const v128);
            v128_store(r, f32x4_add(f32x4_mul(v128_load(r), av), f32x4_mul(v128_load(p), cv)));
        }
        for i in body..hd {
            *run.add(i) = *run.add(i) * a + *part.add(i) * c;
        }
    }
}

/// The head's output from its folded blocks `run` [o (hd), m, s]: o / s.
unsafe fn unfold(hd: usize, run: *const f32, out: *mut f32) {
    unsafe {
        let inv = 1.0 / *run.add(hd + 1);
        for i in 0..hd {
            *out.add(i) = *run.add(i) * inv;
        }
    }
}

// ------------------------------------------------------------------------------------------- model

/// `init_hybrid`'s description: words before the first layer's, and each layer's.
const HYBRID_HEADER: usize = 29;
const HYBRID_LAYER: usize = 55;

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
/// none). For a hybrid model (`Hybrid`): keys and values of its attention layers only, and its DeltaNet layers'
/// state as of the sequence's last position (`delta`: each layer's memory [head, dk, dv], then each layer's last
/// kernel − 1 convolution inputs [kernel − 1, conv_dim], oldest first), with copies of it saved by `seq_save`.
pub struct Seq {
    cap: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    /// A hybrid model's keys and values instead, as halves (`to_half`), [run, position, kv_dim] each.
    kh: Vec<u16>,
    vh: Vec<u16>,
    lora: *const Lora,
    delta: Vec<f32>,
    saved: Vec<Vec<f32>>,
    /// The last forward's rows' final hidden states (after the final norm) and their positions, for the MTP head.
    hid: Vec<f32>,
    hid_pos: Vec<usize>,
    /// The MTP head's keys and values (halves) for the rows it has drafted from since `mtp_begin`, and how many.
    mk: Vec<u16>,
    mv: Vec<u16>,
    mtp_n: usize,
    /// A speculative forward's last row's DeltaNet updates, kept back until `seq_commit` (or dropped by
    /// `seq_discard`): per DeltaNet layer, each head's normed key, δ and decay, then the row's convolution input.
    pending: Vec<f32>,
    has_pending: bool,
}

/// A LoRA update of every layer's q, k, v, o, gate, up and down: per matrix, A [rank, in] and B [out, rank] (f32,
/// in memory from `alloc`), and the package's fact book if it has one. A hybrid model's layers use the same eight
/// places by kind (`LORA_*`): an attention layer's q, k, v, o, gate, up, down and its output gate; a DeltaNet layer's
/// qkv, z and out in the first three, gate, up and down as any layer's.
pub struct Lora {
    rank: usize,
    scale: f32,
    /// [layer][matrix] = (A, B), null where a layer has no such matrix.
    mats: Vec<[(*const f32, *const f32); 8]>,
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

// A package's matrices in `Lora::mats`: a Llama layer's seven in its order; a hybrid layer's by kind.
const LORA_Q: usize = 0;
const LORA_K: usize = 1;
const LORA_V: usize = 2;
const LORA_O: usize = 3;
const LORA_GATE: usize = 4;
const LORA_UP: usize = 5;
const LORA_DOWN: usize = 6;
const LORA_GATE_OUT: usize = 7;
const LORA_QKV: usize = 0;
const LORA_Z: usize = 1;
const LORA_OUT: usize = 2;

/// Adds `out[r] += scale · B (A x[r])` (x [rows, d], out [rows, n]) for the rows whose sequence has an update.
unsafe fn lora_rows(args: &[u32], l: usize, m: usize, x: &[f32], d: usize, out: &mut [f32], n: usize) {
    let mut t = [0f32; 64];
    for r in 0..args.len() / 6 {
        let s = unsafe { &*(args[6 * r + 1] as *const Seq) };
        if s.lora.is_null() {
            continue;
        }
        let lo = unsafe { &*s.lora };
        if lo.rank == 0 || lo.mats[l][m].0.is_null() {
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

/// A Gated DeltaNet layer's mixer (Qwen3.5's linear attention): the projections of the convolution's input
/// (queries, keys and values of every head, `conv_dim` wide), of the output gate z, of b (→ β, how much a token
/// writes) and a (→ the memory's decay), and of the output; the depthwise causal convolution's weights
/// [conv_dim, kernel]; and per head dt_bias, −exp(A_log) and the output norm's weights [dv].
#[derive(Clone, Copy)]
struct Delta {
    qkv: Mat,
    z: Mat,
    b: Mat,
    a: Mat,
    out: Mat,
    conv: *const f32,
    dt_bias: *const f32,
    neg_a: *const f32,
    norm: *const f32,
}

/// A gated attention layer's mixer: queries, their output gate, keys, values and output, and the per-head norms
/// of queries and keys.
#[derive(Clone, Copy)]
struct GatedAttn {
    q: Mat,
    g: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: *const f32,
    k_norm: *const f32,
}

#[derive(Clone, Copy)]
enum Mixer {
    Delta(Delta),
    Attn(GatedAttn),
}

#[derive(Clone, Copy)]
struct HybridLayer {
    ln1: *const f32,
    ln2: *const f32,
    mixer: Mixer,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// A model whose layers mix tokens either with gated attention or with a Gated DeltaNet (Qwen3.5, `init_hybrid`):
/// every layer's FFN and norms as Llama's, attention with a norm on each head's queries and keys, rotation of only
/// their first `Model::rot` dimensions and its output times sigmoid(gate); a DeltaNet layer keeps a memory per head
/// [dk, dv] in its sequence instead of keys and values. No packages, fact books or parent sequences.
struct Hybrid {
    layers: Vec<HybridLayer>,
    /// DeltaNet value heads, its key heads (as many, or fewer, each shared by `heads / key_heads` value heads in a
    /// row: the 4B's 16 for 32), their key and value sizes, and its convolution's width.
    heads: usize,
    key_heads: usize,
    dk: usize,
    dv: usize,
    kernel: usize,
    n_attn: usize,
    n_delta: usize,
    // Working memory.
    qkv: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
    gate: Vec<f32>,
    conv: Vec<f32>,
    core: Vec<f32>,
    mem: Vec<f32>,
    /// Per row, where its sequence's DeltaNet memory, and its keys and values, are in the layer (for the helper
    /// threads, which share a layer's heads).
    mems: Vec<*mut f32>,
    kvs: Vec<(*mut u16, *mut u16)>,
    /// Per row of an attention layer: the position its rotation is for, and the slot of its key and value (and so
    /// how many it attends to: slot + 1).
    slots: Vec<(usize, usize)>,
    /// The MTP head's input rows, [row, normed embedding | normed hidden state].
    cat: Vec<f32>,
    /// Attention blocks' parts, [row, KV head, block, head of the group, hd + 2] (`attend_block`).
    parts: Vec<f32>,
    /// Each DeltaNet layer's convolution weights as [kernel, conv_dim], for four channels at a time.
    conv_t: Vec<f32>,
}

impl Hybrid {
    fn conv_dim(&self) -> usize {
        2 * self.key_heads * self.dk + self.heads * self.dv
    }

    /// A sequence's DeltaNet state: every layer's memory, then every layer's convolution inputs.
    fn state_len(&self) -> usize {
        self.n_delta * (self.heads * self.dk * self.dv + (self.kernel - 1) * self.conv_dim())
    }
}

/// Qwen3.5's multi-token prediction head (`init_mtp`, from `scripts/mtp_export.py`'s file): from the model's final
/// hidden state at a position (after the final norm) and the next token's embedding, each normed and the two put
/// together (fc), one gated attention layer with its FFN, a final norm and a draft output layer over the most frequent
/// tokens (`ids`, their page ids) guess the token after it. Its keys and values are each sequence's own, for the rows
/// of the reply it is drafting for (`Seq::mk`).
#[derive(Clone, Copy)]
struct Mtp {
    fc: Mat,
    norm_e: *const f32,
    norm_h: *const f32,
    norm: *const f32,
    ln1: *const f32,
    ln2: *const f32,
    attn: GatedAttn,
    gate: Mat,
    up: Mat,
    down: Mat,
    head: Mat,
    ids: *const u32,
}

/// Whether the forward running is speculative (`forward_spec`): its last row's DeltaNet updates are kept back.
static mut SPEC: bool = false;

struct Model {
    mtp: Option<Mtp>,
    h: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// Dimensions of each head the rotation turns (hd, or fewer for a hybrid model's partial rotation).
    rot: usize,
    hybrid: Option<Hybrid>,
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
        let mat = |i: usize| Mat { bits: w[i], q: w[i + 1] as *const u8, s: w[i + 2] as *const u8, n: at(i + 3), d: at(i + 4), t: core::ptr::null() };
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
        let (cos, sin) = rope_tables(hd, theta, max_pos);
        Model {
            mtp: None,
            h,
            nh,
            nkv,
            hd,
            rot: hd,
            hybrid: None,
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
        let half = self.rot / 2;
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
        if self.hybrid.is_some() {
            return unsafe { self.forward_hybrid(args, want) };
        }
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
        self.head_rows(want)
    }

    /// The output layer for all wanted rows of the residual stream at once, through the final norm.
    fn head_rows(&mut self, want: &[u32]) -> &[f32] {
        let h = self.h;
        self.rows.resize(want.len() * h, 0.0);
        for (i, &r) in want.iter().enumerate() {
            let r = r as usize;
            rms_norm(&self.x[r * h..(r + 1) * h], 1, h, slice(self.norm, h), self.eps, &mut self.rows[i * h..(i + 1) * h]);
        }
        self.logits.resize(want.len() * self.vocab, 0.0);
        matvec(&self.head, &self.rows, want.len(), &mut self.logits);
        &self.logits
    }

    /// A hybrid model from the description `init_hybrid` documents.
    fn new_hybrid(w: &[u32]) -> Model {
        let at = |i: usize| w[i] as usize;
        // Six words a matrix: bits, weights, scales, rows, columns, and the scales' table (0 for f16 scales).
        let mat = |i: usize| Mat { bits: w[i], q: w[i + 1] as *const u8, s: w[i + 2] as *const u8, n: at(i + 3), d: at(i + 4), t: w[i + 5] as *const f32 };
        let (h, nh, nkv, hd, inter, vocab, n, rot, max_pos) = (at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7), at(8));
        let (eps, theta) = (f32::from_bits(w[9]), f32::from_bits(w[10]));
        let (mut layers, mut n_attn, mut n_delta) = (Vec::new(), 0, 0);
        for l in 0..n {
            let b = HYBRID_HEADER + HYBRID_LAYER * l;
            let ptr = |i: usize| w[b + i] as *const f32;
            let m = |i: usize| mat(b + 21 + 6 * i);
            let mixer = if w[b] == 0 {
                n_attn += 1;
                Mixer::Attn(GatedAttn { q: m(0), g: m(1), k: m(2), v: m(3), o: m(4), q_norm: ptr(51), k_norm: ptr(52) })
            } else {
                n_delta += 1;
                Mixer::Delta(Delta { qkv: m(0), z: m(1), b: m(2), a: m(3), out: m(4), conv: ptr(51), dt_bias: ptr(52), neg_a: ptr(53), norm: ptr(54) })
            };
            layers.push(HybridLayer { ln1: ptr(1), ln2: ptr(2), mixer, gate: mat(b + 3), up: mat(b + 9), down: mat(b + 15) });
        }
        assert!(hybrid_attention(hd, nh / nkv), "no attention kernel for heads of {hd}, {} to a KV head", nh / nkv);
        let (cos, sin) = rope_tables(rot, theta, max_pos);
        let mut hybrid = Hybrid {
            layers,
            heads: at(24),
            dk: at(25),
            dv: at(26),
            kernel: at(27),
            key_heads: at(28),
            n_attn,
            n_delta,
            qkv: Vec::new(),
            z: Vec::new(),
            b: Vec::new(),
            a: Vec::new(),
            gate: Vec::new(),
            conv: Vec::new(),
            core: Vec::new(),
            mem: Vec::new(),
            mems: Vec::new(),
            kvs: Vec::new(),
            slots: Vec::new(),
            cat: Vec::new(),
            parts: Vec::new(),
            conv_t: Vec::new(),
        };
        let cd = hybrid.conv_dim();
        for ly in &hybrid.layers {
            if let Mixer::Delta(d) = ly.mixer {
                let w = slice(d.conv, cd * hybrid.kernel);
                hybrid.conv_t.extend((0..hybrid.kernel).flat_map(|j| (0..cd).map(move |c| w[c * hybrid.kernel + j])));
            }
        }
        Model {
            mtp: None,
            h,
            nh,
            nkv,
            hd,
            rot,
            hybrid: Some(hybrid),
            kv: nkv * hd,
            inter,
            vocab,
            max_pos,
            eps,
            embed: mat(12),
            head: mat(18),
            norm: w[11] as *const f32,
            layers: Vec::new(),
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

    /// A gated attention layer for `rows` rows whose queries, output gates, keys and values are in `q`, `hy.gate`,
    /// `k` and `v`: each head's queries and keys normed, then rotated (for `hy.slots[r].0`), every row's key and value
    /// stored as halves (at slot `hy.slots[r].1` of `hy.kvs[r]`) before any row attends (rows of one sequence read
    /// each other's), each row's attention to its slots 0..=slot, and the heads' output times sigmoid(gate), in `att`.
    unsafe fn gated_attention(&mut self, hy: &mut Hybrid, a: &GatedAttn, rows: usize) {
        let (nh, hd, kv, eps) = (self.nh, self.hd, self.kv, self.eps);
        let (rep, scale) = (nh / self.nkv, 1.0 / (hd as f32).sqrt());
        let one = f32x4_splat(1.0);
        let (qn, kn) = (slice(a.q_norm, hd), slice(a.k_norm, hd));
        for r in 0..rows {
            let (pos, slot) = hy.slots[r];
            let mut q = std::mem::take(&mut self.q);
            for y in q[r * nh * hd..(r + 1) * nh * hd].chunks_exact_mut(hd) {
                norm_in_place(y, qn, eps);
                self.rope(y, pos);
            }
            self.q = q;
            let mut k = std::mem::take(&mut self.k);
            for y in k[r * kv..(r + 1) * kv].chunks_exact_mut(hd) {
                norm_in_place(y, kn, eps);
                self.rope(y, pos);
            }
            self.k = k;
            let (ks, vs) = hy.kvs[r];
            for c in 0..kv {
                unsafe {
                    *ks.add(slot * kv + c) = to_half(self.k[r * kv + c]);
                    *vs.add(slot * kv + c) = to_half(self.v[r * kv + c]);
                }
            }
        }
        // Each row's attention by blocks of BLOCK positions, a KV head's block for all the heads of its group at once
        // (each key and value read and widened once), then the blocks folded in order.
        let (nkv, w) = (self.nkv, hd + 2);
        let (q, out, kvs, slots) = (self.q.as_ptr(), self.att.as_mut_ptr(), hy.kvs.as_ptr(), hy.slots.as_ptr());
        let n = |r: usize| unsafe { (*slots.add(r)).1 + 1 };
        let kv_at = move |r: usize, g: usize| {
            let (ks, vs) = unsafe { *kvs.add(r) };
            move |j: usize| unsafe { (ks.add(j * kv + g * hd) as *const u16, vs.add(j * kv + g * hd) as *const u16) }
        };
        let queries = |r: usize, g: usize| core::array::from_fn(|e| if e < rep { unsafe { q.add((r * nh + g * rep + e) * hd) } } else { q });
        if rows * nkv < 8 {
            // Few rows (a reply's next token): every block of each by itself, then each head's in order.
            let blocks = (0..rows).map(|r| n(r).div_ceil(BLOCK)).max().unwrap_or(0);
            hy.parts.resize(rows * nkv * blocks * rep * w, 0.0);
            let parts = hy.parts.as_mut_ptr();
            each(rows * nkv * blocks, |i| unsafe {
                let (r, g, b) = (i / (nkv * blocks), i / blocks % nkv, i % blocks);
                let (n, j0) = (n(r), b * BLOCK);
                if j0 >= n {
                    return;
                }
                let mut p = [[0f32; BLOCK]; MAX_GROUP];
                let ps = core::array::from_fn(|e| parts.add((i * rep + e.min(rep - 1)) * w));
                attend_block(hd, rep, &queries(r, g), &kv_at(r, g), j0, (n - j0).min(BLOCK), scale, &mut p, &ps);
            });
            each(rows * nh, |i| unsafe {
                let (r, hh) = (i / nh, i % nh);
                let (g, e) = (hh / rep, hh % rep);
                let part = |b: usize| parts.add((((r * nkv + g) * blocks + b) * rep + e) * w);
                for b in 1..n(r).div_ceil(BLOCK) {
                    fold(hd, part(0), part(b));
                }
                unfold(hd, part(0), out.add(i * hd));
            });
        } else {
            // Many rows (a prompt): each row's KV heads by themselves, folding their blocks as they go.
            each(rows * nkv, |i| unsafe {
                let (r, g) = (i / nkv, i % nkv);
                let n = n(r);
                let mut p = [[0f32; BLOCK]; MAX_GROUP];
                let mut run = [[0f32; MAX_HD + 2]; MAX_GROUP];
                let mut part = [[0f32; MAX_HD + 2]; MAX_GROUP];
                let (qs, at) = (queries(r, g), kv_at(r, g));
                for j0 in (0..n).step_by(BLOCK) {
                    let to = if j0 == 0 { &mut run } else { &mut part };
                    let ps = core::array::from_fn(|e| to[e].as_mut_ptr());
                    attend_block(hd, rep, &qs, &at, j0, (n - j0).min(BLOCK), scale, &mut p, &ps);
                    if j0 > 0 {
                        for e in 0..rep {
                            fold(hd, run[e].as_mut_ptr(), part[e].as_ptr());
                        }
                    }
                }
                for (e, run) in run[..rep].iter().enumerate() {
                    unfold(hd, run.as_ptr(), out.add((r * nh + g * rep + e) * hd));
                }
            });
        }
        // The heads' output times sigmoid(gate).
        map4(&mut hy.gate[..rows * nh * hd], |g| f32x4_div(one, f32x4_add(one, exp4(f32x4_neg(g)))));
        for (x, g) in self.att[..rows * nh * hd].iter_mut().zip(&hy.gate) {
            *x *= g;
        }
    }

    /// The MTP head on the rows `pairs` (position, the token after it; positions whose final hidden states the last
    /// forward of `s` kept), its keys and values after those of the rows before since `mtp_begin`: the page id of its
    /// guess for the token after the last row's token.
    unsafe fn mtp_draft(&mut self, s: *mut Seq, pairs: &[u32]) -> u32 {
        let mtp = self.mtp.expect("init_mtp first");
        let mut hy = self.hybrid.take().expect("a hybrid model");
        let (h, nh, hd, kv, inter, eps) = (self.h, self.nh, self.hd, self.kv, self.inter, self.eps);
        let rows = pairs.len() / 2;
        let s = unsafe { &mut *s };
        unsafe { commit(&hy, s) };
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
            (&mut hy.gate, nh * hd),
            (&mut hy.cat, 2 * h),
        ] {
            buf.resize(rows * n, 0.0);
        }
        let need = (s.mtp_n + rows) * kv;
        if s.mk.len() < need {
            let room = need.next_power_of_two().max(256 * kv);
            s.mk.resize(room, 0);
            s.mv.resize(room, 0);
        }
        let mut e = vec![0f32; h];
        for r in 0..rows {
            let (pos, tok) = (pairs[2 * r] as usize, pairs[2 * r + 1] as usize);
            let at = s.hid_pos.iter().position(|&p| p == pos).expect("no hidden state kept for that position");
            mat_row(&self.embed, tok, &mut e);
            let row = &mut hy.cat[r * 2 * h..(r + 1) * 2 * h];
            rms_norm(&e, 1, h, slice(mtp.norm_e, h), eps, &mut row[..h]);
            rms_norm(&s.hid[at * h..(at + 1) * h], 1, h, slice(mtp.norm_h, h), eps, &mut row[h..]);
        }
        matvec(&mtp.fc, &hy.cat, rows, &mut self.x);
        rms_norm(&self.x, rows, h, slice(mtp.ln1, h), eps, &mut self.xn);
        let a = mtp.attn;
        matvecs(&self.xn, rows, &mut [(&a.q, &mut self.q), (&a.g, &mut hy.gate), (&a.k, &mut self.k), (&a.v, &mut self.v)]);
        hy.kvs.clear();
        hy.slots.clear();
        for r in 0..rows {
            hy.kvs.push((s.mk.as_mut_ptr(), s.mv.as_mut_ptr()));
            hy.slots.push((pairs[2 * r] as usize, s.mtp_n + r));
        }
        unsafe { self.gated_attention(&mut hy, &a, rows) };
        matvec(&a.o, &self.att, rows, &mut self.o);
        for (x, o) in self.x.iter_mut().zip(&self.o) {
            *x += o;
        }
        rms_norm(&self.x, rows, h, slice(mtp.ln2, h), eps, &mut self.xn);
        matvecs(&self.xn, rows, &mut [(&mtp.gate, &mut self.g), (&mtp.up, &mut self.u)]);
        let one = f32x4_splat(1.0);
        map4(&mut self.g, |x| f32x4_div(x, f32x4_add(one, exp4(f32x4_neg(x)))));
        for (g, u) in self.g.iter_mut().zip(&self.u) {
            *g *= u;
        }
        matvec(&mtp.down, &self.g, rows, &mut self.o);
        for (x, o) in self.x.iter_mut().zip(&self.o) {
            *x += o;
        }
        s.mtp_n += rows;
        self.rows.resize(h, 0.0);
        rms_norm(&self.x[(rows - 1) * h..rows * h], 1, h, slice(mtp.norm, h), eps, &mut self.rows);
        self.logits.resize(mtp.head.n, 0.0);
        matvec(&mtp.head, &self.rows, 1, &mut self.logits);
        let best = (0..mtp.head.n).fold(0, |b, i| if self.logits[i] > self.logits[b] { i } else { b });
        self.hybrid = Some(hy);
        unsafe { *mtp.ids.add(best) }
    }

    /// `forward` for a hybrid model: one token per row as there (a sequence's rows in order of position, from its
    /// start; no parent sequences, fact books or records).
    unsafe fn forward_hybrid(&mut self, args: &[u32], want: &[u32]) -> &[f32] {
        let mut hy = self.hybrid.take().expect("a hybrid model");
        let (h, nh, hd, kv, inter, eps) = (self.h, self.nh, self.hd, self.kv, self.inter, self.eps);
        let (heads, dk, dv, kernel, cd) = (hy.heads, hy.dk, hy.dv, hy.kernel, hy.conv_dim());
        let rows = args.len() / 6;
        let row = |r: usize| (args[6 * r] as usize, args[6 * r + 1] as *mut Seq, args[6 * r + 5] as usize);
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
            (&mut hy.qkv, cd),
            (&mut hy.z, heads * dv),
            (&mut hy.b, heads),
            (&mut hy.a, heads),
            (&mut hy.gate, nh * hd),
            (&mut hy.core, heads * dv),
            (&mut hy.conv, cd),
        ] {
            buf.resize(rows * n, 0.0);
        }
        hy.mem.resize(heads * dv, 0.0);
        for r in 0..rows {
            unsafe { commit(&hy, &mut *row(r).1) };
            mat_row(&self.embed, row(r).0, &mut self.x[r * h..(r + 1) * h]);
        }
        // A speculative forward's last row keeps its DeltaNet updates back (`Seq::pending`).
        let spec = unsafe { *(&raw const SPEC) } && rows > 0;
        let per = heads * (dk + dv + 1) + cd;
        let pend = if spec {
            let s = unsafe { &mut *row(rows - 1).1 };
            s.pending.resize(hy.n_delta * per, 0.0);
            s.pending.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        };
        let mem_len = heads * dk * dv;
        let one = f32x4_splat(1.0);
        let silu = |x: v128| f32x4_div(x, f32x4_add(one, exp4(f32x4_neg(x))));
        let (mut ai, mut di) = (0, 0);
        for l in 0..hy.layers.len() {
            let ly = hy.layers[l];
            rms_norm(&self.x, rows, h, slice(ly.ln1, h), eps, &mut self.xn);
            match ly.mixer {
                Mixer::Attn(a) => {
                    matvecs(&self.xn, rows, &mut [(&a.q, &mut self.q), (&a.g, &mut hy.gate), (&a.k, &mut self.k), (&a.v, &mut self.v)]);
                    unsafe {
                        lora_rows(args, l, LORA_Q, &self.xn, h, &mut self.q, nh * hd);
                        lora_rows(args, l, LORA_GATE_OUT, &self.xn, h, &mut hy.gate, nh * hd);
                        lora_rows(args, l, LORA_K, &self.xn, h, &mut self.k, kv);
                        lora_rows(args, l, LORA_V, &self.xn, h, &mut self.v, kv);
                    }
                    hy.kvs.clear();
                    hy.slots.clear();
                    for r in 0..rows {
                        let (_, sq, pos) = row(r);
                        let sq = unsafe { &mut *sq };
                        let at = ai * sq.cap * kv;
                        hy.kvs.push((sq.kh[at..].as_mut_ptr(), sq.vh[at..].as_mut_ptr()));
                        hy.slots.push((pos, pos));
                    }
                    unsafe { self.gated_attention(&mut hy, &a, rows) };
                    matvec(&a.o, &self.att, rows, &mut self.o);
                    unsafe { lora_rows(args, l, LORA_O, &self.att, nh * hd, &mut self.o, h) };
                    ai += 1;
                }
                Mixer::Delta(d) => {
                    matvecs(&self.xn, rows, &mut [(&d.qkv, &mut hy.qkv), (&d.z, &mut hy.z), (&d.b, &mut hy.b), (&d.a, &mut hy.a)]);
                    unsafe {
                        lora_rows(args, l, LORA_QKV, &self.xn, h, &mut hy.qkv, cd);
                        lora_rows(args, l, LORA_Z, &self.xn, h, &mut hy.z, heads * dv);
                    }
                    map4(&mut hy.z, silu);
                    let (conv_w, dt_bias, neg_a, norm) = (slice(d.conv, cd * kernel), slice(d.dt_bias, heads), slice(d.neg_a, heads), slice(d.norm, dv));
                    // Each row's depthwise causal convolution over its sequence's last kernel − 1 inputs and its own,
                    // then SiLU, rows in order (each input joins its sequence's past ones).
                    for r in 0..rows {
                        let s = unsafe { &mut *row(r).1 };
                        let past = &mut s.delta[hy.n_delta * mem_len + di * (kernel - 1) * cd..][..(kernel - 1) * cd];
                        let x = &hy.qkv[r * cd..(r + 1) * cd];
                        let y = &mut hy.conv[r * cd..(r + 1) * cd];
                        let w = &hy.conv_t[di * kernel * cd..(di + 1) * kernel * cd];
                        let body = cd - cd % 4;
                        for c in (0..body).step_by(4) {
                            unsafe {
                                let at = |a: &[f32], i: usize| v128_load(a.as_ptr().add(i) as *const v128);
                                let mut t = f32x4_mul(at(w, (kernel - 1) * cd + c), at(x, c));
                                for j in 0..kernel - 1 {
                                    t = f32x4_add(t, f32x4_mul(at(w, j * cd + c), at(past, j * cd + c)));
                                }
                                v128_store(y.as_mut_ptr().add(c) as *mut v128, t);
                            }
                        }
                        for c in body..cd {
                            let w = &conv_w[c * kernel..(c + 1) * kernel];
                            let mut t = w[kernel - 1] * x[c];
                            for j in 0..kernel - 1 {
                                t += w[j] * past[j * cd + c];
                            }
                            y[c] = t;
                        }
                        if spec && r == rows - 1 {
                            // Kept back: the input joins the past ones only when the row is committed.
                            unsafe { core::slice::from_raw_parts_mut(pend.add(di * per + heads * (dk + dv + 1)), cd) }.copy_from_slice(x);
                        } else {
                            past.copy_within(cd.., 0);
                            past[(kernel - 2) * cd..].copy_from_slice(x);
                        }
                        map4(y, silu);
                    }
                    // Each head of every row, the heads shared between threads (a head's rows in order).
                    hy.mems.clear();
                    hy.mems.extend((0..rows).map(|r| unsafe { &mut *row(r).1 }.delta[di * mem_len..].as_mut_ptr()));
                    let (conv, core, read, mems) = (hy.conv.as_mut_ptr(), hy.core.as_mut_ptr(), hy.mem.as_mut_ptr(), hy.mems.as_ptr());
                    let (b, a, z) = (&hy.b, &hy.a, &hy.z);
                    // Each key head's query and key to unit length first (the query then over √dk): with fewer key
                    // heads than value heads, the value heads in a row that share one read them as they are.
                    let (kh, rep) = (hy.key_heads, heads / hy.key_heads);
                    each(kh, |i| unsafe {
                        for r in 0..rows {
                            let x = conv.add(r * cd);
                            l2_norm(core::slice::from_raw_parts_mut(x.add(i * dk), dk), 1.0 / (dk as f32).sqrt());
                            l2_norm(core::slice::from_raw_parts_mut(x.add((kh + i) * dk), dk), 1.0);
                        }
                    });
                    each(heads, |i| unsafe {
                        let read = core::slice::from_raw_parts_mut(read.add(i * dv), dv);
                        for r in 0..rows {
                            let x = conv.add(r * cd);
                            let q = core::slice::from_raw_parts(x.add((i / rep) * dk), dk);
                            let k = core::slice::from_raw_parts(x.add((kh + i / rep) * dk), dk);
                            let v = core::slice::from_raw_parts(x.add(2 * kh * dk + i * dv), dv);
                            let beta = 1.0 / (1.0 + (-b[r * heads + i]).exp());
                            let x = a[r * heads + i] + dt_bias[i];
                            let decay = (neg_a[i] * if x > 20.0 { x } else { x.exp().ln_1p() }).exp();
                            let mem = core::slice::from_raw_parts_mut((*mems.add(r)).add(i * dk * dv), dk * dv);
                            if spec && r == rows - 1 {
                                // The same sums, the memory left as it is: its update kept back (`commit` makes it).
                                let keep = pend.add(di * per + i * (dk + dv + 1));
                                delta_read(mem.as_ptr(), k, decay, dv, read.as_mut_ptr());
                                for (c, &vc) in v.iter().enumerate() {
                                    *keep.add(dk + c) = (vc - read[c]) * beta;
                                }
                                core::slice::from_raw_parts_mut(keep, dk).copy_from_slice(k);
                                *keep.add(dk + dv) = decay;
                                let out = core.add((r * heads + i) * dv);
                                delta_peek(mem.as_ptr(), k, decay, keep.add(dk), q, dv, out);
                                let out = core::slice::from_raw_parts_mut(out, dv);
                                let z = &z[(r * heads + i) * dv..(r * heads + i + 1) * dv];
                                let inv = 1.0 / (dot(out.as_ptr(), out.as_ptr(), dv) / dv as f32 + eps).sqrt();
                                for c in 0..dv {
                                    out[c] = out[c] * inv * norm[c] * z[c];
                                }
                                continue;
                            }
                            // The memory decays; what it holds for k: Σ k[j] · M[j].
                            read.fill(0.0);
                            for (j, m) in mem.chunks_exact_mut(dv).enumerate() {
                                scale_by(decay, m.as_mut_ptr(), dv);
                                axpy(k[j], m.as_ptr(), read.as_mut_ptr(), dv);
                            }
                            // It moves toward v by β: δ = β (v − held), M[j] += k[j] δ; the output is Σ q[j] · M[j].
                            for (d, &vc) in read.iter_mut().zip(v) {
                                *d = (vc - *d) * beta;
                            }
                            let out = core::slice::from_raw_parts_mut(core.add((r * heads + i) * dv), dv);
                            out.fill(0.0);
                            for (j, m) in mem.chunks_exact_mut(dv).enumerate() {
                                axpy(k[j], read.as_ptr(), m.as_mut_ptr(), dv);
                                axpy(q[j], m.as_ptr(), out.as_mut_ptr(), dv);
                            }
                            // Normed (RMS, the norm's weights), times SiLU(z).
                            let z = &z[(r * heads + i) * dv..(r * heads + i + 1) * dv];
                            let inv = 1.0 / (dot(out.as_ptr(), out.as_ptr(), dv) / dv as f32 + eps).sqrt();
                            for c in 0..dv {
                                out[c] = out[c] * inv * norm[c] * z[c];
                            }
                        }
                    });
                    matvec(&d.out, &hy.core, rows, &mut self.o);
                    unsafe { lora_rows(args, l, LORA_OUT, &hy.core, heads * dv, &mut self.o, h) };
                    di += 1;
                }
            }
            for (x, o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
            rms_norm(&self.x, rows, h, slice(ly.ln2, h), eps, &mut self.xn);
            matvecs(&self.xn, rows, &mut [(&ly.gate, &mut self.g), (&ly.up, &mut self.u)]);
            unsafe {
                lora_rows(args, l, LORA_GATE, &self.xn, h, &mut self.g, inter);
                lora_rows(args, l, LORA_UP, &self.xn, h, &mut self.u, inter);
            }
            map4(&mut self.g, silu);
            for (g, u) in self.g.iter_mut().zip(&self.u) {
                *g *= u;
            }
            matvec(&ly.down, &self.g, rows, &mut self.o);
            unsafe { lora_rows(args, l, LORA_DOWN, &self.g, inter, &mut self.o, h) };
            for (x, o) in self.x.iter_mut().zip(&self.o) {
                *x += o;
            }
        }
        if spec {
            unsafe { (*row(rows - 1).1).has_pending = true };
        }
        // The rows' final hidden states, for the MTP head.
        if self.mtp.is_some() {
            for r in 0..rows {
                let (_, sq, pos) = row(r);
                let sq = unsafe { &mut *sq };
                if r == 0 || row(r - 1).1 != row(r).1 {
                    sq.hid.clear();
                    sq.hid_pos.clear();
                }
                let at = sq.hid.len();
                sq.hid.resize(at + h, 0.0);
                rms_norm(&self.x[r * h..(r + 1) * h], 1, h, slice(self.norm, h), eps, &mut sq.hid[at..]);
                sq.hid_pos.push(pos);
            }
        }
        self.hybrid = Some(hy);
        self.head_rows(want)
    }
}

/// Makes `s`'s kept-back DeltaNet updates (a speculative forward's last row, `Seq::pending`): each layer's memories
/// M[j] = decay · M[j] + k[j] · δ, as an ordinary forward would have, and the row's convolution input joins the past.
unsafe fn commit(hy: &Hybrid, s: &mut Seq) {
    if !s.has_pending {
        return;
    }
    let (heads, dk, dv, kernel, cd) = (hy.heads, hy.dk, hy.dv, hy.kernel, hy.conv_dim());
    let (per, mem_len) = (heads * (dk + dv + 1) + cd, heads * dk * dv);
    let (mems, pend) = (s.delta.as_mut_ptr(), s.pending.as_ptr());
    each(hy.n_delta * heads, |i| unsafe {
        let (di, h) = (i / heads, i % heads);
        let keep = pend.add(di * per + h * (dk + dv + 1));
        delta_apply(mems.add(di * mem_len + h * dk * dv), core::slice::from_raw_parts(keep, dk), *keep.add(dk + dv), keep.add(dk), dv);
    });
    let convs = hy.n_delta * mem_len;
    for di in 0..hy.n_delta {
        let past = &mut s.delta[convs + di * (kernel - 1) * cd..][..(kernel - 1) * cd];
        past.copy_within(cd.., 0);
        past[(kernel - 2) * cd..].copy_from_slice(&s.pending[di * per + heads * (dk + dv + 1)..][..cd]);
    }
    s.has_pending = false;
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

/// A packed matrix (`input`: its six words) as int8 [n, d] at `out`, for the GPU, which multiplies int8 with a scale
/// per row; returns how many of its integers are beyond int8 (kept as the nearest).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dq_unpack(out: *mut i8) -> u32 {
    let w = &state().input;
    let m = Mat { bits: w[0], q: w[1] as *const u8, s: w[2] as *const u8, n: w[3] as usize, d: w[4] as usize, t: w[5] as *const f32 };
    let (mut tmp, mut over) = (vec![0i8; m.d + 528], 0);
    unsafe {
        let (esc_off, esc) = (m.q.add(dq(&m, 10)) as *const u32, m.q.add(dq(&m, 11)) as *const u16);
        for o in 0..m.n {
            dq_row(&m, o, tmp.as_mut_ptr());
            let y = core::slice::from_raw_parts_mut(out.add(o * m.d), m.d);
            y.copy_from_slice(&tmp[..m.d]);
            for e in *esc_off.add(o) as usize..*esc_off.add(o + 1) as usize {
                let v = *(esc.add(2 * e + 1) as *const i16);
                over += (v > 127 || v < -127) as u32;
                y[*esc.add(2 * e) as usize] = v.clamp(-127, 127) as i8;
            }
        }
    }
    over
}

/// One product by itself, for tests and timing: the `input` buffer holds a matrix's six words, then the addresses
/// of `x` [rows, d] and of the output [rows, n].
#[unsafe(no_mangle)]
pub extern "C" fn product(rows: usize) {
    let w = &state().input;
    let m = Mat { bits: w[0], q: w[1] as *const u8, s: w[2] as *const u8, n: w[3] as usize, d: w[4] as usize, t: w[5] as *const f32 };
    let (x, out) = unsafe { (core::slice::from_raw_parts(w[6] as *const f32, rows * m.d), core::slice::from_raw_parts_mut(w[7] as *mut f32, rows * m.n)) };
    matvec(&m, x, rows, out);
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
    unsafe { *(&raw mut I8_INPUTS) = false };
}

/// Sets up a hybrid model (`Hybrid`, Qwen3.5) from the `input` buffer: hidden size, attention heads, KV heads, head
/// size, FFN size, vocabulary, layers, rotated dimensions per head, positions, RMSNorm ε (f32 bits), rotary θ (f32
/// bits), the final norm's weights, the embedding and output matrices, DeltaNet heads, their key and value sizes and
/// the convolution's width; then for each layer (`HYBRID_LAYER` words) its kind (0 attention, 1 DeltaNet), its two
/// norms' weights, its FFN's gate, up and down matrices, five matrices and four vectors: for attention q, gate, k,
/// v, o, the query and key norms' weights and two unused; for a DeltaNet qkv, z, b, a, out, the convolution's
/// weights, dt_bias, −exp(A_log) and the output norm's weights. Addresses as `init`; a matrix is six words: `init`'s
/// five and the address of its table of 256 f32 scales, where its scales are bytes into one (0 for f16 scales).
#[unsafe(no_mangle)]
pub extern "C" fn init_hybrid() {
    let st = state();
    st.model = Some(Model::new_hybrid(&st.input));
    unsafe { *(&raw mut I8_INPUTS) = cfg!(target_feature = "relaxed-simd") };
}

/// A sequence with room for `cap` positions of its own, in every layer (a hybrid model's: every attention layer, its
/// keys and values as halves, and its DeltaNet state from position 0).
#[unsafe(no_mangle)]
pub extern "C" fn seq_new(cap: usize) -> *mut Seq {
    let m = model();
    let (runs, delta) = m.hybrid.as_ref().map_or((m.layers.len(), 0), |hy| (hy.n_attn, hy.state_len()));
    let n = runs * cap * m.kv;
    let (f, h) = if m.hybrid.is_some() { (0, n) } else { (n, 0) };
    Box::into_raw(Box::new(Seq {
        cap,
        k: vec![0.0; f],
        v: vec![0.0; f],
        kh: vec![0; h],
        vh: vec![0; h],
        lora: core::ptr::null(),
        delta: vec![0.0; delta],
        saved: Vec::new(),
        hid: Vec::new(),
        hid_pos: Vec::new(),
        mk: Vec::new(),
        mv: Vec::new(),
        mtp_n: 0,
        pending: Vec::new(),
        has_pending: false,
    }))
}

/// The first `used` positions of each run of `src` (`src_cap` positions a run) into `dst` (`dst_cap` a run).
fn copy_runs<T: Copy>(dst: &mut [T], dst_cap: usize, src: &[T], src_cap: usize, used: usize, kv: usize) {
    if src.is_empty() {
        return;
    }
    for l in 0..src.len() / (src_cap * kv) {
        let (a, b) = (l * dst_cap * kv, l * src_cap * kv);
        dst[a..a + used * kv].copy_from_slice(&src[b..b + used * kv]);
    }
}

/// `old`, with room for `cap` positions a run instead of `old_cap`, keeping each run's first `used`.
fn grow_runs<T: Copy + Default>(old: &mut Vec<T>, old_cap: usize, cap: usize, used: usize, kv: usize) {
    if old.is_empty() {
        return;
    }
    let mut new = vec![T::default(); old.len() / old_cap * cap];
    copy_runs(&mut new, cap, old, old_cap, used, kv);
    *old = new;
}

/// Copies the first `used` positions of `src` into `dst` (for a hybrid model, with `src`'s DeltaNet state, which is
/// as of its last position: `used` should be all it has run).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_copy(dst: *mut Seq, src: *const Seq, used: usize) {
    if let Some(hy) = model().hybrid.as_ref() {
        unsafe { commit(hy, &mut *(src as *mut Seq)) };
    }
    let kv = model().kv;
    let (dst, src) = unsafe { (&mut *dst, &*src) };
    copy_runs(&mut dst.k, dst.cap, &src.k, src.cap, used, kv);
    copy_runs(&mut dst.v, dst.cap, &src.v, src.cap, used, kv);
    copy_runs(&mut dst.kh, dst.cap, &src.kh, src.cap, used, kv);
    copy_runs(&mut dst.vh, dst.cap, &src.vh, src.cap, used, kv);
    dst.delta.copy_from_slice(&src.delta);
}

/// Gives `s` room for `cap` positions, keeping its first `used` positions' keys and values, its DeltaNet state and
/// the states it saved: a sequence starts small and grows as its conversation does, so a long context costs memory
/// only once a conversation is long.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_grow(s: *mut Seq, cap: usize, used: usize) {
    let kv = model().kv;
    let s = unsafe { &mut *s };
    if cap <= s.cap {
        return;
    }
    let (old_cap, used) = (s.cap, used.min(s.cap));
    // Keys, then values: the old keys are freed before the new values are made, so at most one old and one new
    // array more than the sequence held are alive at once.
    grow_runs(&mut s.k, old_cap, cap, used, kv);
    grow_runs(&mut s.v, old_cap, cap, used, kv);
    grow_runs(&mut s.kh, old_cap, cap, used, kv);
    grow_runs(&mut s.vh, old_cap, cap, used, kv);
    s.cap = cap;
}

/// Keeps a copy of a hybrid model's sequence's DeltaNet state (as of its last position) in its `slot`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_save(s: *mut Seq, slot: usize) {
    if let Some(hy) = model().hybrid.as_ref() {
        unsafe { commit(hy, &mut *s) };
    }
    let Seq { delta, saved, .. } = unsafe { &mut *s };
    if saved.len() <= slot {
        saved.resize_with(slot + 1, Vec::new);
    }
    saved[slot].clear();
    saved[slot].extend_from_slice(delta);
}

/// The DeltaNet state saved in `slot` back (the sequence then goes on from where it was saved; its keys and values
/// up to there must not have been written over since).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_load(s: *mut Seq, slot: usize) {
    unsafe { (*s).has_pending = false };
    let Seq { delta, saved, .. } = unsafe { &mut *s };
    delta.copy_from_slice(&saved[slot]);
}

/// The DeltaNet state of position 0 (nothing read yet).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_clear(s: *mut Seq) {
    unsafe { (*s).has_pending = false };
    unsafe { (*s).delta.fill(0.0) };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_free(s: *mut Seq) {
    drop(unsafe { Box::from_raw(s) });
}

/// A LoRA update from the `input` buffer: rank, scale (f32 bits), then for each run of a layer and each of q, k, v,
/// o, gate, up, down the addresses of A [rank, in] and B [out, rank] (f32; anything at rank 0), then the fact
/// book's layer (u32::MAX: none), its number of facts and the addresses of its keys, edits and limits (f32). For a
/// hybrid model, eight matrices a layer (`Lora`'s places, 0 where a layer has none), and no fact book.
#[unsafe(no_mangle)]
pub extern "C" fn lora_new() -> *mut Lora {
    let w = &state().input;
    let (rank, scale) = (w[0] as usize, f32::from_bits(w[1]));
    let m = model();
    let (layers, per) = match &m.hybrid {
        Some(hy) => (hy.layers.len(), 8),
        None => (m.layers.len(), 7),
    };
    let null = core::ptr::null();
    let mats = (0..layers).map(|l| core::array::from_fn(|j| if j < per { (w[2 + 2 * per * l + 2 * j] as *const f32, w[3 + 2 * per * l + 2 * j] as *const f32) } else { (null, null) })).collect();
    let f = &w[2 + 2 * per * layers..];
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

/// `forward` with its last row's DeltaNet updates kept back (speculative: the row is a draft the next token's
/// logits may reject), until `seq_commit` makes them or `seq_discard` drops them. Its keys and values are written
/// where its position is, which the next row run there writes over.
#[unsafe(no_mangle)]
pub extern "C" fn forward_spec(rows: usize) -> *const f32 {
    unsafe { *(&raw mut SPEC) = true };
    let out = forward(rows, -1);
    unsafe { *(&raw mut SPEC) = false };
    out
}

/// Makes the DeltaNet updates a speculative forward kept back (its last row was right).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_commit(s: *mut Seq) {
    if let Some(hy) = model().hybrid.as_ref() {
        unsafe { commit(hy, &mut *s) };
    }
}

/// Drops them (its last row was wrong: the sequence goes on from the row before it).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn seq_discard(s: *mut Seq) {
    unsafe { (*s).has_pending = false };
}

/// Sets up the MTP head (`Mtp`) from the `input` buffer: fc, then the addresses of its embedding, hidden and final
/// norms and its layer's two, then its attention's q, gate, k, v and o, the query and key norms, its FFN's gate, up and
/// down, the draft output layer, and the address of the draft tokens' page ids (u32). Matrices as `init_hybrid`'s (six
/// words).
#[unsafe(no_mangle)]
pub extern "C" fn init_mtp() {
    let st = state();
    let w = &st.input;
    let mat = |i: usize| Mat { bits: w[i], q: w[i + 1] as *const u8, s: w[i + 2] as *const u8, n: w[i + 3] as usize, d: w[i + 4] as usize, t: w[i + 5] as *const f32 };
    let ptr = |i: usize| w[i] as *const f32;
    let attn = GatedAttn { q: mat(11), g: mat(17), k: mat(23), v: mat(29), o: mat(35), q_norm: ptr(41), k_norm: ptr(42) };
    let mtp = Mtp { fc: mat(0), norm_e: ptr(6), norm_h: ptr(7), norm: ptr(8), ln1: ptr(9), ln2: ptr(10), attn, gate: mat(43), up: mat(49), down: mat(55), head: mat(61), ids: w[67] as *const u32 };
    let m = st.model.as_mut().expect("init_hybrid first");
    assert!(m.hybrid.is_some(), "an MTP head is for a hybrid model");
    m.mtp = Some(mtp);
}

/// The MTP head starts afresh on `s` (a reply): it attends only to the rows it drafts from after this.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mtp_begin(s: *mut Seq) {
    unsafe { (*s).mtp_n = 0 };
}

/// The MTP head on `n` rows from the `input` buffer (position, the token after it; positions the last forward of `s`
/// ran): the page id of its guess for the token after the last row's token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mtp_draft(s: *mut Seq, n: usize) -> u32 {
    let st = state();
    let pairs = st.input[..2 * n].to_vec();
    unsafe { st.model.as_mut().expect("init first").mtp_draft(s, &pairs) }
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
