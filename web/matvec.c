// The guesser's hot loops in WebAssembly SIMD. matvec: out[r, o] = s[o] · Σ_c q[o, c] · x[r, c] for int8 weights q
// [n, d] (d a multiple of 16) with a scale per row, and f32 inputs x [rows, d]. The weights are widened to f32,
// so the result is what f32 arithmetic gives, as in the Rust model. Build: sh build-matvec.sh
#include <wasm_simd128.h>

static inline float hsum(v128_t a) {
    return wasm_f32x4_extract_lane(a, 0) + wasm_f32x4_extract_lane(a, 1) + wasm_f32x4_extract_lane(a, 2) + wasm_f32x4_extract_lane(a, 3);
}

#define MAC(acc, xp) acc = wasm_f32x4_add(acc, wasm_f32x4_add( \
    wasm_f32x4_add(wasm_f32x4_mul(w0, wasm_v128_load((xp) + c)), wasm_f32x4_mul(w1, wasm_v128_load((xp) + c + 4))), \
    wasm_f32x4_add(wasm_f32x4_mul(w2, wasm_v128_load((xp) + c + 8)), wasm_f32x4_mul(w3, wasm_v128_load((xp) + c + 12)))))

#define WIDEN \
    v128_t b = wasm_v128_load(w + c); \
    v128_t lo = wasm_i16x8_extend_low_i8x16(b), hi = wasm_i16x8_extend_high_i8x16(b); \
    v128_t w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(lo)); \
    v128_t w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(lo)); \
    v128_t w2 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(hi)); \
    v128_t w3 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(hi));

__attribute__((export_name("matvec")))
void matvec(const signed char *q, const float *s, const float *x, int rows, int n, int d, float *out) {
    for (int o = 0; o < n; o++) {
        const signed char *w = q + o * d;
        int r = 0;
        // Four rows at a time, so each weight is widened once for four rows.
        for (; r + 3 < rows; r += 4) {
            const float *x0 = x + r * d, *x1 = x0 + d, *x2 = x1 + d, *x3 = x2 + d;
            v128_t a0 = wasm_f32x4_splat(0), a1 = a0, a2 = a0, a3 = a0;
            for (int c = 0; c < d; c += 16) {
                WIDEN
                MAC(a0, x0);
                MAC(a1, x1);
                MAC(a2, x2);
                MAC(a3, x3);
            }
            out[r * n + o] = hsum(a0) * s[o];
            out[(r + 1) * n + o] = hsum(a1) * s[o];
            out[(r + 2) * n + o] = hsum(a2) * s[o];
            out[(r + 3) * n + o] = hsum(a3) * s[o];
        }
        for (; r < rows; r++) {
            const float *x0 = x + r * d;
            v128_t a0 = wasm_f32x4_splat(0);
            for (int c = 0; c < d; c += 16) {
                WIDEN
                MAC(a0, x0);
            }
            out[r * n + o] = hsum(a0) * s[o];
        }
    }
}

// Attention for one row, in two steps around a softmax done in JavaScript. Keys and values are [positions,
// kv_dim] in two segments (the context a beam continues, then its own positions); query head h reads kv head
// h / rep. head_dim must be a multiple of 4.

// scores[h · n + j] = scale · q[h] · key[j] for the n = n1 + n2 positions.
__attribute__((export_name("scores")))
void scores(const float *q, int nh, int rep, int hd, int kv_dim, const float *k1, int n1, const float *k2, int n2,
            float scale, float *out) {
    int n = n1 + n2;
    for (int j = 0; j < n; j++) {
        const float *kj = j < n1 ? k1 + j * kv_dim : k2 + (j - n1) * kv_dim;
        for (int h = 0; h < nh; h++) {
            const float *qh = q + h * hd, *kh = kj + (h / rep) * hd;
            v128_t a = wasm_f32x4_splat(0);
            for (int c = 0; c < hd; c += 4) a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_v128_load(qh + c), wasm_v128_load(kh + c)));
            out[h * n + j] = hsum(a) * scale;
        }
    }
}

// out[h] = Σ_j p[h · n + j] · value[j] for the n = n1 + n2 positions.
__attribute__((export_name("mix")))
void mix(const float *p, int nh, int rep, int hd, int kv_dim, const float *v1, int n1, const float *v2, int n2,
         float *out) {
    int n = n1 + n2;
    for (int h = 0; h < nh; h++) {
        float *oh = out + h * hd;
        for (int c = 0; c < hd; c += 4) wasm_v128_store(oh + c, wasm_f32x4_splat(0));
        for (int j = 0; j < n; j++) {
            const float *vj = (j < n1 ? v1 + j * kv_dim : v2 + (j - n1) * kv_dim) + (h / rep) * hd;
            v128_t w = wasm_f32x4_splat(p[h * n + j]);
            for (int c = 0; c < hd; c += 4) wasm_v128_store(oh + c, wasm_f32x4_add(wasm_v128_load(oh + c), wasm_f32x4_mul(w, wasm_v128_load(vj + c))));
        }
    }
}
