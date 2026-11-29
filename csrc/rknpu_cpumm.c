/*
 * CPU matmul for small batches, and the LSTM / GRU recurrences (included by rknpu_gemm.c after rknpu_norm.c).
 *
 * PyTorch's aarch64 builds are very slow at matrix-vector and few-row products: F.linear of one 576-wide row by a
 * 1536 x 576 weight takes 1.4 ms (under 1 GMAC/s). That is every layer of token-by-token LLM decoding, every step of
 * an RNN and every batch-1 inference request; bf16 / fp16 weights are worse still, because without native bf16
 * arithmetic they are first copied to fp32. These kernels read fp32, bf16 or fp16 weights directly and run 4 x 4
 * register blocks (or 1 x 4 for single rows) on the library's thread pool. All arithmetic and the output are fp32.
 */

enum { MT_F32 = 0, MT_F16 = 1, MT_BF16 = 2 };

static inline float mt_get(const void *p, long i, int t) {
	if (t == MT_F32) return ((const float *)p)[i];
	if (t == MT_BF16) return ldf(p, i, 1);
	return (float)((const __fp16 *)p)[i];
}
/* 4 elements widened to fp32 */
static inline __attribute__((always_inline)) float32x4_t mt_ld4(const void *p, long i, const int t) {
	if (t == MT_F32) return vld1q_f32((const float *)p + i);
	if (t == MT_BF16) return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16((const uint16_t *)p + i), 16));
	return vcvt_f32_f16(vld1_f16((const __fp16 *)p + i));
}
/* 8 elements with one load */
static inline __attribute__((always_inline)) void mt_ld8(const void *p, long i, const int t, float32x4_t *lo,
                                                         float32x4_t *hi) {
	if (t == MT_F32) {
		*lo = vld1q_f32((const float *)p + i);
		*hi = vld1q_f32((const float *)p + i + 4);
	} else if (t == MT_BF16) {
		const uint16x8_t v = vld1q_u16((const uint16_t *)p + i);
		*lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
		*hi = vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
	} else {
		const float16x8_t v = vld1q_f16((const __fp16 *)p + i);
		*lo = vcvt_f32_f16(vget_low_f16(v));
		*hi = vcvt_high_f32_f16(v);
	}
}

/* ---- "dot" layout: C[m][n] = sum_k A[m][k] * B[n][k]  (F.linear: B is the (N, K) weight) ---- */

/* one row of A against 4 rows of B */
static inline __attribute__((always_inline)) void mt_dot1x4(const float *a, const void *b, long bs, long K,
                                                            const int t, float *c) {
	float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0, u0 = s0, u1 = s0, u2 = s0, u3 = s0;
	long k = 0;
	for (; k + 8 <= K; k += 8) {
		const float32x4_t a0 = vld1q_f32(a + k), a1 = vld1q_f32(a + k + 4);
		float32x4_t l, h;
		mt_ld8(b, k, t, &l, &h);          s0 = vfmaq_f32(s0, a0, l); u0 = vfmaq_f32(u0, a1, h);
		mt_ld8(b, bs + k, t, &l, &h);     s1 = vfmaq_f32(s1, a0, l); u1 = vfmaq_f32(u1, a1, h);
		mt_ld8(b, 2 * bs + k, t, &l, &h); s2 = vfmaq_f32(s2, a0, l); u2 = vfmaq_f32(u2, a1, h);
		mt_ld8(b, 3 * bs + k, t, &l, &h); s3 = vfmaq_f32(s3, a0, l); u3 = vfmaq_f32(u3, a1, h);
	}
	s0 = vaddq_f32(s0, u0); s1 = vaddq_f32(s1, u1); s2 = vaddq_f32(s2, u2); s3 = vaddq_f32(s3, u3);
	float32x4_t r = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
	if (k < K) {
		float tail[4] = {0, 0, 0, 0};
		for (; k < K; k++)
			for (int j = 0; j < 4; j++) tail[j] += a[k] * mt_get(b, j * bs + k, t);
		r = vaddq_f32(r, vld1q_f32(tail));
	}
	vst1q_f32(c, r);
}

/* 4 rows of A against 4 rows of B. The 16 accumulators are separate variables: as an array, GCC kept them on the
 * stack and stored all of them back on every iteration (a third of the speed). */
static inline __attribute__((always_inline)) void mt_dot4x4(const float *a, long as, const void *b, long bs, long K,
                                                            const int t, float *c, long cs) {
	float32x4_t s00 = vdupq_n_f32(0.f), s01 = vdupq_n_f32(0.f), s02 = vdupq_n_f32(0.f), s03 = vdupq_n_f32(0.f);
	float32x4_t s10 = vdupq_n_f32(0.f), s11 = vdupq_n_f32(0.f), s12 = vdupq_n_f32(0.f), s13 = vdupq_n_f32(0.f);
	float32x4_t s20 = vdupq_n_f32(0.f), s21 = vdupq_n_f32(0.f), s22 = vdupq_n_f32(0.f), s23 = vdupq_n_f32(0.f);
	float32x4_t s30 = vdupq_n_f32(0.f), s31 = vdupq_n_f32(0.f), s32 = vdupq_n_f32(0.f), s33 = vdupq_n_f32(0.f);
	long k = 0;
	for (; k + 4 <= K; k += 4) {
		const float32x4_t a0 = vld1q_f32(a + k), a1 = vld1q_f32(a + as + k), a2 = vld1q_f32(a + 2 * as + k),
		                  a3 = vld1q_f32(a + 3 * as + k);
		const float32x4_t b0 = mt_ld4(b, k, t), b1 = mt_ld4(b, bs + k, t), b2 = mt_ld4(b, 2 * bs + k, t),
		                  b3 = mt_ld4(b, 3 * bs + k, t);
		s00 = vfmaq_f32(s00, a0, b0); s01 = vfmaq_f32(s01, a0, b1); s02 = vfmaq_f32(s02, a0, b2); s03 = vfmaq_f32(s03, a0, b3);
		s10 = vfmaq_f32(s10, a1, b0); s11 = vfmaq_f32(s11, a1, b1); s12 = vfmaq_f32(s12, a1, b2); s13 = vfmaq_f32(s13, a1, b3);
		s20 = vfmaq_f32(s20, a2, b0); s21 = vfmaq_f32(s21, a2, b1); s22 = vfmaq_f32(s22, a2, b2); s23 = vfmaq_f32(s23, a2, b3);
		s30 = vfmaq_f32(s30, a3, b0); s31 = vfmaq_f32(s31, a3, b1); s32 = vfmaq_f32(s32, a3, b2); s33 = vfmaq_f32(s33, a3, b3);
	}
	float32x4_t r0 = vpaddq_f32(vpaddq_f32(s00, s01), vpaddq_f32(s02, s03));
	float32x4_t r1 = vpaddq_f32(vpaddq_f32(s10, s11), vpaddq_f32(s12, s13));
	float32x4_t r2 = vpaddq_f32(vpaddq_f32(s20, s21), vpaddq_f32(s22, s23));
	float32x4_t r3 = vpaddq_f32(vpaddq_f32(s30, s31), vpaddq_f32(s32, s33));
	if (k < K) {
		float tail[4][4] = {{0}};
		for (long q = k; q < K; q++)
			for (int j = 0; j < 4; j++) {
				const float bv = mt_get(b, j * bs + q, t);
				for (int i = 0; i < 4; i++) tail[i][j] += a[i * as + q] * bv;
			}
		r0 = vaddq_f32(r0, vld1q_f32(tail[0]));
		r1 = vaddq_f32(r1, vld1q_f32(tail[1]));
		r2 = vaddq_f32(r2, vld1q_f32(tail[2]));
		r3 = vaddq_f32(r3, vld1q_f32(tail[3]));
	}
	vst1q_f32(c, r0);
	vst1q_f32(c + cs, r1);
	vst1q_f32(c + 2 * cs, r2);
	vst1q_f32(c + 3 * cs, r3);
}

/* outputs n0..n1 of rows m0..m1 */
static inline __attribute__((always_inline)) void mt_dot_block(const float *a, long as, const void *b, long bs, long K,
                                                               const int t, float *c, long cs, long m0, long m1,
                                                               long n0, long n1) {
	const long es = t == MT_F32 ? 4 : 2;
	long n = n0;
	for (; n + 4 <= n1; n += 4) {
		const void *bn = (const char *)b + n * bs * es;
		long m = m0;
		for (; m + 4 <= m1; m += 4) mt_dot4x4(a + m * as, as, bn, bs, K, t, c + m * cs + n, cs);
		for (; m < m1; m++) mt_dot1x4(a + m * as, bn, bs, K, t, c + m * cs + n);
	}
	for (; n < n1; n++)
		for (long m = m0; m < m1; m++) {
			const float *ar = a + m * as;
			float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
			long k = 0;
			for (; k + 8 <= K; k += 8) {
				float32x4_t l, h;
				mt_ld8(b, n * bs + k, t, &l, &h);
				s0 = vfmaq_f32(s0, vld1q_f32(ar + k), l);
				s1 = vfmaq_f32(s1, vld1q_f32(ar + k + 4), h);
			}
			float r = vaddvq_f32(vaddq_f32(s0, s1));
			for (; k < K; k++) r += ar[k] * mt_get(b, n * bs + k, t);
			c[m * cs + n] = r;
		}
}

/* ---- "axpy" layout: C[m][n] = sum_k A[m][k] * B[k][n]  (a @ b: B is (K, N)) ---- */
#define MT_NBLK 1024
static inline __attribute__((always_inline)) void mt_axpy_block(const float *a, long as, const void *b, long bs, long K,
                                                                const int t, float *c, long cs, long m0, long m1,
                                                                long n0, long n1) {
	for (long nb = n0; nb < n1; nb += MT_NBLK) {             /* keep the C rows being updated in L1 */
		const long ne = nb + MT_NBLK < n1 ? nb + MT_NBLK : n1;
		for (long m = m0; m < m1; m++) memset(c + m * cs + nb, 0, (size_t)(ne - nb) * 4);
		long m = m0;
		for (; m + 4 <= m1; m += 4) {
			float *c0 = c + m * cs, *c1 = c0 + cs, *c2 = c1 + cs, *c3 = c2 + cs;
			const float *ar = a + m * as;
			long k = 0;
			for (; k + 4 <= K; k += 4) {
				float32x4_t w[4];
				/* v_r = A[m + r][k .. k+3] */
				const float32x4_t v0 = vld1q_f32(ar + k), v1 = vld1q_f32(ar + as + k),
				                  v2 = vld1q_f32(ar + 2 * as + k), v3 = vld1q_f32(ar + 3 * as + k);
				long n = nb;
				for (; n + 4 <= ne; n += 4) {
					w[0] = mt_ld4(b, k * bs + n, t);
					w[1] = mt_ld4(b, (k + 1) * bs + n, t);
					w[2] = mt_ld4(b, (k + 2) * bs + n, t);
					w[3] = mt_ld4(b, (k + 3) * bs + n, t);
#define MT_UPD(cp, v) { float32x4_t o = vld1q_f32(cp + n); o = vfmaq_laneq_f32(o, w[0], v, 0); \
	o = vfmaq_laneq_f32(o, w[1], v, 1); o = vfmaq_laneq_f32(o, w[2], v, 2); o = vfmaq_laneq_f32(o, w[3], v, 3); \
	vst1q_f32(cp + n, o); }
					MT_UPD(c0, v0) MT_UPD(c1, v1) MT_UPD(c2, v2) MT_UPD(c3, v3)
#undef MT_UPD
				}
				for (; n < ne; n++)
					for (int j = 0; j < 4; j++) {
						const float bv = mt_get(b, (k + j) * bs + n, t);
						c0[n] += ar[k + j] * bv;
						c1[n] += ar[as + k + j] * bv;
						c2[n] += ar[2 * as + k + j] * bv;
						c3[n] += ar[3 * as + k + j] * bv;
					}
			}
			for (; k < K; k++)
				for (int r = 0; r < 4; r++) {
					float *cr = c0 + r * cs;
					const float av = ar[r * as + k];
					for (long n = nb; n < ne; n++) cr[n] += av * mt_get(b, k * bs + n, t);
				}
		}
		for (; m < m1; m++) {
			float *cr = c + m * cs;
			const float *ar = a + m * as;
			long k = 0;
			for (; k + 4 <= K; k += 4) {
				const float32x4_t v = vld1q_f32(ar + k);
				long n = nb;
				for (; n + 8 <= ne; n += 8) {
					float32x4_t o0 = vld1q_f32(cr + n), o1 = vld1q_f32(cr + n + 4), l, h;
					mt_ld8(b, k * bs + n, t, &l, &h);
					o0 = vfmaq_laneq_f32(o0, l, v, 0); o1 = vfmaq_laneq_f32(o1, h, v, 0);
					mt_ld8(b, (k + 1) * bs + n, t, &l, &h);
					o0 = vfmaq_laneq_f32(o0, l, v, 1); o1 = vfmaq_laneq_f32(o1, h, v, 1);
					mt_ld8(b, (k + 2) * bs + n, t, &l, &h);
					o0 = vfmaq_laneq_f32(o0, l, v, 2); o1 = vfmaq_laneq_f32(o1, h, v, 2);
					mt_ld8(b, (k + 3) * bs + n, t, &l, &h);
					o0 = vfmaq_laneq_f32(o0, l, v, 3); o1 = vfmaq_laneq_f32(o1, h, v, 3);
					vst1q_f32(cr + n, o0);
					vst1q_f32(cr + n + 4, o1);
				}
				for (; n < ne; n++)
					for (int j = 0; j < 4; j++) cr[n] += ar[k + j] * mt_get(b, (k + j) * bs + n, t);
			}
			for (; k < K; k++) {
				const float av = ar[k];
				for (long n = nb; n < ne; n++) cr[n] += av * mt_get(b, k * bs + n, t);
			}
		}
	}
}

typedef struct {
	int axpy, btype, split_m;
	const float *a, *bias;
	const void *b;
	long as, bs, M, N, K, cs;
	float *c;
	long unit;                  /* items per work unit along the split dimension */
} mt_job;

static void mt_run(const mt_job *J, long m0, long m1, long n0, long n1) {
#define MT_CASE(T) \
	if (J->axpy) mt_axpy_block(J->a, J->as, J->b, J->bs, J->K, T, J->c, J->cs, m0, m1, n0, n1); \
	else mt_dot_block(J->a, J->as, J->b, J->bs, J->K, T, J->c, J->cs, m0, m1, n0, n1);
	if (J->btype == MT_F32) { MT_CASE(MT_F32) }
	else if (J->btype == MT_BF16) { MT_CASE(MT_BF16) }
	else { MT_CASE(MT_F16) }
#undef MT_CASE
	if (J->bias)
		for (long m = m0; m < m1; m++) {
			float *cr = J->c + m * J->cs;
			long n = n0;
			for (; n + 4 <= n1; n += 4) vst1q_f32(cr + n, vaddq_f32(vld1q_f32(cr + n), vld1q_f32(J->bias + n)));
			for (; n < n1; n++) cr[n] += J->bias[n];
		}
}

static void mt_range(void *v, int b, int e) {
	const mt_job *J = v;
	const long dim = J->split_m ? J->M : J->N;
	const long lo = (long)b * J->unit, hi = (long)e * J->unit < dim ? (long)e * J->unit : dim;
	if (J->split_m) mt_run(J, lo, hi, 0, J->N);
	else mt_run(J, 0, J->M, lo, hi);
}

/* Below this many multiply-adds one core is faster than waking the pool. */
#define MT_PAR_MACS 120000L

static void mt_matmul(rk_ctx *ctx, mt_job *J) {
	const double macs = (double)J->M * J->N * J->K;
	if (macs < MT_PAR_MACS || ctx->threads <= 1) { mt_run(J, 0, J->M, 0, J->N); return; }
	J->split_m = J->M >= J->N || (J->M >= 64 && J->N < 64);
	const long dim = J->split_m ? J->M : J->N;
	/* several chunks per thread, so a thread that lands on a slow core doesn't hold everyone up */
	/* axpy over N walks K rows of B at once: wide pieces (one per thread) keep those walks long enough to prefetch */
	const int wide = J->axpy && !J->split_m;
	long unit = wide ? 128 : 4;
	long want = dim / (wide ? ctx->threads + 1L : 4L * (ctx->threads + 1));
	if (want > unit) unit = want / unit * unit;
	J->unit = unit;
	parallel_for(ctx, (int)((dim + unit - 1) / unit), 1, mt_range, J);
}

/*
 * C[M][N] (fp32, rows cs apart) = A[M][K] (fp32, rows as apart) * op(B) (+ bias[N]).
 * axpy = 0: B is (N, K), C = A B^T.  axpy = 1: B is (K, N), C = A B.  bs = B's row stride, in elements.
 */
int rk_cpu_matmul(rk_ctx *ctx, int axpy, int btype, long M, long N, long K, const float *a, long as, const void *b,
                  long bs, const float *bias, float *c, long cs) {
	if (M <= 0 || N <= 0) return 0;
	mt_job J = { .axpy = axpy, .btype = btype, .a = a, .bias = bias, .b = b, .as = as, .bs = bs, .M = M, .N = N,
	             .K = K, .c = c, .cs = cs };
	mt_matmul(ctx, &J);
	return 0;
}

/* ------------------------------------------------------------------------------------
 * LSTM / GRU recurrences, given the input projections xp[T][B][G] = x W_ih^T + b_ih (G = 4H LSTM, 3H GRU).
 * The buffer layouts are the ones rk3588_torch/rnn.py saves for backward: acts[T][B][G] (activated gates, by
 * time), hs[T+1][B][H] and cs[T+1][B][H] (states in processing order), hns[T][B][H] (GRU: h W_hn^T + b_hn).
 * ---------------------------------------------------------------------------------- */
static inline float32x4_t rn_sigmoid(float32x4_t v) {
	return vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), exp_ps(vnegq_f32(v))));
}
static inline float32x4_t rn_tanh(float32x4_t v) {
	/* tanh(x) = sign(x) * (1 - 2 / (exp(2|x|) + 1)); a short odd series near 0 keeps relative accuracy */
	const float32x4_t a = vabsq_f32(v), one = vdupq_n_f32(1.f), x2 = vmulq_f32(v, v);
	float32x4_t big = vsubq_f32(one, vdivq_f32(vdupq_n_f32(2.f), vaddq_f32(exp_ps(vaddq_f32(a, a)), one)));
	big = vbslq_f32(vdupq_n_u32(0x80000000u), v, big);                  /* copy the sign */
	float32x4_t p = vfmaq_f32(vdupq_n_f32(-0.33333333f), vfmaq_f32(vdupq_n_f32(0.13333333f), x2,
	                          vdupq_n_f32(-0.05396825f)), x2);
	const float32x4_t small = vfmaq_f32(v, vmulq_f32(v, x2), p);
	return vbslq_f32(vcltq_f32(a, vdupq_n_f32(0.25f)), small, big);
}
#define RN_LOOP(n, body4, body1) do { long i = 0; for (; i + 4 <= (n); i += 4) { body4 } \
	for (; i < (n); i++) { body1 } } while (0)
static inline float rn_sig1(float v) { return 1.f / (1.f + expf(-v)); }

/* acts[.., dst .. dst+n) = f(x + add[ + bias]) */
static inline void rn_act(float *out, const float *x, const float *add, const float *bias, long n, int is_tanh) {
	long i = 0;
	for (; i + 4 <= n; i += 4) {
		float32x4_t v = vaddq_f32(vld1q_f32(x + i), vld1q_f32(add + i));
		if (bias) v = vaddq_f32(v, vld1q_f32(bias + i));
		vst1q_f32(out + i, is_tanh ? rn_tanh(v) : rn_sigmoid(v));
	}
	for (; i < n; i++) {
		const float v = x[i] + add[i] + (bias ? bias[i] : 0.f);
		out[i] = is_tanh ? tanhf(v) : rn_sig1(v);
	}
}

/*
 * cell 0 = LSTM, 1 = GRU. w_hh is the (G, H) recurrent weight (contiguous fp32). Step k processes time
 * t = reverse ? T-1-k : k. hs[0] (and cs[0]) must hold the initial state; y[T][B][H] is filled by time.
 * hns is only used (and required) by the GRU, cs only by the LSTM.
 */
int rk_rnn_forward(rk_ctx *ctx, int cell, long T, long B, long H, const float *xp, const float *w_hh,
                   const float *b_hh, int reverse, float *acts, float *hs, float *cs, float *hns, float *y) {
	const long G = (cell ? 3 : 4) * H;
	float *hp = malloc((size_t)(B * G) * sizeof(float));
	if (!hp) { set_err(ctx, "rnn: out of memory"); return -1; }
	for (long k = 0; k < T; k++) {
		const long t = reverse ? T - 1 - k : k;
		const float *h = hs + k * B * H;
		float *hn = hs + (k + 1) * B * H;
		mt_job J = { .axpy = 0, .btype = MT_F32, .a = h, .b = w_hh, .as = H, .bs = H, .M = B, .N = G, .K = H,
		             .c = hp, .cs = G };
		mt_matmul(ctx, &J);
		for (long s = 0; s < B; s++) {
			const float *x = xp + (t * B + s) * G, *p = hp + s * G;
			float *a = acts + (t * B + s) * G;
			if (!cell) {
				rn_act(a, x, p, b_hh, 2 * H, 0);
				rn_act(a + 2 * H, x + 2 * H, p + 2 * H, b_hh ? b_hh + 2 * H : NULL, H, 1);
				rn_act(a + 3 * H, x + 3 * H, p + 3 * H, b_hh ? b_hh + 3 * H : NULL, H, 0);
				const float *c = cs + (k * B + s) * H;
				float *cn = cs + ((k + 1) * B + s) * H, *o = hn + s * H;
				const float *in = a, *fg = a + H, *g = a + 2 * H, *og = a + 3 * H;
				RN_LOOP(H,
					const float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(fg + i), vld1q_f32(c + i)),
					                                vld1q_f32(in + i), vld1q_f32(g + i));
					vst1q_f32(cn + i, v);
					vst1q_f32(o + i, vmulq_f32(vld1q_f32(og + i), rn_tanh(v)));,
					cn[i] = fg[i] * c[i] + in[i] * g[i];
					o[i] = og[i] * tanhf(cn[i]););
			} else {
				/* r, z from x + (h W + b); n = tanh(x_n + r * (h W_hn + b_hn)); h' = z h + (1 - z) n */
				rn_act(a, x, p, b_hh, 2 * H, 0);
				float *hq = hns + (t * B + s) * H, *o = hn + s * H;
				const float *r = a, *z = a + H, *hprev = h + s * H, *bn = b_hh ? b_hh + 2 * H : NULL;
				float *n = a + 2 * H;
				RN_LOOP(H,
					float32x4_t q = vld1q_f32(p + 2 * H + i);
					if (bn) q = vaddq_f32(q, vld1q_f32(bn + i));
					vst1q_f32(hq + i, q);
					const float32x4_t nv = rn_tanh(vfmaq_f32(vld1q_f32(x + 2 * H + i), vld1q_f32(r + i), q));
					vst1q_f32(n + i, nv);
					vst1q_f32(o + i, vfmaq_f32(nv, vsubq_f32(vld1q_f32(hprev + i), nv), vld1q_f32(z + i)));,
					const float q = p[2 * H + i] + (bn ? bn[i] : 0.f);
					hq[i] = q;
					n[i] = tanhf(x[2 * H + i] + r[i] * q);
					o[i] = n[i] + (hprev[i] - n[i]) * z[i];);
			}
		}
		memcpy(y + t * B * H, hn, (size_t)(B * H) * sizeof(float));
	}
	free(hp);
	return 0;
}

/*
 * Backward of rk_rnn_forward. dy[T][B][H] (may be NULL), dh [B][H] holds dh_n on entry and dh_0 on exit, dc likewise
 * (LSTM). Outputs: dx[T][B][G] = d loss / d xp, and for the GRU dp[T][B][G] = d loss / d (h W_hh^T + b_hh); the
 * LSTM's two are the same tensor, so dp is unused. The caller forms dW_hh = dp^T h_prev as one GEMM.
 */
int rk_rnn_backward(rk_ctx *ctx, int cell, long T, long B, long H, const float *acts, const float *hs,
                    const float *cs, const float *hns, const float *w_hh, int reverse, const float *dy, float *dh,
                    float *dc, float *dx, float *dp) {
	const long G = (cell ? 3 : 4) * H;
	float *tmp = malloc((size_t)(B * H) * sizeof(float));
	float *wt = malloc((size_t)(H * G) * sizeof(float));        /* (H, G): the dot layout is the fast one */
	if (!tmp || !wt) { free(tmp); free(wt); set_err(ctx, "rnn: out of memory"); return -1; }
	for (long g = 0; g < G; g++)
		for (long h = 0; h < H; h++) wt[h * G + g] = w_hh[g * H + h];
	for (long k = T - 1; k >= 0; k--) {
		const long t = reverse ? T - 1 - k : k;
		if (dy)
			for (long i = 0; i < B * H; i++) dh[i] += dy[t * B * H + i];
		for (long s = 0; s < B; s++) {
			const float *a = acts + (t * B + s) * G;
			float *d = dx + (t * B + s) * G, *dhr = dh + s * H;
			if (!cell) {
				const float *in = a, *fg = a + H, *g = a + 2 * H, *og = a + 3 * H;
				const float *c = cs + (k * B + s) * H, *cn = cs + ((k + 1) * B + s) * H;
				float *dcr = dc + s * H;
				const float32x4_t one = vdupq_n_f32(1.f);
				RN_LOOP(H,
					const float32x4_t tc = rn_tanh(vld1q_f32(cn + i)); const float32x4_t ov = vld1q_f32(og + i);
					const float32x4_t iv = vld1q_f32(in + i); const float32x4_t fv = vld1q_f32(fg + i);
					const float32x4_t gv = vld1q_f32(g + i); const float32x4_t hv = vld1q_f32(dhr + i);
					vst1q_f32(d + 3 * H + i, vmulq_f32(vmulq_f32(hv, tc), vmulq_f32(ov, vsubq_f32(one, ov))));
					const float32x4_t cc = vfmaq_f32(vld1q_f32(dcr + i), vmulq_f32(hv, ov), vfmsq_f32(one, tc, tc));
					vst1q_f32(d + i, vmulq_f32(vmulq_f32(cc, gv), vmulq_f32(iv, vsubq_f32(one, iv))));
					vst1q_f32(d + H + i, vmulq_f32(vmulq_f32(cc, vld1q_f32(c + i)),
					                               vmulq_f32(fv, vsubq_f32(one, fv))));
					vst1q_f32(d + 2 * H + i, vmulq_f32(vmulq_f32(cc, iv), vfmsq_f32(one, gv, gv)));
					vst1q_f32(dcr + i, vmulq_f32(cc, fv));,
					const float tc = tanhf(cn[i]);
					d[3 * H + i] = dhr[i] * tc * (og[i] * (1.f - og[i]));
					const float cc = dcr[i] + dhr[i] * og[i] * (1.f - tc * tc);
					d[i] = cc * g[i] * (in[i] * (1.f - in[i]));
					d[H + i] = cc * c[i] * (fg[i] * (1.f - fg[i]));
					d[2 * H + i] = cc * in[i] * (1.f - g[i] * g[i]);
					dcr[i] = cc * fg[i];);
			} else {
				const float *r = a, *z = a + H, *n = a + 2 * H;
				const float *hq = hns + (t * B + s) * H, *hprev = hs + (k * B + s) * H;
				float *q = dp + (t * B + s) * G;
				for (long i = 0; i < H; i++) {              /* auto-vectorized */
					const float dn = dhr[i] * (1.f - z[i]) * (1.f - n[i] * n[i]);
					d[2 * H + i] = dn;
					q[2 * H + i] = dn * r[i];
					d[i] = dn * hq[i] * (r[i] * (1.f - r[i]));
					d[H + i] = (hprev[i] - n[i]) * dhr[i] * (z[i] * (1.f - z[i]));
				}
				memcpy(q, d, (size_t)(2 * H) * sizeof(float));
				for (long i = 0; i < H; i++) dhr[i] *= z[i];
			}
		}
		/* through h_{t-1}: LSTM dh = d W_hh, GRU dh = dh z + dp W_hh */
		const float *src = (cell ? dp : dx) + t * B * G;
		mt_job J = { .axpy = 0, .btype = MT_F32, .a = src, .b = wt, .as = G, .bs = G, .M = B, .N = H, .K = G,
		             .c = cell ? tmp : dh, .cs = H };
		mt_matmul(ctx, &J);
		if (cell)
			for (long i = 0; i < B * H; i++) dh[i] += tmp[i];
	}
	free(tmp);
	free(wt);
	return 0;
}
