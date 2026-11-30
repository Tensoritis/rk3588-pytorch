/*
 * CPU flash attention (fp32, NEON) for the attention calls that stay off the NPU: head sizes below 128 or
 * problems too small to pay for NPU jobs. PyTorch's aarch64 wheels run F.scaled_dot_product_attention through a
 * generic flash-attention kernel ("CPU capability: DEFAULT") that takes 25-40% of a small-head transformer
 * training step here. This file is included by rknpu_gemm.c (it uses its thread pool and exp_ps).
 *
 * Layout: q [B][L][E], k [B][S][E], v [B][S][Ev], out / dout [B][L][Ev], lse [B][L], all contiguous fp32;
 * E and Ev multiples of 4, at most AT_MAXD. mask: optional additive fp32, element (b, i, j) at
 * mask[moff[b] + i * mrs + j] (mrs = 0 broadcasts one row over all queries). causal is top-left aligned
 * (query i sees keys j <= i), as in PyTorch.
 *
 * Forward: per work item (batch b, 8 query rows) loop over blocks of 64 keys with an online softmax (running
 * max / sum, the output accumulator is rescaled when the max grows); lse = max + log(sum) is saved.
 * Backward: P is recomputed from lse (nothing of size L x S is stored). Pass 1 owns a tile of 8 keys and
 * produces dK, dV; pass 2 owns 8 queries and produces dQ, so no two threads write the same output.
 */
#include <math.h>
#include <stdlib.h>

#define AT_QR 8       /* query rows per work item */
#define AT_KB 64      /* keys per block */
#define AT_KR 8       /* key rows per work item (backward dK / dV) */
#define AT_QB 64      /* queries per block (backward dK / dV) */
#define AT_MAXD 256

typedef struct {
	int bwd, causal;
	const float *q, *k, *v, *mask;
	const long *moff;
	long mrs;
	float *out;             /* fwd: output; bwd: the forward output (input) */
	float *lse;             /* fwd: output; bwd: input */
	const float *dout;
	float *dq, *dk, *dv;
	float *delta;           /* bwd scratch [B][L] */
	long B, L, S, E, Ev;
	float scale;
} at_job;

static inline long at_min(long a, long b) { return a < b ? a : b; }

/* C[m][n] = sum_k A[m][k] * B[n][k]  (K a multiple of 4) */
static void at_dot(const float *A, long lda, const float *B, long ldb, float *C, long ldc, int M, int N, int K) {
#if HAVE_NEON8
	int m = 0;
	for (; m + 4 <= M; m += 4) {
		int n = 0;
		for (; n + 4 <= N; n += 4) {
			float32x4_t c[4][4];
			for (int i = 0; i < 4; i++)
				for (int j = 0; j < 4; j++) c[i][j] = vdupq_n_f32(0.f);
			const float *a0 = A + (long)m * lda, *b0 = B + (long)n * ldb;
			for (int k = 0; k < K; k += 4) {
				float32x4_t a[4], b[4];
				for (int i = 0; i < 4; i++) a[i] = vld1q_f32(a0 + (long)i * lda + k);
				for (int j = 0; j < 4; j++) b[j] = vld1q_f32(b0 + (long)j * ldb + k);
				for (int i = 0; i < 4; i++)
					for (int j = 0; j < 4; j++) c[i][j] = vfmaq_f32(c[i][j], a[i], b[j]);
			}
			for (int i = 0; i < 4; i++) {          /* pairwise adds: the four sums of row i land in one vector */
				float32x4_t t = vpaddq_f32(vpaddq_f32(c[i][0], c[i][1]), vpaddq_f32(c[i][2], c[i][3]));
				vst1q_f32(C + (long)(m + i) * ldc + n, t);
			}
		}
		for (; n < N; n++)
			for (int i = 0; i < 4; i++) {
				float32x4_t s = vdupq_n_f32(0.f);
				const float *a = A + (long)(m + i) * lda, *b = B + (long)n * ldb;
				for (int k = 0; k < K; k += 4) s = vfmaq_f32(s, vld1q_f32(a + k), vld1q_f32(b + k));
				C[(long)(m + i) * ldc + n] = vaddvq_f32(s);
			}
	}
	for (; m < M; m++)
		for (int n = 0; n < N; n++) {
			float32x4_t s = vdupq_n_f32(0.f);
			const float *a = A + (long)m * lda, *b = B + (long)n * ldb;
			for (int k = 0; k < K; k += 4) s = vfmaq_f32(s, vld1q_f32(a + k), vld1q_f32(b + k));
			C[(long)m * ldc + n] = vaddvq_f32(s);
		}
#else
	for (int m = 0; m < M; m++)
		for (int n = 0; n < N; n++) {
			float s = 0.f;
			for (int k = 0; k < K; k++) s += A[(long)m * lda + k] * B[(long)n * ldb + k];
			C[(long)m * ldc + n] = s;
		}
#endif
}

#if HAVE_NEON8
static inline __attribute__((always_inline)) void at_axpy_blk(const float *W, long wsm, long wsk, const float *B,
		long ldb, float *C, long ldc, int K, const int mr, const int nv) {
	float32x4_t acc[4][4];
	for (int i = 0; i < mr; i++)
		for (int j = 0; j < nv; j++) acc[i][j] = vld1q_f32(C + (long)i * ldc + 4 * j);
	for (int k = 0; k < K; k++) {
		float32x4_t b[4];
		for (int j = 0; j < nv; j++) b[j] = vld1q_f32(B + (long)k * ldb + 4 * j);
		for (int i = 0; i < mr; i++) {
			float32x4_t w = vdupq_n_f32(W[(long)i * wsm + (long)k * wsk]);
			for (int j = 0; j < nv; j++) acc[i][j] = vfmaq_f32(acc[i][j], b[j], w);
		}
	}
	for (int i = 0; i < mr; i++)
		for (int j = 0; j < nv; j++) vst1q_f32(C + (long)i * ldc + 4 * j, acc[i][j]);
}
#endif

/* C[m][0:N] += sum_{k<K} W[m * wsm + k * wsk] * B[k][0:N]  (N a multiple of 4) */
static void at_axpy(const float *W, long wsm, long wsk, const float *B, long ldb, float *C, long ldc, int M, int N,
                    int K) {
#if HAVE_NEON8
	for (int m0 = 0; m0 < M; m0 += 4) {
		int mr = M - m0 < 4 ? M - m0 : 4;
		for (int n0 = 0; n0 < N; n0 += 16) {
			int nv = (N - n0) / 4 < 4 ? (N - n0) / 4 : 4;
			const float *w = W + (long)m0 * wsm;
			if (mr == 4 && nv == 4) at_axpy_blk(w, wsm, wsk, B + n0, ldb, C + (long)m0 * ldc + n0, ldc, K, 4, 4);
			else at_axpy_blk(w, wsm, wsk, B + n0, ldb, C + (long)m0 * ldc + n0, ldc, K, mr, nv);
		}
	}
#else
	for (int m = 0; m < M; m++)
		for (int k = 0; k < K; k++) {
			float w = W[(long)m * wsm + (long)k * wsk];
			for (int n = 0; n < N; n++) C[(long)m * ldc + n] += w * B[(long)k * ldb + n];
		}
#endif
}

/* x[j] = x[j] * scale + (mask ? mask[j] : 0) for j < n; returns the max */
static float at_scale_max(float *x, const float *mask, int n, float scale) {
	float mx = -INFINITY;
	int j = 0;
#if HAVE_NEON8
	float32x4_t vm = vdupq_n_f32(-INFINITY);
	for (; j + 4 <= n; j += 4) {
		float32x4_t v = vmulq_n_f32(vld1q_f32(x + j), scale);
		if (mask) v = vaddq_f32(v, vld1q_f32(mask + j));
		vst1q_f32(x + j, v);
		vm = vmaxq_f32(vm, v);
	}
	mx = vmaxvq_f32(vm);
#endif
	for (; j < n; j++) {
		float v = x[j] * scale + (mask ? mask[j] : 0.f);
		x[j] = v;
		if (v > mx) mx = v;
	}
	return mx;
}

/* x[j] = exp(x[j] - sub) for j < n, returns the sum */
static float at_exp_row(float *x, int n, float sub) {
	float sum = 0.f;
	int j = 0;
#if HAVE_NEON8
	float32x4_t acc = vdupq_n_f32(0.f), vs = vdupq_n_f32(sub);
	for (; j + 4 <= n; j += 4) {
		float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(x + j), vs));
		vst1q_f32(x + j, e);
		acc = vaddq_f32(acc, e);
	}
	sum = vaddvq_f32(acc);
#endif
	for (; j < n; j++) { x[j] = expf(x[j] - sub); sum += x[j]; }
	return sum;
}

static void at_fwd_item(const at_job *J, long b, long l0) {
	const long L = J->L, S = J->S, E = J->E, Ev = J->Ev;
	const int R = (int)at_min(AT_QR, L - l0);
	float m[AT_QR], l[AT_QR];
	float o[AT_QR][AT_MAXD] __attribute__((aligned(16)));
	float sc[AT_QR][AT_KB] __attribute__((aligned(16)));
	for (int i = 0; i < R; i++) {
		m[i] = -INFINITY;
		l[i] = 0.f;
		for (long e = 0; e < Ev; e++) o[i][e] = 0.f;
	}
	long smax = S;
	if (J->causal) smax = at_min(S, l0 + R);
	const float *q = J->q + (b * L + l0) * E;
	for (long kb = 0; kb < smax; kb += AT_KB) {
		const int nk = (int)at_min(AT_KB, smax - kb);
		at_dot(q, E, J->k + (b * S + kb) * E, E, &sc[0][0], AT_KB, R, nk, (int)E);
		for (int i = 0; i < R; i++) {
			float *s = sc[i];
			const long row = l0 + i;
			int nvalid = nk;
			if (J->causal) {
				long lim = row - kb + 1;
				if (lim < nvalid) nvalid = lim < 0 ? 0 : (int)lim;
			}
			const float *mrow = J->mask ? J->mask + J->moff[b] + row * J->mrs + kb : NULL;
			float mx = at_scale_max(s, mrow, nvalid, J->scale);
			if (mx == -INFINITY) {                          /* nothing visible in this block */
				for (int j = 0; j < nk; j++) s[j] = 0.f;
				continue;
			}
			const float mn = mx > m[i] ? mx : m[i];
			const float alpha = m[i] == -INFINITY ? 0.f : expf(m[i] - mn);
			if (alpha != 1.f) {
				for (long e = 0; e < Ev; e++) o[i][e] *= alpha;
				l[i] *= alpha;
			}
			l[i] += at_exp_row(s, nvalid, mn);
			for (int j = nvalid; j < nk; j++) s[j] = 0.f;
			m[i] = mn;
		}
		at_axpy(&sc[0][0], AT_KB, 1, J->v + (b * S + kb) * Ev, Ev, &o[0][0], AT_MAXD, R, (int)Ev, nk);
	}
	for (int i = 0; i < R; i++) {
		const float inv = 1.f / l[i];
		float *dst = J->out + (b * L + l0 + i) * Ev;
		for (long e = 0; e < Ev; e++) dst[e] = o[i][e] * inv;
		J->lse[b * L + l0 + i] = m[i] + logf(l[i]);
	}
}

/* backward pass 1: dK, dV for keys [j0, j0 + KR) of batch b */
static void at_bwd_kv_item(const at_job *J, long b, long j0) {
	const long L = J->L, S = J->S, E = J->E, Ev = J->Ev;
	const int KR = (int)at_min(AT_KR, S - j0);
	float dk[AT_KR][AT_MAXD] __attribute__((aligned(16)));
	float dv[AT_KR][AT_MAXD] __attribute__((aligned(16)));
	float st[AT_KR][AT_QB] __attribute__((aligned(16)));
	float dpt[AT_KR][AT_QB] __attribute__((aligned(16)));
	float mt[AT_QB] __attribute__((aligned(16)));
	for (int j = 0; j < KR; j++) {
		for (long e = 0; e < E; e++) dk[j][e] = 0.f;
		for (long e = 0; e < Ev; e++) dv[j][e] = 0.f;
	}
	const float *kt = J->k + (b * S + j0) * E, *vt = J->v + (b * S + j0) * Ev;
	for (long qb = J->causal ? j0 : 0; qb < L; qb += AT_QB) {
		const int nq = (int)at_min(AT_QB, L - qb);
		at_dot(kt, E, J->q + (b * L + qb) * E, E, &st[0][0], AT_QB, KR, nq, (int)E);
		at_dot(vt, Ev, J->dout + (b * L + qb) * Ev, Ev, &dpt[0][0], AT_QB, KR, nq, (int)Ev);
		const float *lse = J->lse + b * L + qb, *dl = J->delta + b * L + qb;
		for (int jj = 0; jj < KR; jj++) {
			const long j = j0 + jj;
			float *s = st[jj], *dp = dpt[jj];
			if (J->mask) {
				if (J->mrs == 0) { const float mv = J->mask[J->moff[b] + j]; for (int ii = 0; ii < nq; ii++) mt[ii] = mv; }
				else for (int ii = 0; ii < nq; ii++) mt[ii] = J->mask[J->moff[b] + (qb + ii) * J->mrs + j];
			}
			int ii = 0;
#if HAVE_NEON8
			for (; ii + 4 <= nq; ii += 4) {
				float32x4_t x = vmulq_n_f32(vld1q_f32(s + ii), J->scale);
				if (J->mask) x = vaddq_f32(x, vld1q_f32(mt + ii));
				float32x4_t p = exp_ps(vsubq_f32(x, vld1q_f32(lse + ii)));
				vst1q_f32(s + ii, p);
				vst1q_f32(dp + ii, vmulq_f32(p, vsubq_f32(vld1q_f32(dp + ii), vld1q_f32(dl + ii))));
			}
#endif
			for (; ii < nq; ii++) {
				float p = expf(s[ii] * J->scale + (J->mask ? mt[ii] : 0.f) - lse[ii]);
				s[ii] = p;
				dp[ii] = p * (dp[ii] - dl[ii]);
			}
			if (J->causal) {                                  /* queries above the diagonal do not see key j */
				long z = j - qb < nq ? j - qb : nq;
				for (long q0 = 0; q0 < z; q0++) { s[q0] = 0.f; dp[q0] = 0.f; }
			}
		}
		at_axpy(&st[0][0], AT_QB, 1, J->dout + (b * L + qb) * Ev, Ev, &dv[0][0], AT_MAXD, KR, (int)Ev, nq);
		at_axpy(&dpt[0][0], AT_QB, 1, J->q + (b * L + qb) * E, E, &dk[0][0], AT_MAXD, KR, (int)E, nq);
	}
	for (int jj = 0; jj < KR; jj++) {
		float *dkd = J->dk + (b * S + j0 + jj) * E, *dvd = J->dv + (b * S + j0 + jj) * Ev;
		for (long e = 0; e < E; e++) dkd[e] = dk[jj][e] * J->scale;
		for (long e = 0; e < Ev; e++) dvd[e] = dv[jj][e];
	}
}

/* backward pass 2: dQ for queries [l0, l0 + R) of batch b */
static void at_bwd_q_item(const at_job *J, long b, long l0) {
	const long L = J->L, S = J->S, E = J->E, Ev = J->Ev;
	const int R = (int)at_min(AT_QR, L - l0);
	float dq[AT_QR][AT_MAXD] __attribute__((aligned(16)));
	float sc[AT_QR][AT_KB] __attribute__((aligned(16)));
	float dp[AT_QR][AT_KB] __attribute__((aligned(16)));
	for (int i = 0; i < R; i++)
		for (long e = 0; e < E; e++) dq[i][e] = 0.f;
	long smax = J->causal ? at_min(S, l0 + R) : S;
	const float *q = J->q + (b * L + l0) * E, *dout = J->dout + (b * L + l0) * Ev;
	for (long kb = 0; kb < smax; kb += AT_KB) {
		const int nk = (int)at_min(AT_KB, smax - kb);
		at_dot(q, E, J->k + (b * S + kb) * E, E, &sc[0][0], AT_KB, R, nk, (int)E);
		at_dot(dout, Ev, J->v + (b * S + kb) * Ev, Ev, &dp[0][0], AT_KB, R, nk, (int)Ev);
		for (int i = 0; i < R; i++) {
			const long row = l0 + i;
			const float lse = J->lse[b * L + row], dl = J->delta[b * L + row];
			const float *mrow = J->mask ? J->mask + J->moff[b] + row * J->mrs + kb : NULL;
			float *s = sc[i], *d = dp[i];
			int nvalid = nk;
			if (J->causal) {
				long lim = row - kb + 1;
				if (lim < nvalid) nvalid = lim < 0 ? 0 : (int)lim;
			}
			at_scale_max(s, mrow, nvalid, J->scale);
			at_exp_row(s, nvalid, lse);
			int j = 0;
#if HAVE_NEON8
			const float32x4_t vdl = vdupq_n_f32(dl);
			for (; j + 4 <= nvalid; j += 4)
				vst1q_f32(d + j, vmulq_f32(vld1q_f32(s + j), vsubq_f32(vld1q_f32(d + j), vdl)));
#endif
			for (; j < nvalid; j++) d[j] = s[j] * (d[j] - dl);
			for (int j = nvalid; j < nk; j++) d[j] = 0.f;
		}
		at_axpy(&dp[0][0], AT_KB, 1, J->k + (b * S + kb) * E, E, &dq[0][0], AT_MAXD, R, (int)E, nk);
	}
	for (int i = 0; i < R; i++) {
		float *dst = J->dq + (b * L + l0 + i) * E;
		for (long e = 0; e < E; e++) dst[e] = dq[i][e] * J->scale;
	}
}

static void at_fwd_range(void *v, int b, int e) {
	const at_job *J = v;
	const long nqb = (J->L + AT_QR - 1) / AT_QR;
	for (int i = b; i < e; i++) at_fwd_item(J, i / nqb, (nqb - 1 - i % nqb) * AT_QR);    /* heavy (late) rows first */
}
static void at_delta_range(void *v, int b, int e) {
	const at_job *J = v;
	for (int r = b; r < e; r++) {
		const float *o = J->out + (long)r * J->Ev, *d = J->dout + (long)r * J->Ev;
		float s = 0.f;
		for (long k = 0; k < J->Ev; k++) s += o[k] * d[k];
		J->delta[r] = s;
	}
}
static void at_bwd_kv_range(void *v, int b, int e) {
	const at_job *J = v;
	const long nkb = (J->S + AT_KR - 1) / AT_KR;
	for (int i = b; i < e; i++) at_bwd_kv_item(J, i / nkb, (i % nkb) * AT_KR);
}
static void at_bwd_q_range(void *v, int b, int e) {
	const at_job *J = v;
	const long nqb = (J->L + AT_QR - 1) / AT_QR;
	for (int i = b; i < e; i++) at_bwd_q_item(J, i / nqb, (nqb - 1 - i % nqb) * AT_QR);
}

/* backward != 0: out = forward output, lse and dout inputs, dq / dk / dv outputs; else out / lse are outputs. */
int rk_attention(rk_ctx *ctx, int backward, const float *q, const float *k, const float *v, const float *mask,
                 const long *moff, long mrs, int causal, float scale, float *out, float *lse, const float *dout,
                 float *dq, float *dk, float *dv, long B, long L, long S, long E, long Ev) {
	if (B <= 0 || L <= 0 || S <= 0) return 0;
	if (E <= 0 || Ev <= 0 || E > AT_MAXD || Ev > AT_MAXD || (E & 3) || (Ev & 3)) return -1;
	at_job J = { .bwd = backward, .causal = causal, .q = q, .k = k, .v = v, .mask = mask, .moff = moff, .mrs = mrs,
	             .out = out, .lse = lse, .dout = dout, .dq = dq, .dk = dk, .dv = dv, .B = B, .L = L, .S = S,
	             .E = E, .Ev = Ev, .scale = scale };
	if (!backward) {
		parallel_for(ctx, (int)(B * ((L + AT_QR - 1) / AT_QR)), 1, at_fwd_range, &J);
		return 0;
	}
	J.delta = malloc((size_t)(B * L) * sizeof(float));
	if (!J.delta) return -1;
	parallel_for(ctx, (int)(B * L), (int)(4096 / Ev > 0 ? 4096 / Ev : 1), at_delta_range, &J);
	parallel_for(ctx, (int)(B * ((S + AT_KR - 1) / AT_KR)), 1, at_bwd_kv_range, &J);
	parallel_for(ctx, (int)(B * ((L + AT_QR - 1) / AT_QR)), 1, at_bwd_q_range, &J);
	free(J.delta);
	return 0;
}
