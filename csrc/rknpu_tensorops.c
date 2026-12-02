/*
 * Threaded NEON kernels for the small tensor ops that profiling a training step showed on the CPU critical path
 * (Rock 5B, three threads):
 *
 *   rk_sum_rows   bias gradients of Linear: out[n] = sum_m x[m, n]. aten::sum over dim 0 of a (1024, 2048) fp32
 *                 matrix took 5.4 ms (1.5 GB/s); this is memory-bound at ~0.5 ms.
 *   rk_sum_nchw   bias gradients of Conv2d: out[c] = sum over (n, h, w) of x[n, c, h, w].
 *   rk_maxpool2d  max_pool2d forward (value + one byte per output naming the window tap) and backward. PyTorch's
 *                 max_pool2d_with_indices on an (8, 64, 64, 64) tensor took 22 ms, the largest single CPU op of a
 *                 ResNet-18 step.
 *   rk_wflip      the weight that turns a convolution's backward-data pass into a convolution: transpose the
 *                 in/out channels of every group and flip the kernel taps in one pass (PyTorch: reshape,
 *                 transpose, flip and a contiguous() copy, about 3.5 ms for a 256 x 256 x 3 x 3 weight).
 *
 * This file is included by rknpu_gemm.c (it uses its thread pool).
 */
#include <stdint.h>
#include <string.h>

/* ---------------------------------------------------------------------------------------------------------
 * sum over rows
 * ------------------------------------------------------------------------------------------------------- */
#define TO_CB 64      /* columns per work item: 256 B of every row, a few cache lines */
#define TO_RCHUNK 128 /* rows summed in registers before they are added to the running total (keeps the error ~ sqrt) */

typedef struct { const float *x; float *out; long M, N; } sumrows_job;

static void sumrows_range(void *v, int b, int e) {
	const sumrows_job *J = v;
	const long M = J->M, N = J->N;
	for (int it = b; it < e; it++) {
		const long n0 = (long)it * TO_CB;
		const long nb = N - n0 < TO_CB ? N - n0 : TO_CB;
#if defined(__ARM_NEON)
		if (nb == TO_CB) {
			float32x4_t tot[TO_CB / 4];
			for (int j = 0; j < TO_CB / 4; j++) tot[j] = vdupq_n_f32(0.f);
			for (long m0 = 0; m0 < M; m0 += TO_RCHUNK) {
				const long m1 = m0 + TO_RCHUNK < M ? m0 + TO_RCHUNK : M;
				float32x4_t acc[TO_CB / 4];
				for (int j = 0; j < TO_CB / 4; j++) acc[j] = vdupq_n_f32(0.f);
				for (long m = m0; m < m1; m++) {
					const float *p = J->x + m * N + n0;
					for (int j = 0; j < TO_CB / 4; j++) acc[j] = vaddq_f32(acc[j], vld1q_f32(p + 4 * j));
				}
				for (int j = 0; j < TO_CB / 4; j++) tot[j] = vaddq_f32(tot[j], acc[j]);
			}
			for (int j = 0; j < TO_CB / 4; j++) vst1q_f32(J->out + n0 + 4 * j, tot[j]);
			continue;
		}
#endif
		for (long n = 0; n < nb; n++) {
			double s = 0.0;
			for (long m = 0; m < M; m++) s += J->x[m * N + n0 + n];
			J->out[n0 + n] = (float)s;
		}
	}
}

int rk_sum_rows(rk_ctx *ctx, const float *x, float *out, long M, long N) {
	if (M <= 0 || N <= 0) return -1;
	sumrows_job J = { x, out, M, N };
	const long blocks = (N + TO_CB - 1) / TO_CB;
	/* split tall, narrow matrices over rows too: two-stage (partial sums per row band, then add) */
	if (blocks < 2 * (long)ctx->threads && M >= 4096 && N >= 16) {
		const long bands = 4;
		const long rows_per = (M + bands - 1) / bands;
		float *part = malloc((size_t)bands * N * sizeof(float));
		if (!part) return -1;
		for (long bnd = 0; bnd < bands; bnd++) {
			const long m0 = bnd * rows_per, m1 = m0 + rows_per < M ? m0 + rows_per : M;
			if (m0 >= m1) { memset(part + bnd * N, 0, (size_t)N * sizeof(float)); continue; }
			sumrows_job Jb = { x + m0 * N, part + bnd * N, m1 - m0, N };
			parallel_for(ctx, (int)blocks, 1, sumrows_range, &Jb);
		}
		for (long n = 0; n < N; n++) {
			float s = 0.f;
			for (long bnd = 0; bnd < bands; bnd++) s += part[bnd * N + n];
			out[n] = s;
		}
		free(part);
		return 0;
	}
	parallel_for(ctx, (int)blocks, 1, sumrows_range, &J);
	return 0;
}

/* ---------------------------------------------------------------------------------------------------------
 * per-channel sum of an NCHW tensor
 * ------------------------------------------------------------------------------------------------------- */
typedef struct { const float *x; float *out; long N, C, HW; } sumnchw_job;

static void sumnchw_range(void *v, int b, int e) {
	const sumnchw_job *J = v;
	for (int c = b; c < e; c++) {
		double tot = 0.0;
		for (long n = 0; n < J->N; n++) {
			const float *p = J->x + ((long)n * J->C + c) * J->HW;
			long i = 0;
			float s = 0.f;
#if defined(__ARM_NEON)
			float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, a2 = a0, a3 = a0;
			for (; i + 16 <= J->HW; i += 16) {
				a0 = vaddq_f32(a0, vld1q_f32(p + i));
				a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
				a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
				a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
			}
			s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#endif
			for (; i < J->HW; i++) s += p[i];
			tot += s;
		}
		J->out[c] = (float)tot;
	}
}

int rk_sum_nchw(rk_ctx *ctx, const float *x, float *out, long N, long C, long HW) {
	if (N <= 0 || C <= 0 || HW <= 0) return -1;
	sumnchw_job J = { x, out, N, C, HW };
	int grain = (int)((1 << 16) / (N * HW > 0 ? N * HW : 1));
	parallel_for(ctx, (int)C, grain < 1 ? 1 : grain, sumnchw_range, &J);
	return 0;
}

/* ---------------------------------------------------------------------------------------------------------
 * max_pool2d
 * ------------------------------------------------------------------------------------------------------- */
typedef struct {
	const float *src;      /* forward: x; backward: dy */
	float *dst;            /* forward: y; backward: dx */
	uint8_t *code;         /* ky * kw + kx of the winning tap, per output element */
	long H, W, OH, OW, kh, kw, sy, sx, pt, pl, dly, dlx;
} mp_job;

static void maxpool_fwd_range(void *v, int b, int e) {
	const mp_job *J = v;
	const long H = J->H, W = J->W, OH = J->OH, OW = J->OW, kh = J->kh, kw = J->kw;
	for (int pl = b; pl < e; pl++) {
		const float *xp = J->src + (long)pl * H * W;
		float *yp = J->dst + (long)pl * OH * OW;
		uint8_t *cp = J->code + (long)pl * OH * OW;
		for (long oh = 0; oh < OH; oh++) {
			const long iy0 = oh * J->sy - J->pt;
			for (long ow = 0; ow < OW; ow++) {
				const long ix0 = ow * J->sx - J->pl;
				float best = -INFINITY;
				int bi = -1;
				for (long ky = 0; ky < kh; ky++) {
					const long iy = iy0 + ky * J->dly;
					if (iy < 0 || iy >= H) continue;
					const float *row = xp + iy * W;
					for (long kx = 0; kx < kw; kx++) {
						const long ix = ix0 + kx * J->dlx;
						if (ix < 0 || ix >= W) continue;
						const float val = row[ix];
						/* same rule as ATen: the first maximum wins, a NaN wins over everything */
						if (bi < 0 || val > best || val != val) { best = val; bi = (int)(ky * kw + kx); }
					}
				}
				yp[oh * OW + ow] = bi < 0 ? -INFINITY : best;
				cp[oh * OW + ow] = (uint8_t)(bi < 0 ? 0 : bi);
			}
		}
	}
}

static void maxpool_bwd_range(void *v, int b, int e) {
	const mp_job *J = v;
	const long H = J->H, W = J->W, OH = J->OH, OW = J->OW, kw = J->kw;
	for (int pl = b; pl < e; pl++) {
		const float *gp = J->src + (long)pl * OH * OW;
		float *dp = J->dst + (long)pl * H * W;
		const uint8_t *cp = J->code + (long)pl * OH * OW;
		memset(dp, 0, (size_t)(H * W) * sizeof(float));
		for (long oh = 0; oh < OH; oh++) {
			const long iy0 = oh * J->sy - J->pt;
			for (long ow = 0; ow < OW; ow++) {
				const int c = cp[oh * OW + ow];
				const long iy = iy0 + (c / kw) * J->dly, ix = ow * J->sx - J->pl + (c % kw) * J->dlx;
				if (iy >= 0 && iy < H && ix >= 0 && ix < W) dp[iy * W + ix] += gp[oh * OW + ow];
			}
		}
	}
}

/* backward == 0: src = x (NC, H, W) -> dst = y (NC, OH, OW) and code; else src = dy, dst = dx (overwritten) */
int rk_maxpool2d(rk_ctx *ctx, int backward, const float *src, float *dst, uint8_t *code, long NC, long H, long W,
                 long OH, long OW, long kh, long kw, long sy, long sx, long pt, long pl, long dly, long dlx) {
	if (NC <= 0 || H <= 0 || W <= 0 || OH <= 0 || OW <= 0 || kh * kw > 256 || kh <= 0 || kw <= 0) return -1;
	mp_job J = { src, dst, code, H, W, OH, OW, kh, kw, sy, sx, pt, pl, dly, dlx };
	long per = H * W + OH * OW * kh * kw;
	int grain = (int)((1 << 15) / (per > 0 ? per : 1));
	parallel_for(ctx, (int)NC, grain < 1 ? 1 : grain, backward ? maxpool_bwd_range : maxpool_fwd_range, &J);
	return 0;
}

/* ---------------------------------------------------------------------------------------------------------
 * backward-data weight: out[g*Cg + c, o, ky, kx] = w[g*Og + o, c, kh-1-ky, kw-1-kx]
 * ------------------------------------------------------------------------------------------------------- */
typedef struct { const float *w; float *out; long G, Og, Cg, kh, kw; } wflip_job;

static void wflip_range(void *v, int b, int e) {
	const wflip_job *J = v;
	const long K = J->kh * J->kw;
	for (int it = b; it < e; it++) {
		const long g = it / J->Cg, c = it % J->Cg;
		float *o = J->out + (long)it * J->Og * K;
		for (long oo = 0; oo < J->Og; oo++) {
			const float *s = J->w + ((g * J->Og + oo) * J->Cg + c) * K;
			for (long k = 0; k < K; k++) o[oo * K + k] = s[K - 1 - k];   /* reversing the flat tap index flips both axes */
		}
	}
}

int rk_wflip(rk_ctx *ctx, const float *w, float *out, long G, long Og, long Cg, long kh, long kw) {
	if (G <= 0 || Og <= 0 || Cg <= 0 || kh <= 0 || kw <= 0) return -1;
	wflip_job J = { w, out, G, Og, Cg, kh, kw };
	long per = Og * kh * kw;
	int grain = (int)((1 << 14) / (per > 0 ? per : 1));
	parallel_for(ctx, (int)(G * Cg), grain < 1 ? 1 : grain, wflip_range, &J);
	return 0;
}
