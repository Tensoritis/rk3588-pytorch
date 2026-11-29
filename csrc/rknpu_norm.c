/*
 * CPU kernels for the normalizations and softmax-family ops around the NPU matmuls: LayerNorm, GroupNorm (and
 * InstanceNorm), softmax / log-softmax, cross-entropy and the attention softmax, forward and backward, fp32 or
 * bf16 (included by rknpu_gemm.c, after rknpu_eltwise.c whose NEON helpers it uses). All math is fp32; row sums
 * are accumulated in double per 4096-element chunk, so long rows (a 150k-entry vocabulary, a large GroupNorm
 * group) don't lose precision.
 */

#define NK_CHUNK 4096

static inline double nk_sum(const void *p, long i0, long n, int bf) {
	double total = 0;
	for (long c = 0; c < n; c += NK_CHUNK) {
		const long e = c + NK_CHUNK < n ? c + NK_CHUNK : n;
		float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
		long i = c;
		for (; i + 8 <= e; i += 8) {
			a0 = vaddq_f32(a0, ld4(p, i0 + i, bf));
			a1 = vaddq_f32(a1, ld4(p, i0 + i + 4, bf));
		}
		float s = vaddvq_f32(vaddq_f32(a0, a1));
		for (; i < e; i++) s += ldf(p, i0 + i, bf);
		total += s;
	}
	return total;
}
/* sum of (x - m)^2 */
static inline double nk_sqdev(const void *p, long i0, long n, int bf, float m) {
	double total = 0;
	const float32x4_t mv = vdupq_n_f32(m);
	for (long c = 0; c < n; c += NK_CHUNK) {
		const long e = c + NK_CHUNK < n ? c + NK_CHUNK : n;
		float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
		long i = c;
		for (; i + 8 <= e; i += 8) {
			float32x4_t u = vsubq_f32(ld4(p, i0 + i, bf), mv), w = vsubq_f32(ld4(p, i0 + i + 4, bf), mv);
			a0 = vfmaq_f32(a0, u, u);
			a1 = vfmaq_f32(a1, w, w);
		}
		float s = vaddvq_f32(vaddq_f32(a0, a1));
		for (; i < e; i++) { float d = ldf(p, i0 + i, bf) - m; s += d * d; }
		total += s;
	}
	return total;
}

/* ------------------------------------------------------------------------------------
 * LayerNorm / GroupNorm. A "unit" (normalized over its own mean and variance) is nseg segments of seg elements.
 *   LayerNorm: one segment, per-element weight and bias (elem = 1), D = the normalized shape.
 *   GroupNorm: nseg = C / G channels of seg = H*W..., one weight and bias per channel, G units per sample.
 * ---------------------------------------------------------------------------------- */
typedef struct {
	int backward, bf16, elem, groups;
	const void *x, *dy;
	const float *gamma, *beta;        /* fp32, may be NULL */
	void *y;                          /* forward: output; backward: dx */
	float *mean, *rstd;               /* per unit: forward writes, backward reads */
	float *part;                      /* backward: [blocks][2][nparam] partial dgamma, dbeta (NULL = not wanted) */
	long units, nseg, seg, nparam, per_block;
	float eps;
} nk_norm_job;

static void nk_norm_unit(nk_norm_job *J, long u, float *dg, float *db) {
	const long D = J->nseg * J->seg, base = u * D;
	const long p0 = J->elem ? 0 : (u % J->groups) * J->nseg;
	const int bf = J->bf16;
	if (!J->backward) {
		const float m = (float)(nk_sum(J->x, base, D, bf) / D);
		const float r = 1.f / sqrtf((float)(nk_sqdev(J->x, base, D, bf, m) / D) + J->eps);
		J->mean[u] = m;
		J->rstd[u] = r;
		for (long s = 0; s < J->nseg; s++) {
			const long off = s * J->seg;
			long i = 0;
			if (J->elem) {
				const float32x4_t mv = vdupq_n_f32(m);
				for (; i + 4 <= J->seg; i += 4) {
					float32x4_t v = vmulq_n_f32(vsubq_f32(ld4(J->x, base + off + i, bf), mv), r);
					if (J->gamma) v = vmulq_f32(v, vld1q_f32(J->gamma + off + i));
					if (J->beta) v = vaddq_f32(v, vld1q_f32(J->beta + off + i));
					st4(J->y, base + off + i, v, bf);
				}
				for (; i < J->seg; i++) {
					float v = (ldf(J->x, base + off + i, bf) - m) * r;
					if (J->gamma) v *= J->gamma[off + i];
					if (J->beta) v += J->beta[off + i];
					stf(J->y, base + off + i, v, bf);
				}
			} else {
				const float g = J->gamma ? J->gamma[p0 + s] : 1.f, b = J->beta ? J->beta[p0 + s] : 0.f;
				const float a = r * g;
				const float32x4_t mv = vdupq_n_f32(m);
				for (; i + 4 <= J->seg; i += 4) {
					/* (x - m) first: x * a + c would cancel badly when |m| >> std */
					float32x4_t v = vmulq_n_f32(vsubq_f32(ld4(J->x, base + off + i, bf), mv), a);
					st4(J->y, base + off + i, vaddq_f32(v, vdupq_n_f32(b)), bf);
				}
				for (; i < J->seg; i++) stf(J->y, base + off + i, (ldf(J->x, base + off + i, bf) - m) * a + b, bf);
			}
		}
		return;
	}
	/* backward: with xh = (x - m) * r and gy = dy * gamma,
	 * dx = r * (gy - mean(gy) - xh * mean(gy * xh)),  dgamma += dy * xh,  dbeta += dy */
	const float m = J->mean[u], r = J->rstd[u];
	const float32x4_t mv = vdupq_n_f32(m);
	double s1 = 0, s2 = 0;
	for (long s = 0; s < J->nseg; s++) {
		const long off = s * J->seg;
		const float gs = (!J->elem && J->gamma) ? J->gamma[p0 + s] : 1.f;
		for (long c = 0; c < J->seg; c += NK_CHUNK) {
			const long e = c + NK_CHUNK < J->seg ? c + NK_CHUNK : J->seg;
			float32x4_t a1 = vdupq_n_f32(0.f), a2 = vdupq_n_f32(0.f);
			long i = c;
			for (; i + 4 <= e; i += 4) {
				float32x4_t gy = vmulq_n_f32(ld4(J->dy, base + off + i, bf), gs);
				if (J->elem && J->gamma) gy = vmulq_f32(gy, vld1q_f32(J->gamma + off + i));
				float32x4_t xh = vmulq_n_f32(vsubq_f32(ld4(J->x, base + off + i, bf), mv), r);
				a1 = vaddq_f32(a1, gy);
				a2 = vfmaq_f32(a2, gy, xh);
			}
			float t1 = vaddvq_f32(a1), t2 = vaddvq_f32(a2);
			for (; i < e; i++) {
				float gy = ldf(J->dy, base + off + i, bf) * gs * ((J->elem && J->gamma) ? J->gamma[off + i] : 1.f);
				t1 += gy;
				t2 += gy * (ldf(J->x, base + off + i, bf) - m) * r;
			}
			s1 += t1;
			s2 += t2;
		}
	}
	const float c1 = (float)(s1 / D), c2 = (float)(s2 / D);
	for (long s = 0; s < J->nseg; s++) {
		const long off = s * J->seg;
		const float gs = (!J->elem && J->gamma) ? J->gamma[p0 + s] : 1.f;
		long i = 0;
		float32x4_t sg = vdupq_n_f32(0.f), sb = vdupq_n_f32(0.f);
		for (; i + 4 <= J->seg; i += 4) {
			float32x4_t d = ld4(J->dy, base + off + i, bf);
			float32x4_t gy = vmulq_n_f32(d, gs);
			if (J->elem && J->gamma) gy = vmulq_f32(gy, vld1q_f32(J->gamma + off + i));
			float32x4_t xh = vmulq_n_f32(vsubq_f32(ld4(J->x, base + off + i, bf), mv), r);
			if (dg) {
				if (J->elem) {
					vst1q_f32(dg + off + i, vfmaq_f32(vld1q_f32(dg + off + i), d, xh));
					vst1q_f32(db + off + i, vaddq_f32(vld1q_f32(db + off + i), d));
				} else {
					sg = vfmaq_f32(sg, d, xh);
					sb = vaddq_f32(sb, d);
				}
			}
			float32x4_t dx = vsubq_f32(vsubq_f32(gy, vdupq_n_f32(c1)), vmulq_n_f32(xh, c2));
			st4(J->y, base + off + i, vmulq_n_f32(dx, r), bf);
		}
		float tg = vaddvq_f32(sg), tb = vaddvq_f32(sb);
		for (; i < J->seg; i++) {
			const float d = ldf(J->dy, base + off + i, bf);
			const float gy = d * gs * ((J->elem && J->gamma) ? J->gamma[off + i] : 1.f);
			const float xh = (ldf(J->x, base + off + i, bf) - m) * r;
			if (dg) {
				if (J->elem) { dg[off + i] += d * xh; db[off + i] += d; }
				else { tg += d * xh; tb += d; }
			}
			stf(J->y, base + off + i, r * (gy - c1 - xh * c2), bf);
		}
		if (dg && !J->elem) { dg[p0 + s] += tg; db[p0 + s] += tb; }
	}
}

static void nk_norm_range(void *v, int b, int e) {
	nk_norm_job *J = v;
	for (int it = b; it < e; it++) {
		const long u0 = it * J->per_block, u1 = u0 + J->per_block < J->units ? u0 + J->per_block : J->units;
		float *dg = J->part ? J->part + (size_t)it * 2 * J->nparam : NULL;
		float *db = dg ? dg + J->nparam : NULL;
		if (dg) memset(dg, 0, (size_t)J->nparam * 8);
		for (long u = u0; u < u1; u++) nk_norm_unit(J, u, dg, db);
	}
}

typedef struct { const float *part; float *out; long n; int blocks, stride, off; } nk_sum_job;
static void nk_part_range(void *v, int b, int e) {
	nk_sum_job *S = v;
	for (int it = b; it < e; it++) {
		long i0 = (long)it * 1024, i1 = i0 + 1024 < S->n ? i0 + 1024 : S->n;
		for (long i = i0; i < i1; i++) {
			double s = 0;
			for (int k = 0; k < S->blocks; k++) s += S->part[(size_t)k * S->stride + S->off + i];
			S->out[i] = (float)s;
		}
	}
}

int rk_norm(rk_ctx *ctx, int backward, int bf16, const void *x, const void *dy, const float *gamma, const float *beta,
            void *y, float *mean, float *rstd, float *dgamma, float *dbeta,
            long units, long nseg, long seg, int elem, int groups, float eps) {
	if (units <= 0 || nseg <= 0 || seg <= 0) return 0;
	const long D = nseg * seg;
	nk_norm_job J = { .backward = backward, .bf16 = bf16, .elem = elem, .groups = groups > 0 ? groups : 1,
	                  .x = x, .dy = dy, .gamma = gamma, .beta = beta, .y = y, .mean = mean, .rstd = rstd,
	                  .units = units, .nseg = nseg, .seg = seg, .eps = eps };
	J.nparam = elem ? D : nseg * J.groups;
	/* enough blocks to balance the threads, few enough that the partial gradients stay small */
	long per = 16384 / D;
	if (per < 1) per = 1;
	if (units / per > 48) per = (units + 47) / 48;
	J.per_block = per;
	const int blocks = (int)((units + per - 1) / per);
	if (backward && (dgamma || dbeta)) {
		J.part = malloc((size_t)blocks * 2 * J.nparam * sizeof(float));
		if (!J.part) { set_err(ctx, "out of memory"); return -1; }
	}
	parallel_for(ctx, blocks, 1, nk_norm_range, &J);
	if (J.part) {
		for (int k = 0; k < 2; k++) {
			float *out = k ? dbeta : dgamma;
			if (!out) continue;
			nk_sum_job S = { J.part, out, J.nparam, blocks, (int)(2 * J.nparam), (int)(k * J.nparam) };
			parallel_for(ctx, (int)((J.nparam + 1023) / 1024), 1, nk_part_range, &S);
		}
		free(J.part);
	}
	return 0;
}

/* ------------------------------------------------------------------------------------
 * Softmax family over the last dim
 * ---------------------------------------------------------------------------------- */
/* exp() that returns exactly 0 below the float range (so -inf logits get probability 0, as in PyTorch) */
static inline float32x4_t nk_exp(float32x4_t v) {
	const uint32x4_t tiny = vcltq_f32(v, vdupq_n_f32(-87.3365447505531f));
	return vbslq_f32(tiny, vdupq_n_f32(0.f), exp_ps(v));
}
static inline float nk_exp1(float v) { return v < -87.3365447505531f ? 0.f : expf(v); }

/* NaN-propagating maximum of p[i0 .. i0+n) (+ add[i] if given) */
static inline float nk_max(const void *p, long i0, long n, int bf) {
	float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0;
	long i = 0;
	for (; i + 8 <= n; i += 8) {
		m0 = vmaxq_f32(m0, ld4(p, i0 + i, bf));
		m1 = vmaxq_f32(m1, ld4(p, i0 + i + 4, bf));
	}
	float m = vmaxvq_f32(vmaxq_f32(m0, m1));
	for (; i < n; i++) { float v = ldf(p, i0 + i, bf); m = (v > m || v != v) ? v : m; }
	return m;
}
/* sum of exp(x - m) */
static inline double nk_sumexp(const void *p, long i0, long n, int bf, float m) {
	double total = 0;
	const float32x4_t mv = vdupq_n_f32(m);
	for (long c = 0; c < n; c += NK_CHUNK) {
		const long e = c + NK_CHUNK < n ? c + NK_CHUNK : n;
		float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
		long i = c;
		for (; i + 8 <= e; i += 8) {
			a0 = vaddq_f32(a0, nk_exp(vsubq_f32(ld4(p, i0 + i, bf), mv)));
			a1 = vaddq_f32(a1, nk_exp(vsubq_f32(ld4(p, i0 + i + 4, bf), mv)));
		}
		float s = vaddvq_f32(vaddq_f32(a0, a1));
		for (; i < e; i++) s += nk_exp1(ldf(p, i0 + i, bf) - m);
		total += s;
	}
	return total;
}

enum { NK_SOFTMAX = 0, NK_LOG_SOFTMAX = 1, NK_SOFTMAX_BWD = 2, NK_LOG_SOFTMAX_BWD = 3, NK_CE = 4, NK_CE_BWD = 5 };

typedef struct {
	int op, bf16;
	const void *x;                    /* softmax: input; *_BWD: the forward OUTPUT; CE: logits */
	const void *dy;
	void *y;
	const int64_t *target;
	const float *scale;               /* CE_BWD: per-row d(loss)/d(row loss) */
	float *loss, *lse;                /* CE: per-row loss and logsumexp */
	long rows, D, ignore;
	float smooth;
	int bad_target;
} nk_soft_job;

static void nk_soft_row(nk_soft_job *J, long r) {
	const long D = J->D, base = r * D;
	const int bf = J->bf16;
	long i = 0;
	switch (J->op) {
	case NK_SOFTMAX: case NK_LOG_SOFTMAX: {
		const float m = nk_max(J->x, base, D, bf);
		const double s = nk_sumexp(J->x, base, D, bf, m);
		if (J->op == NK_SOFTMAX) {
			const float inv = (float)(1.0 / s);
			const float32x4_t mv = vdupq_n_f32(m);
			for (; i + 4 <= D; i += 4) st4(J->y, base + i, vmulq_n_f32(nk_exp(vsubq_f32(ld4(J->x, base + i, bf), mv)), inv), bf);
			for (; i < D; i++) stf(J->y, base + i, nk_exp1(ldf(J->x, base + i, bf) - m) * inv, bf);
		} else {
			const float lse = m + (float)log(s);
			const float32x4_t lv = vdupq_n_f32(lse);
			for (; i + 4 <= D; i += 4) st4(J->y, base + i, vsubq_f32(ld4(J->x, base + i, bf), lv), bf);
			for (; i < D; i++) stf(J->y, base + i, ldf(J->x, base + i, bf) - lse, bf);
		}
		break;
	}
	case NK_SOFTMAX_BWD: {       /* dx = p * (dy - sum(dy * p)) */
		double dot = 0;
		for (long c = 0; c < D; c += NK_CHUNK) {
			const long e = c + NK_CHUNK < D ? c + NK_CHUNK : D;
			float32x4_t a = vdupq_n_f32(0.f);
			for (i = c; i + 4 <= e; i += 4) a = vfmaq_f32(a, ld4(J->dy, base + i, bf), ld4(J->x, base + i, bf));
			float s = vaddvq_f32(a);
			for (; i < e; i++) s += ldf(J->dy, base + i, bf) * ldf(J->x, base + i, bf);
			dot += s;
		}
		const float d = (float)dot;
		for (i = 0; i + 4 <= D; i += 4)
			st4(J->y, base + i, vmulq_f32(ld4(J->x, base + i, bf), vsubq_f32(ld4(J->dy, base + i, bf), vdupq_n_f32(d))), bf);
		for (; i < D; i++) stf(J->y, base + i, ldf(J->x, base + i, bf) * (ldf(J->dy, base + i, bf) - d), bf);
		break;
	}
	case NK_LOG_SOFTMAX_BWD: {   /* dx = dy - exp(logp) * sum(dy) */
		const float s = (float)nk_sum(J->dy, base, D, bf);
		for (; i + 4 <= D; i += 4)
			st4(J->y, base + i, vfmsq_n_f32(ld4(J->dy, base + i, bf), nk_exp(ld4(J->x, base + i, bf)), s), bf);
		for (; i < D; i++) stf(J->y, base + i, ldf(J->dy, base + i, bf) - nk_exp1(ldf(J->x, base + i, bf)) * s, bf);
		break;
	}
	case NK_CE: {
		const int64_t t = J->target[r];
		if (t == J->ignore) { J->loss[r] = 0.f; J->lse[r] = 0.f; break; }
		if (t < 0 || t >= D) { J->bad_target = 1; J->loss[r] = 0.f; J->lse[r] = 0.f; break; }
		const float m = nk_max(J->x, base, D, bf);
		const float lse = m + (float)log(nk_sumexp(J->x, base, D, bf, m));
		J->lse[r] = lse;
		float l = lse - ldf(J->x, base + t, bf);
		if (J->smooth != 0.f) l = (1.f - J->smooth) * l + J->smooth * (lse - (float)(nk_sum(J->x, base, D, bf) / D));
		J->loss[r] = l;
		break;
	}
	case NK_CE_BWD: {            /* dlogits = s * (p - (1 - eps) onehot - eps / D) */
		const int64_t t = J->target[r];
		const float s = J->scale[r];
		if (t == J->ignore || t < 0 || t >= D) {
			memset((char *)J->y + base * (bf ? 2 : 4), 0, (size_t)D * (bf ? 2 : 4));
			break;
		}
		const float lse = J->lse[r], u = J->smooth / (float)D;
		const float32x4_t lv = vdupq_n_f32(lse), uv = vdupq_n_f32(u);
		for (; i + 4 <= D; i += 4)
			st4(J->y, base + i, vmulq_n_f32(vsubq_f32(nk_exp(vsubq_f32(ld4(J->x, base + i, bf), lv)), uv), s), bf);
		for (; i < D; i++) stf(J->y, base + i, (nk_exp1(ldf(J->x, base + i, bf) - lse) - u) * s, bf);
		const float pt = nk_exp1(ldf(J->x, base + t, bf) - lse);
		stf(J->y, base + t, s * (pt - (1.f - J->smooth) - u), bf);
		break;
	}
	}
}
static void nk_soft_range(void *v, int b, int e) {
	nk_soft_job *J = v;
	for (int r = b; r < e; r++) nk_soft_row(J, r);
}

/* op = NK_*; see nk_soft_job for the operands. Returns 1 if a cross-entropy target is out of range. */
int rk_softmax_op(rk_ctx *ctx, int op, int bf16, const void *x, const void *dy, void *y, const int64_t *target,
                  const float *scale, float *loss, float *lse, long rows, long D, long ignore, float smooth) {
	if (rows <= 0 || D <= 0) return 0;
	nk_soft_job J = { .op = op, .bf16 = bf16, .x = x, .dy = dy, .y = y, .target = target, .scale = scale,
	                  .loss = loss, .lse = lse, .rows = rows, .D = D, .ignore = ignore, .smooth = smooth };
	long grain = 8192 / D;
	parallel_for(ctx, (int)rows, grain < 1 ? 1 : (int)grain, nk_soft_range, &J);
	return J.bad_target;
}

/* ------------------------------------------------------------------------------------
 * Attention softmax: P = softmax(scale * S + mask) over the last dim of S [B][L][Sn] (the fp32 NPU output of
 * Q K^T), with the causal mask applied by shortening each row (no mask tensor) and an optional additive fp32 or
 * keep-where-nonzero bool mask given with batch and row strides (0 = broadcast). Backward:
 * dS = scale * P * (dP - sum(dP * P)).
 * ---------------------------------------------------------------------------------- */
typedef struct {
	int backward, bf16, causal, mask_kind;      /* mask_kind: 0 none, 1 additive fp32, 2 bool */
	const float *s;
	const void *p, *dp;
	const void *mask;
	long msb, msl;
	void *out;
	float *ds;
	long L, Sn;
	float scale;
} nk_attn_job;

static void nk_attn_range(void *v, int b0, int e0) {
	nk_attn_job *J = v;
	const long Sn = J->Sn;
	const int bf = J->bf16;
	float *tmp = J->backward ? NULL : malloc((size_t)Sn * sizeof(float));
	for (int it = b0; it < e0; it++) {
		const long bi = it / J->L, l = it % J->L, base = (long)it * Sn;
		if (J->backward) {
			double dot = 0;
			for (long c = 0; c < Sn; c += NK_CHUNK) {
				const long e = c + NK_CHUNK < Sn ? c + NK_CHUNK : Sn;
				float32x4_t a = vdupq_n_f32(0.f);
				long i = c;
				for (; i + 4 <= e; i += 4) a = vfmaq_f32(a, ld4(J->dp, base + i, bf), ld4(J->p, base + i, bf));
				float s = vaddvq_f32(a);
				for (; i < e; i++) s += ldf(J->dp, base + i, bf) * ldf(J->p, base + i, bf);
				dot += s;
			}
			const float d = (float)dot;
			long i = 0;
			for (; i + 4 <= Sn; i += 4)
				vst1q_f32(J->ds + base + i, vmulq_n_f32(vmulq_f32(ld4(J->p, base + i, bf),
				          vsubq_f32(ld4(J->dp, base + i, bf), vdupq_n_f32(d))), J->scale));
			for (; i < Sn; i++) J->ds[base + i] = J->scale * ldf(J->p, base + i, bf) * (ldf(J->dp, base + i, bf) - d);
			continue;
		}
		/* positions this row may attend to: all, or 0 .. l for a causal mask */
		const long n = J->causal && l + 1 < Sn ? l + 1 : Sn;
		const float *s = J->s + base;
		long i = 0;
		for (; i + 4 <= n; i += 4) vst1q_f32(tmp + i, vmulq_n_f32(vld1q_f32(s + i), J->scale));
		for (; i < n; i++) tmp[i] = s[i] * J->scale;
		if (J->mask_kind == 1) {
			const float *m = (const float *)J->mask + bi * J->msb + l * J->msl;
			for (i = 0; i + 4 <= n; i += 4) vst1q_f32(tmp + i, vaddq_f32(vld1q_f32(tmp + i), vld1q_f32(m + i)));
			for (; i < n; i++) tmp[i] += m[i];
		} else if (J->mask_kind == 2) {
			const uint8_t *m = (const uint8_t *)J->mask + bi * J->msb + l * J->msl;
			for (i = 0; i < n; i++) if (!m[i]) tmp[i] = -INFINITY;
		}
		const float mx = nk_max(tmp, 0, n, 0);
		/* a fully masked row is NaN, as in torch.softmax */
		const float inv = (float)(1.0 / nk_sumexp(tmp, 0, n, 0, mx));
		const float32x4_t mv = vdupq_n_f32(mx);
		for (i = 0; i + 4 <= n; i += 4)
			st4(J->out, base + i, vmulq_n_f32(nk_exp(vsubq_f32(vld1q_f32(tmp + i), mv)), inv), bf);
		for (; i < n; i++) stf(J->out, base + i, nk_exp1(tmp[i] - mx) * inv, bf);
		if (n < Sn) memset((char *)J->out + (base + n) * (bf ? 2 : 4), 0, (size_t)(Sn - n) * (bf ? 2 : 4));
	}
	free(tmp);
}

int rk_attention_softmax(rk_ctx *ctx, int backward, int bf16, const float *s, const void *p, const void *dp,
                         const void *mask, int mask_kind, long mask_stride_b, long mask_stride_l, void *out,
                         float *ds, long B, long L, long Sn, float scale, int causal) {
	if (B <= 0 || L <= 0 || Sn <= 0) return 0;
	nk_attn_job J = { .backward = backward, .bf16 = bf16, .causal = causal, .mask_kind = mask_kind, .s = s, .p = p,
	                  .dp = dp, .mask = mask, .msb = mask_stride_b, .msl = mask_stride_l, .out = out, .ds = ds,
	                  .L = L, .Sn = Sn, .scale = scale };
	long grain = 4096 / Sn;
	parallel_for(ctx, (int)(B * L), grain < 1 ? 1 : (int)grain, nk_attn_range, &J);
	return 0;
}
