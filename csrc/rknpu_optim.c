/*
 * Fused NEON optimizer steps (included by rknpu_gemm.c): SGD (momentum, dampening, Nesterov), Adam and AdamW,
 * for fp32 and bf16 parameters. One pass per parameter instead of one per tensor op, and the whole parameter list
 * is one parallel job (cut into chunks), so a model with hundreds of small tensors doesn't wake the thread pool
 * hundreds of times. The update formulas and their order are torch.optim's single-tensor ones; bf16 tensors are
 * computed in fp32 and rounded once per stored value.
 */

enum { OPT_SGD = 0, OPT_ADAM = 1, OPT_ADAMW = 2 };
#define OPT_CHUNK 16384

typedef struct {
	int kind, nesterov, maximize;
	void *const *p;
	const void *const *g;
	void *const *s1;                  /* SGD: momentum buffer (NULL: no momentum); Adam: exp_avg */
	void *const *s2;                  /* Adam: exp_avg_sq */
	const long *n;
	const uint8_t *bf;                /* per tensor: bf16 */
	const uint8_t *first;             /* SGD: the momentum buffer is new (buf = grad) */
	const float *step_size, *bc2_sqrt;/* Adam: lr / bias_correction1 and sqrt(bias_correction2), per tensor */
	float lr, momentum, dampening, wd, c1, b2, c2, eps;
	long *chunk_start;                /* first chunk index of each tensor, then the total */
	int ntensors;
} opt_job;

static inline __attribute__((always_inline)) void opt_sgd_chunk(const opt_job *J, int t, long i0, long i1, int bf,
                                                               int mom, int wd, int first) {
	void *p = J->p[t], *buf = mom ? J->s1[t] : NULL;
	const void *g = J->g[t];
	const float sign = J->maximize ? -1.f : 1.f, lr = J->lr, mu = J->momentum, damp = 1.f - J->dampening;
	long i = i0;
	for (; i + 4 <= i1; i += 4) {
		float32x4_t pv = ld4(p, i, bf), d = vmulq_n_f32(ld4(g, i, bf), sign);
		if (wd) d = vfmaq_n_f32(d, pv, J->wd);
		if (mom) {
			float32x4_t b = first ? d : vfmaq_n_f32(vmulq_n_f32(ld4(buf, i, bf), mu), d, damp);
			st4(buf, i, b, bf);
			if (bf) b = ld4(buf, i, bf);
			d = J->nesterov ? vfmaq_n_f32(d, b, mu) : b;
		}
		st4(p, i, vfmsq_n_f32(pv, d, lr), bf);
	}
	for (; i < i1; i++) {
		float pv = ldf(p, i, bf), d = ldf(g, i, bf) * sign;
		if (wd) d += J->wd * pv;
		if (mom) {
			float b = first ? d : ldf(buf, i, bf) * mu + damp * d;
			stf(buf, i, b, bf);
			if (bf) b = ldf(buf, i, bf);
			d = J->nesterov ? d + mu * b : b;
		}
		stf(p, i, pv - lr * d, bf);
	}
}

static inline __attribute__((always_inline)) void opt_adam_chunk(const opt_job *J, int t, long i0, long i1, int bf,
                                                                int wd, int decoupled) {
	void *p = J->p[t], *m = J->s1[t], *v = J->s2[t];
	const void *g = J->g[t];
	const float sign = J->maximize ? -1.f : 1.f;
	const float c1 = J->c1, b2 = J->b2, c2 = J->c2, eps = J->eps;
	const float step = J->step_size[t], isq = 1.f / J->bc2_sqrt[t], shrink = 1.f - J->lr * J->wd;
	long i = i0;
	for (; i + 4 <= i1; i += 4) {
		float32x4_t pv = ld4(p, i, bf), d = vmulq_n_f32(ld4(g, i, bf), sign);
		if (wd) {
			if (decoupled) pv = vmulq_n_f32(pv, shrink);
			else d = vfmaq_n_f32(d, pv, J->wd);
		}
		float32x4_t mv = ld4(m, i, bf);
		mv = vfmaq_n_f32(mv, vsubq_f32(d, mv), c1);
		float32x4_t vv = vfmaq_n_f32(vmulq_n_f32(ld4(v, i, bf), b2), vmulq_f32(d, d), c2);
		st4(m, i, mv, bf);
		st4(v, i, vv, bf);
		if (bf) { mv = ld4(m, i, bf); vv = ld4(v, i, bf); }
		float32x4_t den = vfmaq_n_f32(vdupq_n_f32(eps), vsqrtq_f32(vv), isq);
		st4(p, i, vfmsq_n_f32(pv, vdivq_f32(mv, den), step), bf);
	}
	for (; i < i1; i++) {
		float pv = ldf(p, i, bf), d = ldf(g, i, bf) * sign;
		if (wd) {
			if (decoupled) pv *= shrink;
			else d += J->wd * pv;
		}
		float mv = ldf(m, i, bf);
		mv += c1 * (d - mv);
		float vv = ldf(v, i, bf) * b2 + c2 * d * d;
		stf(m, i, mv, bf);
		stf(v, i, vv, bf);
		if (bf) { mv = ldf(m, i, bf); vv = ldf(v, i, bf); }
		stf(p, i, pv - step * (mv / (sqrtf(vv) * isq + eps)), bf);
	}
}

static void opt_range(void *arg, int b, int e) {
	const opt_job *J = arg;
	int t = 0, hi = J->ntensors - 1;
	while (t < hi) {                          /* last tensor whose first chunk is <= b */
		int mid = (t + hi + 1) / 2;
		if (J->chunk_start[mid] <= b) t = mid;
		else hi = mid - 1;
	}
	for (int c = b; c < e; c++) {
		while (c >= J->chunk_start[t + 1]) t++;
		const long i0 = (long)(c - J->chunk_start[t]) * OPT_CHUNK;
		const long i1 = i0 + OPT_CHUNK < J->n[t] ? i0 + OPT_CHUNK : J->n[t];
		const int bf = J->bf[t], wd = J->wd != 0.f;
		/* each branch passes constants, so the compiler specializes the inner loop */
		if (J->kind == OPT_SGD) {
			const int mom = J->s1 && J->s1[t], first = mom && J->first[t];
			if (!bf && mom && !wd && !first) opt_sgd_chunk(J, t, i0, i1, 0, 1, 0, 0);
			else if (!bf && mom && wd && !first) opt_sgd_chunk(J, t, i0, i1, 0, 1, 1, 0);
			else if (!bf && !mom && !wd) opt_sgd_chunk(J, t, i0, i1, 0, 0, 0, 0);
			else opt_sgd_chunk(J, t, i0, i1, bf, mom, wd, first);
		} else {
			const int dec = J->kind == OPT_ADAMW;
			if (!bf && !wd) opt_adam_chunk(J, t, i0, i1, 0, 0, 0);
			else if (!bf && dec) opt_adam_chunk(J, t, i0, i1, 0, 1, 1);
			else opt_adam_chunk(J, t, i0, i1, bf, wd, dec);
		}
	}
}

/* hp = { lr, momentum, dampening, weight_decay, beta1, beta2, eps } */
int rk_optim_step(rk_ctx *ctx, int kind, int ntensors, void *const *p, const void *const *g, void *const *s1,
                  void *const *s2, const long *n, const uint8_t *bf16, const uint8_t *first, const float *step_size,
                  const float *bc2_sqrt, const double *hp, int nesterov, int maximize) {
	if (ntensors <= 0) return 0;
	long *start = malloc((size_t)(ntensors + 1) * sizeof(long));
	if (!start) { set_err(ctx, "out of memory"); return -1; }
	long total = 0;
	for (int t = 0; t < ntensors; t++) { start[t] = total; total += (n[t] + OPT_CHUNK - 1) / OPT_CHUNK; }
	start[ntensors] = total;
	opt_job J = { .kind = kind, .nesterov = nesterov, .maximize = maximize, .p = p, .g = g, .s1 = s1, .s2 = s2,
	              .n = n, .bf = bf16, .first = first, .step_size = step_size, .bc2_sqrt = bc2_sqrt,
	              .lr = (float)hp[0], .momentum = (float)hp[1], .dampening = (float)hp[2], .wd = (float)hp[3],
	              /* 1 - beta computed in double: 1.f - 0.999f is off by 2e-5 */
	              .c1 = (float)(1.0 - hp[4]), .b2 = (float)hp[5], .c2 = (float)(1.0 - hp[5]), .eps = (float)hp[6],
	              .chunk_start = start, .ntensors = ntensors };
	parallel_for(ctx, (int)total, 1, opt_range, &J);
	free(start);
	return 0;
}
