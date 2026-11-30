/*
 * Threaded im2col / col2im for the convolutions that run as unfold + one NPU GEMM (feature maps the native
 * convolution can't take, dilation with odd strides, ...) and for the weight gradient. PyTorch's unfold writes
 * the (N, C*kh*kw, L) matrix and the caller then transposes it into the (N*L, C*kh*kw) layout the GEMM wants,
 * two full passes over a matrix that is often tens of MB; aten::im2col was 14-40% of a ResNet / U-Net /
 * dilated-TCN training step here. This file is included by rknpu_gemm.c (it uses its thread pool).
 *
 * rk_im2col_nlc: x (N, C, H, W) fp32 -> out (N*OH*OW, C*kh*kw), row = (n, oh, ow), column = (c, ky, kx), i.e.
 *   F.unfold's channel order. Zero padding. One pass, parallel over output rows (n, oh), contiguous writes.
 * rk_col2im_nlc: the adjoint. cols (N*OH*OW, C*kh*kw) -> dx (N, C, H, W) (overwritten): taps that land on the
 *   same pixel are summed. Parallel over (n, block of 8 channels), so no two threads write the same element.
 */
#include <string.h>

typedef struct {
	const float *src;
	float *dst;
	long N, C, H, W, kh, kw, sy, sx, pt, pl, dy, dx, OH, OW;
} i2c_job;

static void i2c_fwd_range(void *v, int b, int e) {
	const i2c_job *J = v;
	const long C = J->C, H = J->H, W = J->W, kh = J->kh, kw = J->kw, CK = C * kh * kw;
	for (int it = b; it < e; it++) {
		const long n = it / J->OH, oh = it % J->OH;
		for (long ow = 0; ow < J->OW; ow++) {
			float *d = J->dst + ((n * J->OH + oh) * J->OW + ow) * CK;
			const long ix0 = ow * J->sx - J->pl;
			for (long c = 0; c < C; c++) {
				const float *xc = J->src + (n * C + c) * H * W;
				for (long ky = 0; ky < kh; ky++, d += kw) {
					const long iy = oh * J->sy - J->pt + ky * J->dy;
					if (iy < 0 || iy >= H) { memset(d, 0, (size_t)kw * sizeof(float)); continue; }
					const float *xr = xc + iy * W;
					if (J->dx == 1) {
						long lo = ix0 < 0 ? -ix0 : 0, hi = W - ix0 < kw ? W - ix0 : kw;
						if (hi <= lo) { memset(d, 0, (size_t)kw * sizeof(float)); continue; }
						if (lo) memset(d, 0, (size_t)lo * sizeof(float));
						if (kw == 3 && lo == 0 && hi == 3) { d[0] = xr[ix0]; d[1] = xr[ix0 + 1]; d[2] = xr[ix0 + 2]; }
						else memcpy(d + lo, xr + ix0 + lo, (size_t)(hi - lo) * sizeof(float));
						if (hi < kw) memset(d + hi, 0, (size_t)(kw - hi) * sizeof(float));
					} else {
						for (long kx = 0; kx < kw; kx++) {
							const long ix = ix0 + kx * J->dx;
							d[kx] = (ix >= 0 && ix < W) ? xr[ix] : 0.f;
						}
					}
				}
			}
		}
	}
}

#define I2C_CB 8     /* channels per col2im work item */

static void i2c_bwd_range(void *v, int b, int e) {
	const i2c_job *J = v;
	const long C = J->C, H = J->H, W = J->W, kh = J->kh, kw = J->kw, CK = C * kh * kw;
	const long ncb = (C + I2C_CB - 1) / I2C_CB;
	for (int it = b; it < e; it++) {
		const long n = it / ncb, c0 = (it % ncb) * I2C_CB;
		const long cb = C - c0 < I2C_CB ? C - c0 : I2C_CB;
		float *plane = J->dst + (n * C + c0) * H * W;
		memset(plane, 0, (size_t)(cb * H * W) * sizeof(float));
		for (long oh = 0; oh < J->OH; oh++)
			for (long ow = 0; ow < J->OW; ow++) {
				const float *s = J->src + ((n * J->OH + oh) * J->OW + ow) * CK + c0 * kh * kw;
				const long ix0 = ow * J->sx - J->pl;
				for (long cc = 0; cc < cb; cc++) {
					float *pc = plane + cc * H * W;
					for (long ky = 0; ky < kh; ky++, s += kw) {
						const long iy = oh * J->sy - J->pt + ky * J->dy;
						if (iy < 0 || iy >= H) continue;
						float *pr = pc + iy * W;
						for (long kx = 0; kx < kw; kx++) {
							const long ix = ix0 + kx * J->dx;
							if (ix >= 0 && ix < W) pr[ix] += s[kx];
						}
					}
				}
			}
	}
}

/* backward == 0: src = x, dst = cols; else src = cols, dst = dx */
int rk_im2col(rk_ctx *ctx, int backward, const float *src, float *dst, long N, long C, long H, long W, long kh,
              long kw, long sy, long sx, long pt, long pl, long dy, long dx, long OH, long OW) {
	if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || OH <= 0 || OW <= 0 || kh <= 0 || kw <= 0) return -1;
	i2c_job J = { .src = src, .dst = dst, .N = N, .C = C, .H = H, .W = W, .kh = kh, .kw = kw, .sy = sy, .sx = sx,
	              .pt = pt, .pl = pl, .dy = dy, .dx = dx, .OH = OH, .OW = OW };
	if (!backward) {
		const long row_bytes = OW * C * kh * kw * (long)sizeof(float);
		long grain = (1 << 17) / (row_bytes > 0 ? row_bytes : 1);
		parallel_for(ctx, (int)(N * OH), grain < 1 ? 1 : (int)grain, i2c_fwd_range, &J);
	} else {
		parallel_for(ctx, (int)(N * ((C + I2C_CB - 1) / I2C_CB)), 1, i2c_bwd_range, &J);
	}
	return 0;
}
