/*
 * rknpu_gemm: fp16 GEMM on the RK3588 NPU through the vendor rknpu DRM driver,
 * without the RKNN runtime.
 *
 * A matmul runs as a 1x1 convolution: A (M x K) is a feature map of height M and
 * K channels, B (K x N) is N kernels of K channels, C is M x N. The CNA is put in
 * row-major feature mode (CONV_CON1 bit 29, line stride K/8, surface stride 0), so
 * it reads A as a plain row-major fp16 matrix and the DPU writes C as a plain
 * row-major fp32 matrix: the only layout conversion left on the CPU is packing B
 * into kernel groups.
 *
 * The convolution buffer (CBUF, 12 banks x 32 KB per core) holds a tile of A rows
 * plus at least one 16-kernel weight group; A is split into row tiles, one task per
 * tile, chained through the PC. Very large K is split into chunks whose partial sums
 * are reduced on the CPU in fp32.
 *
 * The register stream layout was recovered by capturing librknnrt's rknn_matmul
 * command streams with tools/ioctl_spy.c; the original register map and kernel
 * layout come from https://github.com/mtx512/rk3588-npu (GPL-3.0).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <drm/drm.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>

#include "npu_regs.h"
#include "rknpu_gemm.h"
#include "rknpu_uapi.h"

#define REGCMD_SLOTS   112   /* uint64 words per task: 108 registers + 4-word PC tail */
#define REGCFG_AMOUNT  108
#define PC_AMOUNT      ((REGCFG_AMOUNT + 4 + 1) / 2 - 1)  /* 128-bit fetch units - 1 */
#define PC_TASK_LIMIT  4000  /* PC task counter is 12 bits on RK3588 */
#define MEM_FLAG_400   (1u << 10)  /* set by librknnrt on every allocation */
#define CBUF_WEIGHT_REUSE (1u << 13)

typedef _Float16 f16;
struct pool;
static void pool_destroy(struct pool *p);

typedef struct {
	uint32_t handle;
	uint64_t obj;
	uint64_t dma;
	void    *ptr;
	size_t   size;
	uint32_t flags;
} rk_buf;

/* One cached, already packed weight operand (GEMM B or convolution weights) */
struct wc_entry {
	uint64_t key;
	int      kind;              /* 1 = GEMM B, 2 = convolution weights */
	int      prec;
	int      d[6];              /* shape: GEMM (K, N); conv (O, Cg, kh, kw, groups) */
	int      layout[4];         /* GEMM tiling (Kc, Nc, nk, nn) the bytes were packed for */
	int      packed;
	rk_buf   buf;
	float    scale;             /* fp16 auto-scale of the operand */
	float   *col;               /* int8: per-column scales [N] then their inverses [N] */
	uint64_t last_use;
};

/* B(k = l, n = (c, ky, kx)) of one image = x[c][oy*sy - pt + ky][ox*sx - pl + kx] (0 outside), l = oy*ow + ox: the
 * im2col matrix of a convolution, gathered while packing instead of materialised. The batch stride sb_b is C*H*W. */
typedef struct { int C, H, W, kh, kw, sy, sx, pt, pl, oh, ow; } bgat_t;

#define WC_GHOSTS 2048

struct rk_ctx {
	int      fd;
	int      mode;
	int      threads;
	int      max_m;
	int      max_k;
	int      max_n;
	int      timeout_ms;
	int      reuse;
	int      pingpong;         /* RKNPU_JOB_PINGPONG on submits (RKNPU_PINGPONG, default 1) */
	int      kplan;            /* choose the K split with the cost model (RKNPU_KPLAN, default 1) */
	int      plan_peak_gmacs, plan_npu_gbs, plan_cpu_gbs;
	int      pipeline;         /* max waves a GEMM is split into to overlap CPU and NPU (RKNPU_PIPELINE, 0/1 = off) */
	long     pipeline_min;     /* only for GEMMs with M*K + M*N >= this (RKNPU_PIPELINE_MIN) */
	struct pool *pool;
	int      autoscale;
	int      lock_fd;          /* cross-process lock (flock) or -1 */
	size_t   max_buf;          /* cap on NPU buffer bytes per call; larger GEMMs are split */
	float   *scr[3];
	size_t   scr_n[3];
	rk_buf   regcmd, tasks, a, b, c;
	/* output epilogue for the next calls (see rk_set_epilogue) */
	const float *epi_bias;
	int      epi_relu;
	int      conv_out16;    /* RKNPU_CONV_OUT16: fp16 NPU output for single-chunk fp16 convolutions */
	bgat_t   bg;            /* rk_set_bgather: the next GEMMs read B as an im2col of x */
	int      bg_on;
	int      conv_no16;     /* internal: redo in fp32 after an fp16 overflow */
	/* packed-weight cache (see rk_set_wcache_key) */
	uint64_t wc_key;
	struct wc_entry *wc;
	int      wc_n, wc_cap;
	size_t   wc_bytes, wc_max;
	uint64_t wc_clock;
	int      wc_policy;        /* 1 = scan-resistant admission (default), 0 = plain LRU (RKNPU_WCACHE_POLICY) */
	struct { uint64_t key, seen; } ghost[WC_GHOSTS];   /* keys recently refused for lack of room */
	int      src_a, src_b;     /* RK_SRC_*: element types of the next calls' A / x and B / w (rk_set_input_types) */
	int      check_finite;     /* report non-finite inputs (RK_ERR_NONFINITE) and outputs (stats.out_nonfinite) */
	int      min_wbanks;       /* RKNPU_MIN_WBANKS */
	int      split;            /* split calls with too few tasks so all three cores get work (RKNPU_SPLIT) */
	long     split_min;        /* only calls with at least this many multiply-adds (RKNPU_SPLIT_MIN_MACS) */
	rk_stats stats;
	char     err[256];
};

static double now_us(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static void set_err(rk_ctx *ctx, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(ctx->err, sizeof(ctx->err), fmt, ap);
	va_end(ap);
}

const char *rk_last_error(rk_ctx *ctx) { return ctx ? ctx->err : "no context"; }

static int is_rknpu(int fd) {
	char name[64] = {0};
	struct drm_version v;
	memset(&v, 0, sizeof(v));
	v.name = name;
	v.name_len = sizeof(name) - 1;
	if (ioctl(fd, DRM_IOCTL_VERSION, &v) < 0) return 0;
	return strcmp(name, "rknpu") == 0;
}

static int env_int(const char *name, int dflt) {
	const char *s = getenv(name);
	return (s && *s) ? atoi(s) : dflt;
}

rk_ctx *rk_open(const char *dev) {
	int fd = -1;
	if (!dev) dev = getenv("RKNPU_DEV");
	if (dev) {
		fd = open(dev, O_RDWR | O_CLOEXEC);
		if (fd >= 0 && !is_rknpu(fd)) { close(fd); fd = -1; }
	} else {
		for (int i = 0; i < 16 && fd < 0; i++) {
			char path[32];
			snprintf(path, sizeof(path), "/dev/dri/card%d", i);
			fd = open(path, O_RDWR | O_CLOEXEC);
			if (fd >= 0 && !is_rknpu(fd)) { close(fd); fd = -1; }
		}
	}
	if (fd < 0) return NULL;
	rk_ctx *ctx = calloc(1, sizeof(*ctx));
	ctx->fd = fd;
	ctx->mode = env_int("RKNPU_MODE", 2);
	ctx->threads = env_int("RKNPU_THREADS", 3);
	ctx->max_m = env_int("RKNPU_MAX_M", 1020);
	ctx->max_k = env_int("RKNPU_MAX_K", 8192);
	ctx->max_n = env_int("RKNPU_MAX_N", 4096);
	ctx->timeout_ms = env_int("RKNPU_TIMEOUT_MS", 3000);
	ctx->reuse = env_int("RKNPU_WEIGHT_REUSE", 1);
	ctx->conv_out16 = env_int("RKNPU_CONV_OUT16", 0);
	ctx->pingpong = env_int("RKNPU_PINGPONG", 1);
	ctx->kplan = env_int("RKNPU_KPLAN", 1);
	ctx->plan_peak_gmacs = env_int("RKNPU_PLAN_GMACS", 680);   /* 3-core fp16 MAC rate, measured */
	ctx->plan_npu_gbs = env_int("RKNPU_PLAN_NPU_GBS", 20);     /* NPU DRAM traffic rate, ddrbw-measured */
	ctx->plan_cpu_gbs = env_int("RKNPU_PLAN_CPU_GBS", 3);      /* CPU partial-sum reduction rate */
	ctx->pipeline = env_int("RKNPU_PIPELINE", 1);
	if (ctx->pipeline > 64) ctx->pipeline = 64;
	ctx->pipeline_min = env_int("RKNPU_PIPELINE_MIN", 1 << 20);
	ctx->autoscale = env_int("RKNPU_AUTOSCALE", 2);   /* 0 off, 1 always scan, 2 optimistic (see gemm_front) */
	ctx->max_buf = (size_t)env_int("RKNPU_MAX_BUF_MB", 512) << 20;
	ctx->wc_max = (size_t)env_int("RKNPU_WCACHE_MB", 256) << 20;
	ctx->wc_policy = !(getenv("RKNPU_WCACHE_POLICY") && !strcmp(getenv("RKNPU_WCACHE_POLICY"), "lru"));
	ctx->split = env_int("RKNPU_SPLIT", 1);
	ctx->min_wbanks = env_int("RKNPU_MIN_WBANKS", 4);
	ctx->split_min = env_int("RKNPU_SPLIT_MIN_MACS", 4000000);
	ctx->lock_fd = -1;
	if (env_int("RKNPU_LOCK", 1)) {
		const char *lp = getenv("RKNPU_LOCK_FILE") ? getenv("RKNPU_LOCK_FILE") : "/tmp/rk3588_torch.lock";
		ctx->lock_fd = open(lp, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
	}

	return ctx;
}

static void buf_free(rk_ctx *ctx, rk_buf *b) {
	if (b->ptr) munmap(b->ptr, b->size);
	if (b->handle) {
		struct rknpu_mem_destroy d = { .handle = b->handle, .obj_addr = b->obj };
		ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &d);
	}
	memset(b, 0, sizeof(*b));
}

static void wc_free_entry(rk_ctx *ctx, struct wc_entry *e) {
	ctx->wc_bytes -= e->buf.size;          /* before buf_free(), which clears the size */
	buf_free(ctx, &e->buf);
	free(e->col);
	memset(e, 0, sizeof(*e));
}

void rk_wcache_clear(rk_ctx *ctx) {
	for (int i = 0; i < ctx->wc_n; i++) wc_free_entry(ctx, &ctx->wc[i]);
	ctx->wc_n = 0;
	ctx->wc_bytes = 0;
}

void rk_wcache_drop(rk_ctx *ctx, uint64_t key) {
	for (int i = 0; i < ctx->wc_n; i++)
		if (ctx->wc[i].key == key) {
			wc_free_entry(ctx, &ctx->wc[i]);
			ctx->wc[i] = ctx->wc[--ctx->wc_n];
			i--;
		}
}

size_t rk_wcache_bytes(rk_ctx *ctx) { return ctx->wc_bytes; }
int    rk_wcache_entries(rk_ctx *ctx) { return ctx->wc_n; }
void   rk_set_wcache_mb(rk_ctx *ctx, int mb) { ctx->wc_max = (size_t)(mb > 0 ? mb : 0) << 20; }
void   rk_set_wcache_key(rk_ctx *ctx, uint64_t key) { ctx->wc_key = key; }
void   rk_set_bgather(rk_ctx *ctx, const int *p) {
	if (!p) { ctx->bg_on = 0; return; }
	ctx->bg = (bgat_t){ p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10] };
	ctx->bg_on = 1;
}
void   rk_set_epilogue(rk_ctx *ctx, const float *bias, int relu) { ctx->epi_bias = bias; ctx->epi_relu = relu; }

/* Find the entry for (key, kind, prec, shape); NULL if absent. */
static struct wc_entry *wc_find(rk_ctx *ctx, int kind, int prec, const int *d, int nd) {
	if (!ctx->wc_key || ctx->wc_max == 0) return NULL;
	for (int i = 0; i < ctx->wc_n; i++) {
		struct wc_entry *e = &ctx->wc[i];
		if (e->key == ctx->wc_key && e->kind == kind && e->prec == prec && !memcmp(e->d, d, nd * sizeof(int))) {
			e->last_use = ++ctx->wc_clock;
			return e;
		}
	}
	return NULL;
}

/*
 * Make room for `bytes`. Plain LRU is the worst possible policy for a model whose weights don't all fit: a loop that
 * visits every layer evicts each weight just before it is needed again, so the hit rate is zero. The default policy
 * is scan resistant: a resident entry may only be evicted for a candidate that has been asked for twice since that
 * entry was last used. In a cyclic loop every resident is used between two requests of any candidate, so a stable
 * subset stays cached (hit rate ~ capacity / working set). When the working set really changes, the old entries stop
 * being used and are replaced on the newcomers' second request. Returns 0 if there is room now.
 */
static int wc_make_room(rk_ctx *ctx, size_t bytes) {
	if (ctx->wc_bytes + bytes <= ctx->wc_max) return 0;
	if (ctx->wc_policy) {
		unsigned slot = (unsigned)(ctx->wc_key % WC_GHOSTS);
		uint64_t prev = ctx->ghost[slot].key == ctx->wc_key ? ctx->ghost[slot].seen : 0;
		ctx->ghost[slot].key = ctx->wc_key;
		ctx->ghost[slot].seen = ++ctx->wc_clock;
		if (!prev) return -1;
		size_t cold = 0;                       /* bytes of entries unused since the candidate's previous request */
		for (int i = 0; i < ctx->wc_n; i++) if (ctx->wc[i].last_use < prev) cold += ctx->wc[i].buf.size;
		if (ctx->wc_bytes - cold + bytes > ctx->wc_max) return -1;
	}
	while (ctx->wc_n > 0 && ctx->wc_bytes + bytes > ctx->wc_max) {
		int lru = 0;
		for (int i = 1; i < ctx->wc_n; i++) if (ctx->wc[i].last_use < ctx->wc[lru].last_use) lru = i;
		wc_free_entry(ctx, &ctx->wc[lru]);
		ctx->wc[lru] = ctx->wc[--ctx->wc_n];
	}
	return 0;
}

/* New (unpacked) entry, if the admission policy lets it in. */
static struct wc_entry *wc_new(rk_ctx *ctx, int kind, int prec, const int *d, int nd, size_t bytes) {
	if (!ctx->wc_key || ctx->wc_max == 0 || bytes > ctx->wc_max) return NULL;
	rk_wcache_drop(ctx, ctx->wc_key);            /* stale shapes for this key */
	if (wc_make_room(ctx, bytes)) return NULL;
	if (ctx->wc_n == ctx->wc_cap) {
		int cap = ctx->wc_cap ? ctx->wc_cap * 2 : 16;
		struct wc_entry *n = realloc(ctx->wc, cap * sizeof(*n));
		if (!n) return NULL;
		ctx->wc = n;
		ctx->wc_cap = cap;
	}
	struct wc_entry *e = &ctx->wc[ctx->wc_n++];
	memset(e, 0, sizeof(*e));
	e->key = ctx->wc_key; e->kind = kind; e->prec = prec;
	memcpy(e->d, d, nd * sizeof(int));
	e->last_use = ++ctx->wc_clock;
	e->scale = 1.f;
	return e;
}

/* Allocate the entry's NPU buffer; on failure the entry is dropped and NULL returned. */
static int buf_ensure(rk_ctx *ctx, rk_buf *b, size_t size, uint32_t flags);
static struct wc_entry *wc_alloc(rk_ctx *ctx, struct wc_entry *e, size_t bytes) {
	uint32_t dflags = MEM_FLAG_400 | RKNPU_MEM_CACHEABLE | RKNPU_MEM_NON_CONTIGUOUS;
	if (buf_ensure(ctx, &e->buf, bytes, dflags)) {
		rk_wcache_drop(ctx, e->key);
		return NULL;
	}
	ctx->wc_bytes += e->buf.size;
	return e;
}

void rk_close(rk_ctx *ctx) {
	if (!ctx) return;
	rk_wcache_clear(ctx);
	free(ctx->wc);
	buf_free(ctx, &ctx->regcmd);
	buf_free(ctx, &ctx->tasks);
	buf_free(ctx, &ctx->a);
	buf_free(ctx, &ctx->b);
	buf_free(ctx, &ctx->c);
	pool_destroy(ctx->pool);
	for (int i = 0; i < 3; i++) free(ctx->scr[i]);
	if (ctx->lock_fd >= 0) close(ctx->lock_fd);
	close(ctx->fd);
	free(ctx);
}

void rk_set_mode(rk_ctx *ctx, int mode) { ctx->mode = mode; }
void rk_set_split(rk_ctx *ctx, int on) { ctx->split = on; }
void rk_set_input_types(rk_ctx *ctx, int a, int b) { ctx->src_a = a; ctx->src_b = b; }
void rk_set_check_finite(rk_ctx *ctx, int on) { ctx->check_finite = on; }
void rk_set_threads(rk_ctx *ctx, int t) { ctx->threads = t > 0 ? t : 1; }
void rk_set_max_m_tile(rk_ctx *ctx, int m) { ctx->max_m = m >= 4 ? m & ~3 : 4; }
void rk_set_max_buf_mb(rk_ctx *ctx, int mb) { ctx->max_buf = (size_t)(mb > 1 ? mb : 1) << 20; }
void rk_get_stats(rk_ctx *ctx, rk_stats *out) { *out = ctx->stats; }

/* Serialize NPU submissions between processes using this library (the driver queues jobs
 * anyway; this keeps one process's task chains from interleaving with another's). */
static void npu_lock(rk_ctx *ctx) { if (ctx->lock_fd >= 0) flock(ctx->lock_fd, LOCK_EX); }
static void npu_unlock(rk_ctx *ctx) { if (ctx->lock_fd >= 0) flock(ctx->lock_fd, LOCK_UN); }

static void buf_free(rk_ctx *ctx, rk_buf *b);

void rk_wcache_clear(rk_ctx *ctx);
void rk_release(rk_ctx *ctx) {
	rk_wcache_clear(ctx);
	buf_free(ctx, &ctx->regcmd);
	buf_free(ctx, &ctx->tasks);
	buf_free(ctx, &ctx->a);
	buf_free(ctx, &ctx->b);
	buf_free(ctx, &ctx->c);
	for (int i = 0; i < 3; i++) { free(ctx->scr[i]); ctx->scr[i] = NULL; ctx->scr_n[i] = 0; }
}

size_t rk_buffer_bytes(rk_ctx *ctx) {
	return ctx->a.size + ctx->b.size + ctx->c.size + ctx->regcmd.size + ctx->tasks.size + ctx->wc_bytes;
}

int rk_query(rk_ctx *ctx, rk_info *info) {
	memset(info, 0, sizeof(*info));
	struct rknpu_action a;
	a.flags = RKNPU_GET_DRV_VERSION; a.value = 0;
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_ACTION, &a) == 0) info->driver_version = (int)a.value;
	a.flags = RKNPU_GET_HW_VERSION; a.value = 0;
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_ACTION, &a) == 0) info->hw_version = a.value;
	a.flags = RKNPU_GET_IOMMU_EN; a.value = 0;
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_ACTION, &a) == 0) info->iommu = (int)a.value;
	a.flags = RKNPU_GET_FREQ; a.value = 0;
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_ACTION, &a) == 0) info->freq_hz = a.value;
	return 0;
}

/* Grow-only buffer, cacheable, mapped on all NPU cores. */
static int buf_ensure(rk_ctx *ctx, rk_buf *b, size_t size, uint32_t flags) {
	if (b->ptr && b->size >= size && b->flags == flags) return 0;
	buf_free(ctx, b);
	size = (size + 4095) & ~(size_t)4095;
	if (size < 65536) size = 65536;
	struct rknpu_mem_create mc = { .flags = flags, .size = size, .core_mask = 0x7 };
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_CREATE, &mc) < 0) {
		set_err(ctx, "MEM_CREATE(%zu, 0x%x) failed: %s", size, flags, strerror(errno));
		return -1;
	}
	if (mc.dma_addr + size > 0xffffffffull) {
		set_err(ctx, "NPU buffer above 4 GB IOVA (0x%llx)", (unsigned long long)mc.dma_addr);
		struct rknpu_mem_destroy d = { .handle = mc.handle, .obj_addr = mc.obj_addr };
		ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &d);
		return -1;
	}
	struct rknpu_mem_map mm = { .handle = mc.handle };
	if (ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_MAP, &mm) < 0) {
		set_err(ctx, "MEM_MAP failed: %s", strerror(errno));
		return -1;
	}
	void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, mm.offset);
	if (p == MAP_FAILED) {
		set_err(ctx, "mmap of NPU buffer failed: %s", strerror(errno));
		struct rknpu_mem_destroy d = { .handle = mc.handle, .obj_addr = mc.obj_addr };
		ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &d);
		return -1;
	}
	b->handle = mc.handle;
	b->obj = mc.obj_addr;
	b->dma = mc.dma_addr;
	b->ptr = p;
	b->size = size;
	b->flags = flags;
	if (flags & RKNPU_MEM_CACHEABLE) {
		/* flush lines left dirty by the kernel's page zeroing before the NPU ever writes here */
		struct rknpu_mem_sync sy = { .flags = RKNPU_MEM_SYNC_TO_DEVICE | RKNPU_MEM_SYNC_FROM_DEVICE,
		                             .obj_addr = b->obj, .offset = 0, .size = size };
		ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_SYNC, &sy);
	}
	return 0;
}

static void buf_sync_range(rk_ctx *ctx, rk_buf *b, size_t off, size_t size, uint32_t dir) {
	if (!(b->flags & RKNPU_MEM_CACHEABLE) || !size) return;
	double t0 = now_us();
	struct rknpu_mem_sync s = { .flags = dir, .obj_addr = b->obj, .offset = off, .size = size };
	ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_SYNC, &s);
	ctx->stats.sync_us += now_us() - t0;
}

static void buf_sync(rk_ctx *ctx, rk_buf *b, size_t size, uint32_t dir) {
	if (!(b->flags & RKNPU_MEM_CACHEABLE)) return;
	double t0 = now_us();
	struct rknpu_mem_sync s = { .flags = dir, .obj_addr = b->obj, .offset = 0, .size = size };
	ioctl(ctx->fd, DRM_IOCTL_RKNPU_MEM_SYNC, &s);
	ctx->stats.sync_us += now_us() - t0;
}

/*
 * Per-precision constants, recovered from librknnrt command streams (fp16->fp32,
 * fp16->fp16, int8->int32) or probed (see tools/prec_probe.c).
 */
typedef struct {
	int in_prec, proc_prec, out_prec;   /* CNA input / MAC / DPU output precision codes */
	int in_bytes, out_bytes;
	int kgroup;                         /* kernels per weight group in the B layout */
	int qd_en;                          /* CORE_MISC_CFG bit 0 */
	uint32_t bs_ow;                     /* DPU_BS_OW_CFG */
	uint32_t cvt_scale, cvt_shift;      /* DPU_OUT_CVT_SCALE / SHIFT */
	uint32_t surf_add;                  /* DPU_SURFACE_ADD (>> 4) */
} dtype_t;

static const dtype_t DT_F16_F32 = { PREC_FP16, PREC_FP16, PREC_FP32, 2, 4, 16, 1, 0x36e, 1, 0, 4 };
static const dtype_t DT_F16_F16 = { PREC_FP16, PREC_FP16, PREC_FP16, 2, 2, 16, 0, 0x126, 0x10001, 0, 2 };
static const dtype_t DT_I8_I32  = { PREC_INT8, PREC_INT8, PREC_INT32, 1, 4, 32, 1, 0x7fc, 1, 0, 8 };
static const dtype_t DT_BF16_F32 = { PREC_BF16, PREC_BF16, PREC_FP32, 2, 4, 16, 1, 0x36e, 1, 0, 4 };

typedef struct {
	const dtype_t *dt;
	int m, k, n;            /* rows in this task, channels, kernels */
	int grains;             /* feature rows the CNA preloads */
	int dbanks, wbanks;     /* CBUF split */
	int reuse;              /* weights already resident from the previous task */
	uint32_t in_dma, w_dma, out_dma, next_dma;
	/* convolution geometry (all zero = matmul: width 1, height m, 1x1 kernel) */
	int in_w, in_h, out_w, out_h, kw, kh, sx, sy, pl, pt;
	int nc1hwc2;            /* 1: native NC1HWC2 feature/output layout (convolution) */
	int surf_in_h;          /* NC1HWC2: full input height (surface stride), 0 = in_h */
	int surf_out_hw;        /* NC1HWC2: full output plane (oh*ow) for surface strides, 0 = slice */
	int dw;                 /* depthwise convolution (CONV_MODE 3): one 2-D kernel per channel */
	int relu;               /* ReLU in the DPU's BS stage */
} task_desc;

/* Register stream for one row-major matmul task (precisions from t->dt). */
static void emit_task(uint64_t *o, const task_desc *t) {
	const dtype_t *dt = t->dt;
	const uint32_t m = t->m, k = t->k, n = t->n;
	const uint32_t kb = k * (uint32_t)dt->in_bytes;                   /* bytes per pixel (all channels) */
	const int conv = t->kw > 0;
	const uint32_t iw = conv ? (uint32_t)t->in_w : 1, ih = conv ? (uint32_t)t->in_h : m;
	const uint32_t ow = conv ? (uint32_t)t->out_w : 1, oh = conv ? (uint32_t)t->out_h : m;
	const uint32_t kw = conv ? (uint32_t)t->kw : 1, kh = conv ? (uint32_t)t->kh : 1;
	const uint32_t sx = conv ? (uint32_t)t->sx : 1, sy = conv ? (uint32_t)t->sy : 1;
	const uint32_t pl = conv ? (uint32_t)t->pl : 0, pt = conv ? (uint32_t)t->pt : 0;
	const uint32_t notch = n * (uint32_t)dt->out_bytes / 16 - 1;      /* 16-byte output atoms per row - 1 */
	const uint32_t cbuf = (t->reuse ? CBUF_WEIGHT_REUSE : 0) | ((uint32_t)t->wbanks << 4) | (uint32_t)t->dbanks;
	/* bit 29 (GROUP_LINE_OFF) with width 1 makes the CNA read A as a plain row-major matrix;
	 * convolutions use the native NC1HWC2 layout instead (16-byte channel atoms). */
	const int nc = t->nc1hwc2;
	const uint32_t conv1 = (nc ? 0u : (1u << 29)) | ((uint32_t)dt->proc_prec << 7) | ((uint32_t)dt->in_prec << 4) |
	                       (t->dw ? 3u : 0u);
	const uint32_t wk = t->dw ? 1u : n;                                  /* weight kernels */
	const uint32_t line_stride = nc ? 4 * iw : iw * kb / 16;
	const uint32_t sih = (nc && t->surf_in_h) ? (uint32_t)t->surf_in_h : ih;
	const uint32_t surf_stride = nc ? (uint32_t)((double)line_stride * ((double)sih / 4.0 - 1.0)) : 0;
	const uint32_t c_atoms = (kb + 15) / 16;                              /* 16-byte channel atoms per pixel */
	const uint32_t entries = nc ? (iw * 2 * c_atoms + 7) / 8 : (iw * kb + 63) / 64;
	const uint32_t dst_surf = nc ? (t->surf_out_hw ? (uint32_t)t->surf_out_hw : ow * oh) : 1;
	int i = 0;
#define R(blk, reg, val) (o[i++] = npuop((blk), (uint32_t)(val), (reg)))
	R(OP_REG_CNA, CNA_CBUF_CON0, cbuf);
	R(OP_REG_CNA, CNA_DCOMP_REGNUM, 0);
	R(OP_REG_CNA, CNA_DCOMP_CTRL, 0);
	R(OP_REG_CNA, CNA_CONV_CON1, conv1);
	R(OP_REG_DPU, DPU_S_POINTER, 0xE);
	R(OP_REG_CNA, CNA_CONV_CON1, conv1);
	R(OP_REG_CNA, CNA_CONV_CON2, ((uint32_t)t->grains & 0x3FF) << 4);
	R(OP_REG_CNA, CNA_CONV_CON3, ((sy & 7) << 3) | (sx & 7));
	R(OP_REG_CNA, CNA_DATA_SIZE0, ((iw & 0x7FF) << 16) | (ih & 0x7FF));
	R(OP_REG_CNA, CNA_DATA_SIZE1, ((k - 1) << 16) | k);
	R(OP_REG_CNA, CNA_DATA_SIZE2, ow & 0x7FF);
	R(OP_REG_CNA, CNA_DATA_SIZE3, (ow * oh) & 0x3FFFF);
	R(OP_REG_CNA, CNA_WEIGHT_SIZE0, kb * kw * kh * wk);
	R(OP_REG_CNA, CNA_WEIGHT_SIZE1, (kb * kw * kh) & 0x7FFFF);
	R(OP_REG_CNA, CNA_WEIGHT_SIZE2, ((kw & 0x1F) << 24) | ((kh & 0x1F) << 16) | (wk & 0x3FFF));
	R(OP_REG_CNA, CNA_CBUF_CON0, cbuf);
	R(OP_REG_CNA, CNA_CBUF_CON1, entries & 0x1FFF);
	R(OP_REG_CNA, CNA_CVT_CON0, (1 << 3) | (1 << 1) | 1);
	R(OP_REG_CNA, CNA_CVT_CON1, 1u << 16);
	R(OP_REG_CNA, CNA_CVT_CON2, 1u << 16);
	R(OP_REG_CNA, CNA_CVT_CON3, 1u << 16);
	R(OP_REG_CNA, CNA_CVT_CON4, 1u << 16);
	R(OP_REG_CNA, CNA_FC_CON0, 0);
	R(OP_REG_CNA, CNA_FC_CON1, 0);
	R(OP_REG_CNA, CNA_PAD_CON0, ((pl & 0xF) << 4) | (pt & 0xF));
	R(OP_REG_CNA, CNA_FEATURE_DATA_ADDR, t->in_dma);
	R(OP_REG_CNA, CNA_FC_CON2, 0);
	R(OP_REG_CNA, CNA_DMA_CON0, (15u << 16) | 15u);
	R(OP_REG_CNA, CNA_DMA_CON1, line_stride);
	R(OP_REG_CNA, CNA_DMA_CON2, surf_stride & 0xFFFFFFF);
	R(OP_REG_CNA, CNA_FC_DATA_SIZE0, ((iw & 0x7FF) << 16) | (ih & 0x7FF));
	R(OP_REG_CNA, CNA_FC_DATA_SIZE1, k & 0xFFFF);
	R(OP_REG_CNA, CNA_DCOMP_CTRL, 0);
	R(OP_REG_CNA, CNA_DCOMP_REGNUM, 0);
	R(OP_REG_CNA, CNA_DCOMP_ADDR0, t->w_dma);
	for (int r = 0; r < 16; r++) R(OP_REG_CNA, CNA_DCOMP_AMOUNT0 + 4 * r, 0);
	R(OP_REG_CNA, CNA_CVT_CON5, 0);
	R(OP_REG_CNA, CNA_PAD_CON1, 0);

	R(OP_REG_CORE, CORE_MISC_CFG, ((uint32_t)dt->proc_prec << 8) | (t->dw ? 2u : 0u) | (uint32_t)dt->qd_en);
	R(OP_REG_CORE, CORE_DATAOUT_SIZE_0, ((oh - 1) << 16) | (ow - 1));
	R(OP_REG_CORE, CORE_DATAOUT_SIZE_1, n - 1);
	R(OP_REG_CORE, CORE_CLIP_TRUNCATE, 0);
	R(OP_REG_CORE, CORE_3030, 0);

	R(OP_REG_DPU, DPU_FEATURE_MODE_CFG, (15u << 5) | (t->dw ? 3u << 3 : 0u) | (2u << 1));
	R(OP_REG_DPU, DPU_DATA_FORMAT, ((uint32_t)dt->out_prec << 29) | ((uint32_t)dt->proc_prec << 26) | (uint32_t)dt->proc_prec);
	R(OP_REG_DPU, DPU_OFFSET_PEND, 0);
	R(OP_REG_DPU, DPU_DST_BASE_ADD, t->out_dma);
	R(OP_REG_DPU, DPU_DST_SURF_STRIDE, (dst_surf & 0xFFFFFFF) << 4);  /* 1 = row-major output */
	R(OP_REG_DPU, DPU_DATA_CUBE_WIDTH, (ow - 1) & 0x1FFF);
	R(OP_REG_DPU, DPU_DATA_CUBE_HEIGHT, (oh - 1) & 0x1FFF);
	R(OP_REG_DPU, DPU_DATA_CUBE_NOTCH_ADDR, nc ? 0 : ((notch << 16) | notch));
	R(OP_REG_DPU, DPU_DATA_CUBE_CHANNEL, ((n - 1) << 16) | (n - 1));
	/* BS stage: everything bypassed, or (relu) only the ALU/multiplier bypassed so the ReLU runs */
	R(OP_REG_DPU, DPU_BS_CFG, t->relu ? ((1 << 4) | (1 << 1)) : ((1 << 6) | (1 << 4) | (1 << 1) | 1));
	R(OP_REG_DPU, DPU_BS_ALU_CFG, 0);
	R(OP_REG_DPU, DPU_BS_MUL_CFG, 0);
	R(OP_REG_DPU, DPU_BS_RELUX_CMP_VALUE, 0);
	R(OP_REG_DPU, DPU_BS_OW_CFG, dt->bs_ow);
	R(OP_REG_DPU, DPU_BS_OW_OP, 0);
	R(OP_REG_DPU, DPU_WDMA_SIZE_0, (n - 1) & 0x1FFF);
	R(OP_REG_DPU, DPU_WDMA_SIZE_1, (((oh - 1) & 0x1FFF) << 16) | ((ow - 1) & 0x1FFF));
	R(OP_REG_DPU, DPU_BN_CFG, (1 << 6) | (1 << 4) | (1 << 1) | 1);
	R(OP_REG_DPU, DPU_BN_ALU_CFG, 0);
	R(OP_REG_DPU, DPU_BN_MUL_CFG, 0);
	R(OP_REG_DPU, DPU_BN_RELUX_CMP_VALUE, 0);
	R(OP_REG_DPU, DPU_EW_CFG, (1 << 9) | (1 << 8) | (1 << 7) | (1 << 1) | 1);
	R(OP_REG_DPU, DPU_EW_CVT_OFFSET_VALUE, 0);
	R(OP_REG_DPU, DPU_EW_CVT_SCALE_VALUE, 1);
	R(OP_REG_DPU, DPU_EW_RELUX_CMP_VALUE, 0);
	R(OP_REG_DPU, DPU_OUT_CVT_OFFSET, 0);
	R(OP_REG_DPU, DPU_OUT_CVT_SCALE, dt->cvt_scale);
	R(OP_REG_DPU, DPU_OUT_CVT_SHIFT, dt->cvt_shift);
	for (int r = 0; r < 8; r++) R(OP_REG_DPU, DPU_EW_OP_VALUE_0 + 4 * r, 0);
	R(OP_REG_DPU, DPU_SURFACE_ADD, ((dst_surf * dt->surf_add) & 0xFFFFFFF) << 4);
	R(OP_REG_DPU, DPU_40C4, 0);
	for (int r = 0; r < 12; r++) R(OP_REG_DPU, DPU_LUT_ACCESS_CFG + 4 * r, 0);
	/* i == 108: PC tail, chaining to the next task's register stream if any */
	if (t->next_dma) {
		R(OP_REG_PC, PC_BASE_ADDRESS, t->next_dma);
		R(OP_REG_PC, PC_REGISTER_AMOUNTS, PC_AMOUNT);
	} else {
		o[i++] = 0;
		R(OP_REG_PC, PC_REGISTER_AMOUNTS, 0);
	}
	o[i++] = npuop(OP_40, 0, 0);
	o[i++] = npuop(OP_ENABLE, PC_ENABLE_DPU | PC_ENABLE_CNA | PC_ENABLE, PC_OPERATION_ENABLE);
#undef R
}

static int submit(rk_ctx *ctx, int start, int count, int cores) {
	struct rknpu_submit s;
	memset(&s, 0, sizeof(s));
	s.flags = RKNPU_JOB_PC | (ctx->pingpong ? RKNPU_JOB_PINGPONG : 0);
	s.timeout = ctx->timeout_ms;
	s.task_obj_addr = ctx->tasks.obj;
	s.fence_fd = -1;
	if (cores <= 1) {
		/* same shape librknnrt uses: auto core, every slot naming the range, task_number = sum */
		s.core_mask = 0;
		s.task_start = start;
		s.task_number = count * 3;
		for (int c = 0; c < 3; c++) {
			s.subcore_task[c].task_start = start;
			s.subcore_task[c].task_number = count;
		}
	} else {
		/* three cores: the driver reads subcore_task[2..4] when three cores are in the mask */
		s.core_mask = 0x7;
		s.task_start = start;
		s.task_number = count;
		int base = start;
		for (int c = 0; c < 3; c++) {
			int n = count / 3 + (c < count % 3);
			s.subcore_task[c + 2].task_start = base;
			s.subcore_task[c + 2].task_number = n;
			base += n;
		}
	}
	double t0 = now_us();
	int r = ioctl(ctx->fd, DRM_IOCTL_RKNPU_SUBMIT, &s);
	ctx->stats.submit_us += now_us() - t0;
	ctx->stats.submits++;
	if (r < 0) {
		set_err(ctx, "SUBMIT(start=%d, n=%d, cores=%d) failed: %s", start, count, cores, strerror(errno));
		return -1;
	}
	ctx->stats.hw_us += s.hw_elapse_time / 1000.0;
	return 0;
}

/*
 * Worker pool for packing/unpacking. Workers are pinned to the big cores: an unpinned
 * pool often lands on the Cortex-A55 cluster, which made packing ~10x slower. Workers
 * sleep on a condition variable between jobs (no spinning, so they don't steal cycles
 * from PyTorch's own threads), work is handed out dynamically so the calling thread can
 * help wherever the scheduler put it, and the caller's affinity is never changed.
 */
typedef void (*range_fn)(void *arg, int begin, int end);

struct pool {
	int nworkers;
	pthread_t th[16];
	int cpu[16];
	pthread_mutex_t mu;
	pthread_cond_t start_cv, done_cv;
	unsigned gen;
	int active;          /* workers still inside the current job */
	int quit;
	range_fn fn;
	void *arg;
	int total, grain;
	int next;            /* next unclaimed item (atomic) */
};

typedef struct { struct pool *p; int idx; } worker_arg;

static void pool_drain(struct pool *p) {
	for (;;) {
		int b = __atomic_fetch_add(&p->next, p->grain, __ATOMIC_RELAXED);
		if (b >= p->total) break;
		int e = b + p->grain < p->total ? b + p->grain : p->total;
		p->fn(p->arg, b, e);
	}
}

static void *worker_main(void *v) {
	worker_arg *wa = v;
	struct pool *p = wa->p;
	if (p->cpu[wa->idx] >= 0) {
		cpu_set_t set;
		CPU_ZERO(&set);
		CPU_SET(p->cpu[wa->idx], &set);
		sched_setaffinity(0, sizeof(set), &set);
	}
	free(wa);
	unsigned seen = 0;
	pthread_mutex_lock(&p->mu);
	for (;;) {
		while (p->gen == seen && !p->quit) pthread_cond_wait(&p->start_cv, &p->mu);
		if (p->quit) break;
		seen = p->gen;
		pthread_mutex_unlock(&p->mu);
		pool_drain(p);
		pthread_mutex_lock(&p->mu);
		if (--p->active == 0) pthread_cond_signal(&p->done_cv);
	}
	pthread_mutex_unlock(&p->mu);
	return NULL;
}

static struct pool *pool_create(int nworkers) {
	struct pool *p = calloc(1, sizeof(*p));
	if (nworkers > 16) nworkers = 16;
	pthread_mutex_init(&p->mu, NULL);
	pthread_cond_init(&p->start_cv, NULL);
	pthread_cond_init(&p->done_cv, NULL);
	/* big cores = highest cpu_capacity; leave the first one to the caller / PyTorch */
	int caps[64], ncpu = 0, maxcap = 0, big[64], nbig = 0;
	for (int c = 0; c < 64; c++) {
		char path[96];
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
		FILE *f = fopen(path, "r");
		if (!f) break;
		if (fscanf(f, "%d", &caps[c]) != 1) caps[c] = 0;
		fclose(f);
		if (caps[c] > maxcap) maxcap = caps[c];
		ncpu = c + 1;
	}
	for (int c = 0; c < ncpu; c++) if (caps[c] == maxcap) big[nbig++] = c;
	int pin = !env_int("RKNPU_NO_PIN", 0) && nbig > 0 && nbig < ncpu;
	int first = nbig > nworkers ? nbig - nworkers : 0;
	p->nworkers = nworkers;
	for (int i = 0; i < nworkers; i++) {
		p->cpu[i] = pin ? big[first + i % (nbig - first)] : -1;
		worker_arg *wa = malloc(sizeof(*wa));
		wa->p = p;
		wa->idx = i;
		pthread_create(&p->th[i], NULL, worker_main, wa);
	}
	return p;
}

static void pool_destroy(struct pool *p) {
	if (!p) return;
	pthread_mutex_lock(&p->mu);
	p->quit = 1;
	pthread_cond_broadcast(&p->start_cv);
	pthread_mutex_unlock(&p->mu);
	for (int i = 0; i < p->nworkers; i++) pthread_join(p->th[i], NULL);
	free(p);
}

/* Run fn over [0, total) in chunks of `grain` on the workers plus the calling thread. */
static void parallel_for(rk_ctx *ctx, int total, int grain, range_fn fn, void *arg) {
	if (total <= 0) return;
	if (grain < 1) grain = 1;
	if (ctx->threads <= 1 || total <= grain) { fn(arg, 0, total); return; }
	if (!ctx->pool) ctx->pool = pool_create(ctx->threads);
	struct pool *p = ctx->pool;
	pthread_mutex_lock(&p->mu);
	p->fn = fn;
	p->arg = arg;
	p->total = total;
	p->grain = grain;
	p->next = 0;
	p->active = p->nworkers;
	p->gen++;
	pthread_cond_broadcast(&p->start_cv);
	pthread_mutex_unlock(&p->mu);
	pool_drain(p);
	pthread_mutex_lock(&p->mu);
	while (p->active > 0) pthread_cond_wait(&p->done_cv, &p->mu);
	pthread_mutex_unlock(&p->mu);
}

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
static inline int round_up(int a, int b) { return ceil_div(a, b) * b; }

/* ------------------------------------------------------------------------------------
 * Element conversion
 * ---------------------------------------------------------------------------------- */
enum { CV_F16, CV_BF16, CV_I8 };

static inline uint16_t f32_to_bf16(float x) {
	uint32_t u;
	memcpy(&u, &x, 4);
	if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);  /* NaN stays NaN */
	u += 0x7fffu + ((u >> 16) & 1u);                                          /* round to nearest even */
	return (uint16_t)(u >> 16);
}

static inline int8_t f32_to_i8(float x) {
	x = x > 127.f ? 127.f : (x < -127.f ? -127.f : x);
	return (int8_t)(int)(x + __builtin_copysignf(0.5f, x));   /* truncation after +-0.5 = round */
}

/* ------------------------------------------------------------------------------------
 * Source operands may be fp32, fp16 or bf16 (RK_SRC_*): bf16/fp16 weights and activations are packed straight
 * from their own bits instead of being widened to a temporary fp32 tensor first. Strides are in elements.
 * ---------------------------------------------------------------------------------- */
static inline int src_size(int t) { return t == RK_SRC_F32 ? 4 : 2; }
static inline const void *eptr(const void *p, int64_t off, int t) {
	return (const char *)p + off * (int64_t)src_size(t);
}
static inline float ld_el(const void *p, int64_t i, int t) {
	if (t == RK_SRC_F32) return ((const float *)p)[i];
	if (t == RK_SRC_F16) return (float)((const _Float16 *)p)[i];
	uint32_t u = (uint32_t)((const uint16_t *)p)[i] << 16;
	float f;
	memcpy(&f, &u, 4);
	return f;
}
/* the value's fp32 bits with the sign cleared (for max-abs reductions that must not lose NaN) */
static inline uint32_t ld_abs(const void *p, int64_t i, int t) {
	if (t == RK_SRC_F32) return ((const uint32_t *)p)[i] & 0x7fffffffu;
	if (t == RK_SRC_BF16) return (uint32_t)(((const uint16_t *)p)[i] & 0x7fff) << 16;
	float f = (float)((const _Float16 *)p)[i];
	uint32_t u;
	memcpy(&u, &f, 4);
	return u & 0x7fffffffu;
}

/* ------------------------------------------------------------------------------------
 * NEON building blocks for the transposing packers: convert 8 floats to fp16 / bf16 bits,
 * and transpose an 8x8 block of 16-bit values. A transposed operand (dW = dY^T X, row-major B
 * in dX = dY W, NCHW feature maps for convolutions) used to be packed one scalar element at a
 * time with a strided store; this does 64 elements per 8x8 block in registers.
 * ---------------------------------------------------------------------------------- */
#if defined(__aarch64__) && !defined(RKNPU_NO_NEON)
#include <arm_neon.h>
#define HAVE_NEON8 1
static inline uint16x8_t cvt8_f16(const float *p, float sc) {
	float32x4_t a = vmulq_n_f32(vld1q_f32(p), sc), b = vmulq_n_f32(vld1q_f32(p + 4), sc);
	return vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
}
static inline uint16x4_t bf16x4(float32x4_t x) {
	uint32x4_t u = vreinterpretq_u32_f32(x);
	uint32x4_t r = vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1))));
	uint32x4_t nan = vcgtq_u32(vandq_u32(u, vdupq_n_u32(0x7fffffff)), vdupq_n_u32(0x7f800000));
	uint32x4_t q = vorrq_u32(u, vdupq_n_u32(0x400000));          /* quiet NaN, like f32_to_bf16 */
	return vshrn_n_u32(vbslq_u32(nan, q, r), 16);
}
static inline uint16x8_t cvt8_bf16(const float *p, float sc) {
	return vcombine_u16(bf16x4(vmulq_n_f32(vld1q_f32(p), sc)), bf16x4(vmulq_n_f32(vld1q_f32(p + 4), sc)));
}
/* 8 elements of any source type -> 8 fp16 (bf = 0) or bf16 (bf = 1) values, scaled by sc */
static inline __attribute__((always_inline)) uint16x8_t cvt8_src(const void *p, int64_t off, int t, float sc, int bf) {
	if (t == RK_SRC_F32) {
		const float *f = (const float *)p + off;
		return bf ? cvt8_bf16(f, sc) : cvt8_f16(f, sc);
	}
	uint16x8_t u = vld1q_u16((const uint16_t *)p + off);
	if (sc == 1.f && t == (bf ? RK_SRC_BF16 : RK_SRC_F16)) return u;       /* same format: copy the bits */
	float32x4_t a, b;
	if (t == RK_SRC_BF16) {
		a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16));
		b = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16));
	} else {
		float16x8_t h = vreinterpretq_f16_u16(u);
		a = vcvt_f32_f16(vget_low_f16(h));
		b = vcvt_high_f32_f16(h);
	}
	a = vmulq_n_f32(a, sc);
	b = vmulq_n_f32(b, sc);
	if (bf) return vcombine_u16(bf16x4(a), bf16x4(b));
	return vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(b)));
}
/* r[i] holds row i (8 lanes); afterwards r[j] holds column j */
static inline void tr8x8_u16(uint16x8_t r[8]) {
	uint16x8_t a0 = vtrn1q_u16(r[0], r[1]), a1 = vtrn2q_u16(r[0], r[1]);
	uint16x8_t a2 = vtrn1q_u16(r[2], r[3]), a3 = vtrn2q_u16(r[2], r[3]);
	uint16x8_t a4 = vtrn1q_u16(r[4], r[5]), a5 = vtrn2q_u16(r[4], r[5]);
	uint16x8_t a6 = vtrn1q_u16(r[6], r[7]), a7 = vtrn2q_u16(r[6], r[7]);
	uint32x4_t b0 = vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
	uint32x4_t b2 = vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a2));
	uint32x4_t b1 = vtrn1q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
	uint32x4_t b3 = vtrn2q_u32(vreinterpretq_u32_u16(a1), vreinterpretq_u32_u16(a3));
	uint32x4_t b4 = vtrn1q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
	uint32x4_t b6 = vtrn2q_u32(vreinterpretq_u32_u16(a4), vreinterpretq_u32_u16(a6));
	uint32x4_t b5 = vtrn1q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
	uint32x4_t b7 = vtrn2q_u32(vreinterpretq_u32_u16(a5), vreinterpretq_u32_u16(a7));
#define T64(x, y, lo) vreinterpretq_u16_u64((lo) ? vtrn1q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y)) \
                                                : vtrn2q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y)))
	r[0] = T64(b0, b4, 1); r[4] = T64(b0, b4, 0);
	r[1] = T64(b1, b5, 1); r[5] = T64(b1, b5, 0);
	r[2] = T64(b2, b6, 1); r[6] = T64(b2, b6, 0);
	r[3] = T64(b3, b7, 1); r[7] = T64(b3, b7, 0);
#undef T64
}
/* rows src[i*sstride .. +8) (i < 8), converted and transposed: dst[j*dstride + i] = cvt(src[i*sstride + j]) */
static inline void tr8x8_cvt(const void *src, int64_t sstride, uint16_t *dst, size_t dstride, float sc, int bf, int t) {
	uint16x8_t r[8];
	for (int i = 0; i < 8; i++) r[i] = cvt8_src(src, i * sstride, t, sc, bf);
	tr8x8_u16(r);
	for (int j = 0; j < 8; j++) vst1q_u16(dst + j * dstride, r[j]);
}
/* n contiguous source elements -> n fp16 / bf16 values */
static inline void cvt_run(uint16_t *d, const void *s, int64_t off, int n, int t, float sc, int bf) {
	if (sc == 1.f && t == (bf ? RK_SRC_BF16 : RK_SRC_F16)) { memcpy(d, eptr(s, off, t), (size_t)n * 2); return; }
	int i = 0;
	for (; i + 8 <= n; i += 8) vst1q_u16(d + i, cvt8_src(s, off + i, t, sc, bf));
	for (; i < n; i++) {
		float v = ld_el(s, off + i, t) * sc;
		if (bf) d[i] = f32_to_bf16(v);
		else { _Float16 h = (_Float16)v; memcpy(d + i, &h, 2); }
	}
}
/* largest |bits| of n packed 16-bit values (inf / NaN are the largest patterns) */
static inline uint16_t blk_hmax(const uint16_t *p, size_t n) {
	size_t i = 0;
	uint16x8_t m0 = vdupq_n_u16(0), m1 = vdupq_n_u16(0);
	const uint16x8_t mask = vdupq_n_u16(0x7fff);
	for (; i + 16 <= n; i += 16) {
		m0 = vmaxq_u16(m0, vandq_u16(vld1q_u16(p + i), mask));
		m1 = vmaxq_u16(m1, vandq_u16(vld1q_u16(p + i + 8), mask));
	}
	uint16_t m = vmaxvq_u16(vmaxq_u16(m0, m1));
	for (; i < n; i++) { uint16_t x = p[i] & 0x7fff; m = x > m ? x : m; }
	return m;
}
/* does any of n floats hold inf or NaN? */
static inline int blk_nonfinite(const float *p, size_t n) {
	size_t i = 0;
	uint32x4_t m0 = vdupq_n_u32(0), m1 = vdupq_n_u32(0);
	const uint32x4_t mask = vdupq_n_u32(0x7fffffffu);
	for (; i + 8 <= n; i += 8) {
		m0 = vmaxq_u32(m0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i)), mask));
		m1 = vmaxq_u32(m1, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(p + i + 4)), mask));
	}
	uint32_t m = vmaxvq_u32(vmaxq_u32(m0, m1));
	for (; i < n; i++) { uint32_t u; memcpy(&u, p + i, 4); u &= 0x7fffffffu; m = u > m ? u : m; }
	return m >= 0x7f800000u;
}
static inline void atomic_max_u32(uint32_t *dst, uint32_t v) {
	uint32_t cur = __atomic_load_n(dst, __ATOMIC_RELAXED);
	while (v > cur && !__atomic_compare_exchange_n(dst, &cur, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}
#else
#error "librknpu_gemm needs aarch64 NEON"
#endif


typedef void (*pack_fn)(void *arg, int begin, int end);

typedef struct {
	const dtype_t *dt;
	int cv;                               /* CV_* input conversion */
	const void *A, *B;                    /* elements of type at / bt (RK_SRC_*) */
	int at, bt;
	pack_fn pack_inner;                   /* the packer wrapped by pack_checked_range */
	uint32_t hmax;                        /* largest packed |16-bit pattern| of the current packing pass */
	uint32_t out_bad;                     /* a non-finite value was written to C */
	uint32_t *out_bad_p, *hmax_p;         /* shared by the per-batch views of the job */
	int check_out;
	int64_t sa_m, sa_k, sb_k, sb_n;
	int M, N, K, Mp, Kc, Nc, nk, nn, nblk;
	void *ap, *bp, *cp;
	size_t a_chunk, b_tile, c_tile;       /* elements */
	float a_scale, b_scale;               /* uniform input scales (fp16/bf16) */
	const float *a_row, *b_col;           /* per-row / per-column scales (int8) */
	const float *b_inv;                   /* 1 / b_col */
	float *C;
	int64_t ldc;
	int accumulate;
	float out_mul;                        /* applied to every output (undo input scales) */
	float *amax_part;                     /* scratch for max-abs reductions */
	int part_stride;                      /* amax_part elements per batch */
	int batch;                            /* independent GEMMs sharing one shape */
	int64_t sa_b, sb_b, sc_b;             /* batch strides of A, B, C (elements) */
	size_t a_bat, b_bat, c_bat;           /* NPU buffer elements per batch */
	const float *bias;                    /* epilogue: + bias[n] */
	int relu;                             /* epilogue: max(., 0) */
	int relu_dpu;                         /* the ReLU already ran in the DPU */
	struct wc_entry *wc;                  /* cached packed B (or NULL) */
	int opt_a, opt_b;                     /* fp16 optimistic scaling: packed at scale 1, range checked after */
	int row_lo, row_hi;                   /* amax_a_rows row window (row_hi 0 = all rows) */
	const bgat_t *bg;                     /* B is an implicit im2col of x (bgat_t); NULL = an ordinary matrix */
} job_t;

/* write one converted element of A row m / B column n */
#define CONV_A(J, x, m) ((J)->cv == CV_I8 ? (x) * (J)->a_row[m] : (x) * (J)->a_scale)
#define CONV_B(J, x, n) ((J)->cv == CV_I8 ? (x) * (J)->b_col[n] : (x) * (J)->b_scale)
#define LDA(J, i) ld_el((J)->A, (i), (J)->at)
#define LDB(J, i) ld_el((J)->B, (i), (J)->bt)

static inline void store_el(int cv, void *base, size_t idx, float v) {
	if (cv == CV_F16) ((f16 *)base)[idx] = (f16)v;
	else if (cv == CV_BF16) ((uint16_t *)base)[idx] = f32_to_bf16(v);
	else ((int8_t *)base)[idx] = f32_to_i8(v);
}

/* A: row-major [Mp][Kc] per K chunk; items are (K chunk, 16-row block) */
static void pack_a_range(void *v, int b, int e) {
	job_t *J = v;
	const int Kc = J->Kc, K = J->K, M = J->M, cv = J->cv, at = J->at;
	for (int it = b; it < e; it++) {
		int j = it / J->nblk, bk = it % J->nblk;
		int r0 = bk * 16, r1 = r0 + 16 < J->Mp ? r0 + 16 : J->Mp;
		int k0 = j * Kc;
		size_t base = (size_t)j * J->a_chunk;
		int kend = K - k0 < Kc ? K - k0 : Kc;
		if (kend < 0) kend = 0;
		if (J->sa_m == 1 && J->sa_k != 1 && cv != CV_I8 && r1 - r0 == 16 && r1 <= M) {
			/* transposed source, 8x8 blocks: 8 k-rows of 8 consecutive m -> 8 m-rows of 8 consecutive k */
			const float sc = cv == CV_F16 ? J->a_scale : 1.f;
			uint16_t *ap = (uint16_t *)J->ap;
			int k8 = kend & ~7;
			for (int k = 0; k < k8; k += 8)
				for (int m = r0; m < r1; m += 8)
					tr8x8_cvt(eptr(J->A, (int64_t)(k0 + k) * J->sa_k + m, at), J->sa_k, ap + base + (size_t)m * Kc + k, Kc, sc,
					          cv == CV_BF16, at);
			for (int m = r0; m < r1; m++) {
				for (int k = k8; k < kend; k++)
					store_el(cv, J->ap, base + (size_t)m * Kc + k, CONV_A(J, LDA(J, m + (int64_t)(k0 + k) * J->sa_k), m));
				if (Kc > kend) memset(ap + base + (size_t)m * Kc + kend, 0, (size_t)(Kc - kend) * 2);
			}
			continue;
		}
		if (J->sa_m == 1 && J->sa_k != 1) {
			/* transposed source: walk k-major so reads are contiguous along m */
			for (int k = 0; k < Kc; k++) {
				const int64_t s0 = (int64_t)(k0 + k) * J->sa_k;
				for (int m = r0; m < r1; m++) {
					float x = (m < M && k < kend) ? CONV_A(J, LDA(J, s0 + m), m) : 0.f;
					store_el(cv, J->ap, base + (size_t)m * Kc + k, x);
				}
			}
			continue;
		}
		for (int m = r0; m < r1; m++) {
			size_t d = base + (size_t)m * Kc;
			if (m >= M) { memset((char *)J->ap + d * (cv == CV_I8 ? 1 : 2), 0, (size_t)Kc * (cv == CV_I8 ? 1 : 2)); continue; }
			const int64_t s0 = (int64_t)m * J->sa_m + (int64_t)k0 * J->sa_k;
			if (cv != CV_I8 && J->sa_k == 1) {
				uint16_t *dd = (uint16_t *)J->ap + d;
				cvt_run(dd, J->A, s0, kend, at, cv == CV_F16 ? J->a_scale : 1.f, cv == CV_BF16);
				if (Kc > kend) memset(dd + kend, 0, (size_t)(Kc - kend) * 2);
			} else if (cv == CV_I8 && J->sa_k == 1) {
				int8_t *dd = (int8_t *)J->ap + d;
				const float sc = J->a_row[m];
				for (int k = 0; k < kend; k++) dd[k] = f32_to_i8(LDA(J, s0 + k) * sc);
				for (int k = kend; k < Kc; k++) dd[k] = 0;
			} else {
				for (int k = 0; k < kend; k++) store_el(cv, J->ap, d + k, CONV_A(J, LDA(J, s0 + (int64_t)k * J->sa_k), m));
				for (int k = kend; k < Kc; k++) store_el(cv, J->ap, d + k, 0.f);
			}
		}
	}
}

/* B: kernel groups [Nc/G][Kc/32][G][32] per (K chunk, N chunk); items are G-kernel groups */
static void pack_b_range(void *v, int b, int e) {
	job_t *J = v;
	const int Kc = J->Kc, Nc = J->Nc, K = J->K, N = J->N, G = J->dt->kgroup, cv = J->cv;
	const int64_t sb_k = J->sb_k, sb_n = J->sb_n;
	for (int it = b; it < e; it++) {
		int jc = it / (Nc / G), ng = it % (Nc / G);
		int j = jc / J->nn, c = jc % J->nn;
		size_t dst = (size_t)jc * J->b_tile + (size_t)ng * G * Kc;
		for (int cb = 0; cb < Kc / 32; cb++) {
			for (int nr = 0; nr < G; nr++) {
				int gn = c * Nc + ng * G + nr;
				size_t d = dst + (size_t)cb * 32 * G + (size_t)nr * 32;
				int k0 = j * Kc + cb * 32;
				for (int t = 0; t < 32; t++) {
					int gk = k0 + t;
					float x = (gn < N && gk < K) ? CONV_B(J, LDB(J, (int64_t)gk * sb_k + (int64_t)gn * sb_n), gn) : 0.f;
					store_el(cv, J->bp, d + t, x);
				}
			}
		}
	}
}

/* Typed fast B packers: layout [Nc/G][Kc/32][G][32]; both source orders handled with
 * contiguous reads (row-major B: 32 k-rows x G consecutive n; column-major: 32 consecutive k). */
static void pack_b16_range(void *v, int b, int e) {
	job_t *J = v;
	const int Kc = J->Kc, Nc = J->Nc, K = J->K, N = J->N, bt = J->bt, bf = J->cv == CV_BF16, G = 16;
	const float sc = bf ? 1.f : J->b_scale;
	for (int it = b; it < e; it++) {
		int jc = it / (Nc / G), ng = it % (Nc / G);
		int j = jc / J->nn, c = jc % J->nn;
		uint16_t *dst = (uint16_t *)J->bp + (size_t)jc * J->b_tile + (size_t)ng * G * Kc;
		int nb = c * Nc + ng * G;
		if (nb >= N || j * Kc >= K) { memset(dst, 0, (size_t)G * Kc * 2); continue; }
		if (J->sb_n == 1 && J->sb_k != 1 && nb + G <= N) {
			/* row-major B: 8 k-rows x 8 n -> 8 n-rows x 8 k (32-element k blocks) */
			for (int cb = 0; cb < Kc / 32; cb++)
				for (int kr = 0; kr < 32; kr += 8) {
					int gk = j * Kc + cb * 32 + kr;
					for (int nr = 0; nr < G; nr += 8) {
						uint16_t *d = dst + cb * 32 * G + nr * 32 + kr;
						if (gk + 8 <= K) {
							tr8x8_cvt(eptr(J->B, (int64_t)gk * J->sb_k + nb + nr, bt), J->sb_k, d, 32, sc, bf, bt);
						} else {
							for (int i = 0; i < 8; i++)
								for (int t = 0; t < 8; t++)
									store_el(J->cv, d, (size_t)t * 32 + i,
									         gk + i < K ? LDB(J, (int64_t)(gk + i) * J->sb_k + nb + nr + t) * sc : 0.f);
						}
					}
				}
		} else if (J->sb_n == 1 && J->sb_k != 1) {
			for (int cb = 0; cb < Kc / 32; cb++)
				for (int kr = 0; kr < 32; kr++) {
					int gk = j * Kc + cb * 32 + kr;
					const int64_t s0 = (int64_t)gk * J->sb_k + nb;
					for (int nr = 0; nr < G; nr++) {
						float x = (gk < K && nb + nr < N) ? LDB(J, s0 + nr) * sc : 0.f;
						store_el(J->cv, dst, (size_t)cb * 32 * G + nr * 32 + kr, x);
					}
				}
		} else {
			for (int nr = 0; nr < G; nr++) {
				int gn = nb + nr;
				for (int cb = 0; cb < Kc / 32; cb++) {
					uint16_t *d = dst + cb * 32 * G + nr * 32;
					int k0 = j * Kc + cb * 32;
					if (gn >= N || k0 >= K) { memset(d, 0, 64); continue; }
					const int64_t s0 = (int64_t)gn * J->sb_n + (int64_t)k0 * J->sb_k;
					int kn = K - k0 < 32 ? K - k0 : 32;
					if (J->sb_k == 1) cvt_run(d, J->B, s0, kn, bt, sc, bf);
					else for (int t = 0; t < kn; t++) store_el(J->cv, d, t, LDB(J, s0 + (int64_t)t * J->sb_k) * sc);
					if (kn < 32) memset(d + kn, 0, (size_t)(32 - kn) * 2);
				}
			}
		}
	}
}

static void pack_b_i8_range(void *v, int b, int e) {
	job_t *J = v;
	const int Kc = J->Kc, Nc = J->Nc, K = J->K, N = J->N, G = 32;
	for (int it = b; it < e; it++) {
		int jc = it / (Nc / G), ng = it % (Nc / G);
		int j = jc / J->nn, c = jc % J->nn;
		int8_t *dst = (int8_t *)J->bp + (size_t)jc * J->b_tile + (size_t)ng * G * Kc;
		int nb = c * Nc + ng * G;
		if (J->sb_n == 1 && J->sb_k != 1) {
			for (int cb = 0; cb < Kc / 32; cb++)
				for (int kr = 0; kr < 32; kr++) {
					int gk = j * Kc + cb * 32 + kr;
					const int64_t s0 = (int64_t)gk * J->sb_k + nb;
					for (int nr = 0; nr < G; nr++) {
						int gn = nb + nr;
						dst[cb * 32 * G + nr * 32 + kr] = (gk < K && gn < N) ? f32_to_i8(LDB(J, s0 + nr) * J->b_col[gn]) : 0;
					}
				}
		} else {
			for (int nr = 0; nr < G; nr++) {
				int gn = nb + nr;
				for (int cb = 0; cb < Kc / 32; cb++) {
					int8_t *d = dst + cb * 32 * G + nr * 32;
					int k0 = j * Kc + cb * 32;
					for (int t = 0; t < 32; t++) {
						int gk = k0 + t;
						d[t] = (gn < N && gk < K) ? f32_to_i8(LDB(J, (int64_t)gn * J->sb_n + (int64_t)gk * J->sb_k) * J->b_col[gn]) : 0;
					}
				}
			}
		}
	}
}

/* B gathered from x (J->bg): same packed layout as the generic branch above, any dtype */
static void pack_b_gather_range(void *v, int b, int e) {
	job_t *J = v;
	const bgat_t *g = J->bg;
	const int Kc = J->Kc, Nc = J->Nc, K = J->K, N = J->N, G = J->cv == CV_I8 ? 32 : 16, khw = g->kh * g->kw;
	for (int it = b; it < e; it++) {
		int jc = it / (Nc / G), ng = it % (Nc / G);
		int j = jc / J->nn, c = jc % J->nn;
		size_t base = (size_t)jc * J->b_tile + (size_t)ng * G * Kc;
		int nb = c * Nc + ng * G;
		for (int nr = 0; nr < G; nr++) {
			int gn = nb + nr;
			const float *plane = NULL;
			int ky = 0, kx = 0;
			if (gn < N) {
				plane = (const float *)J->B + (size_t)(gn / khw) * g->H * g->W;
				ky = (gn % khw) / g->kw; kx = gn % g->kw;
			}
			for (int cb = 0; cb < Kc / 32; cb++) {
				size_t d = base + (size_t)cb * 32 * G + (size_t)nr * 32;
				int k0 = j * Kc + cb * 32;
				if (!plane || k0 >= K) { for (int t = 0; t < 32; t++) store_el(J->cv, J->bp, d + t, 0.f); continue; }
				int oy = k0 / g->ow, ox = k0 % g->ow;
				for (int t = 0; t < 32; t++) {
					float x = 0.f;
					if (k0 + t < K) {
						int iy = oy * g->sy - g->pt + ky, ix = ox * g->sx - g->pl + kx;
						if ((unsigned)iy < (unsigned)g->H && (unsigned)ix < (unsigned)g->W) x = plane[(size_t)iy * g->W + ix];
						if (++ox == g->ow) { ox = 0; oy++; }
					}
					store_el(J->cv, J->bp, d + t, J->cv == CV_I8 ? x * J->b_col[gn] : x * J->b_scale);
				}
			}
		}
	}
}

/* output epilogue on one finished row of C */
static inline void epi_row(float *crow, int N, const float *bias, int relu) {
	if (bias && relu) { for (int n = 0; n < N; n++) { float x = crow[n] + bias[n]; crow[n] = x > 0.f ? x : 0.f; } }
	else if (bias) { for (int n = 0; n < N; n++) crow[n] += bias[n]; }
	else if (relu) { for (int n = 0; n < N; n++) crow[n] = crow[n] > 0.f ? crow[n] : 0.f; }
}

/* C: row-major [Mp][Nc] tiles -> C, reducing K chunks and undoing input scales */
static void unpack_core(void *v, int b, int e);
static void unpack_range(void *v, int b, int e) {
	job_t *J = v;
	unpack_core(v, b, e);
	if (J->check_out)       /* while the rows are still in the cache, and before a ReLU could hide a -inf */
		for (int m = b; m < e; m++)
			if (blk_nonfinite(J->C + (int64_t)m * J->ldc, J->N)) { __atomic_store_n(J->out_bad_p, 1, __ATOMIC_RELAXED); break; }
	int relu = J->relu && !J->relu_dpu;
	if (J->bias || relu)
		for (int m = b; m < e; m++) epi_row(J->C + (int64_t)m * J->ldc, J->N, J->bias, relu);
}
static void unpack_core(void *v, int b, int e) {
	job_t *J = v;
	const int ob = J->dt->out_prec;
	if (ob == PREC_INT32 && J->nk == 1) {
		for (int m = b; m < e; m++) {
			float *crow = J->C + (int64_t)m * J->ldc;
			const float ra = J->out_mul / J->a_row[m];
			for (int c = 0; c < J->nn; c++) {
				int n0 = c * J->Nc;
				int ncols = J->N - n0 < J->Nc ? J->N - n0 : J->Nc;
				const int32_t *src = (const int32_t *)J->cp + (size_t)c * J->c_tile + (size_t)m * J->Nc;
				const float *bi = J->b_inv + n0;
				if (J->accumulate) { for (int n = 0; n < ncols; n++) crow[n0 + n] += (float)src[n] * ra * bi[n]; }
				else { for (int n = 0; n < ncols; n++) crow[n0 + n] = (float)src[n] * ra * bi[n]; }
			}
		}
		return;
	}
	if (ob == PREC_FP32 && J->nk == 1) {
		/* fast path: one K chunk, fp32 tiles */
		const float mul = J->out_mul;
		for (int m = b; m < e; m++) {
			float *crow = J->C + (int64_t)m * J->ldc;
			for (int c = 0; c < J->nn; c++) {
				int n0 = c * J->Nc;
				int ncols = J->N - n0 < J->Nc ? J->N - n0 : J->Nc;
				const float *src = (const float *)J->cp + (size_t)c * J->c_tile + (size_t)m * J->Nc;
				if (J->accumulate) { for (int n = 0; n < ncols; n++) crow[n0 + n] += src[n] * mul; }
				else if (mul == 1.f) memcpy(crow + n0, src, (size_t)ncols * 4);
				else { for (int n = 0; n < ncols; n++) crow[n0 + n] = src[n] * mul; }
			}
		}
		return;
	}
	if (ob == PREC_FP32 && !J->accumulate) {
		/* K split into nk chunks: sum the chunks' fp32 partial tiles, contiguous along n (vectorizes) */
		const float mul = J->out_mul;
		for (int m = b; m < e; m++) {
			float *crow = J->C + (int64_t)m * J->ldc;
			for (int c = 0; c < J->nn; c++) {
				int n0 = c * J->Nc;
				int ncols = J->N - n0 < J->Nc ? J->N - n0 : J->Nc;
				float *d = crow + n0;
				const float *s0 = (const float *)J->cp + (size_t)c * J->c_tile + (size_t)m * J->Nc;
				for (int n = 0; n < ncols; n++) d[n] = s0[n];
				for (int jj = 1; jj < J->nk; jj++) {
					const float *sj = (const float *)J->cp + (size_t)(jj * J->nn + c) * J->c_tile + (size_t)m * J->Nc;
					for (int n = 0; n < ncols; n++) d[n] += sj[n];
				}
				if (mul != 1.f) for (int n = 0; n < ncols; n++) d[n] *= mul;
			}
		}
		return;
	}
	for (int m = b; m < e; m++) {
		float *crow = J->C + (int64_t)m * J->ldc;
		const float rs = J->cv == CV_I8 ? J->a_row[m] : 1.f;
		for (int c = 0; c < J->nn; c++) {
			int n0 = c * J->Nc;
			int ncols = J->N - n0 < J->Nc ? J->N - n0 : J->Nc;
			for (int n = 0; n < ncols; n++) {
				size_t off = (size_t)m * J->Nc + n;
				float acc;
				if (ob == PREC_INT32) {
					int64_t s = 0;
					for (int jj = 0; jj < J->nk; jj++) s += ((int32_t *)J->cp)[(size_t)(jj * J->nn + c) * J->c_tile + off];
					/* the int8 scales are multipliers into int8 range: divide them back out */
					acc = (float)s / (rs * J->b_col[n0 + n]);
				} else if (ob == PREC_FP16) {
					acc = 0.f;
					for (int jj = 0; jj < J->nk; jj++) acc += (float)((f16 *)J->cp)[(size_t)(jj * J->nn + c) * J->c_tile + off];
				} else {
					acc = 0.f;
					for (int jj = 0; jj < J->nk; jj++) acc += ((float *)J->cp)[(size_t)(jj * J->nn + c) * J->c_tile + off];
				}
				acc *= J->out_mul;
				if (J->accumulate) crow[n0 + n] += acc; else crow[n0 + n] = acc;
			}
		}
	}
}

/* max-abs scans on the IEEE bit patterns (sign cleared): integer max vectorizes cleanly
 * and orders non-negative floats correctly (NaN sorts above inf, handled by pow2_scale). */
static inline uint32_t absbits(float x) { uint32_t u; memcpy(&u, &x, 4); return u & 0x7fffffffu; }
static inline float bitsf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* max |A(m,:)| per row into amax_part[m]; items are 64-row blocks */
static void amax_a_rows(void *v, int b, int e) {
	job_t *J = v;
	uint32_t *mx = (uint32_t *)J->amax_part;
	const int lo = J->row_lo, hi = J->row_hi ? J->row_hi : J->M, at = J->at;
	for (int it = b; it < e; it++) {
		int m0 = lo + it * 64, m1 = m0 + 64 < hi ? m0 + 64 : hi;
		if (J->sa_k == 1) {
			for (int m = m0; m < m1; m++) {
				const void *s = eptr(J->A, (int64_t)m * J->sa_m, at);
				uint32_t x = 0;
				if (at == RK_SRC_F32) {
					const uint32_t *su = s;
					for (int k = 0; k < J->K; k++) { uint32_t a = su[k] & 0x7fffffffu; x = a > x ? a : x; }
				} else {
					for (int k = 0; k < J->K; k++) { uint32_t a = ld_abs(s, k, at); x = a > x ? a : x; }
				}
				mx[m] = x;
			}
		} else {
			for (int m = m0; m < m1; m++) mx[m] = 0;
			for (int k = 0; k < J->K; k++) {
				const void *s = eptr(J->A, (int64_t)k * J->sa_k, at);
				if (J->sa_m == 1 && at == RK_SRC_F32) {
					const uint32_t *su = s;
					for (int m = m0; m < m1; m++) { uint32_t a = su[m] & 0x7fffffffu; mx[m] = a > mx[m] ? a : mx[m]; }
				} else {
					for (int m = m0; m < m1; m++) { uint32_t a = ld_abs(s, (int64_t)m * J->sa_m, at); mx[m] = a > mx[m] ? a : mx[m]; }
				}
			}
		}
		for (int m = m0; m < m1; m++) J->amax_part[m] = bitsf(mx[m]);
	}
}
/* max |B(:,n)| per column into amax_part[n]; items are 64-column blocks */
static void amax_b_cols(void *v, int b, int e) {
	job_t *J = v;
	uint32_t *mx = (uint32_t *)J->amax_part;
	const int bt = J->bt;
	for (int it = b; it < e; it++) {
		int n0 = it * 64, n1 = n0 + 64 < J->N ? n0 + 64 : J->N;
		if (J->bg) {   /* column (c, ky, kx): bounded by the max of channel c's whole plane */
			const int khw = J->bg->kh * J->bg->kw;
			const size_t hw = (size_t)J->bg->H * J->bg->W;
			int last = -1;
			uint32_t m = 0;
			for (int n = n0; n < n1; n++) {
				if (n / khw != last) {
					last = n / khw;
					const uint32_t *s = (const uint32_t *)J->B + (size_t)last * hw;
					m = 0;
					for (size_t i = 0; i < hw; i++) { uint32_t a = s[i] & 0x7fffffffu; m = a > m ? a : m; }
				}
				mx[n] = m;
			}
		} else if (J->sb_k == 1) {
			for (int n = n0; n < n1; n++) {
				const void *s = eptr(J->B, (int64_t)n * J->sb_n, bt);
				uint32_t x = 0;
				if (bt == RK_SRC_F32) {
					const uint32_t *su = s;
					for (int k = 0; k < J->K; k++) { uint32_t a = su[k] & 0x7fffffffu; x = a > x ? a : x; }
				} else {
					for (int k = 0; k < J->K; k++) { uint32_t a = ld_abs(s, k, bt); x = a > x ? a : x; }
				}
				mx[n] = x;
			}
		} else {
			for (int n = n0; n < n1; n++) mx[n] = 0;
			for (int k = 0; k < J->K; k++) {
				const void *s = eptr(J->B, (int64_t)k * J->sb_k, bt);
				if (J->sb_n == 1 && bt == RK_SRC_F32) {
					const uint32_t *su = s;
					for (int n = n0; n < n1; n++) { uint32_t a = su[n] & 0x7fffffffu; mx[n] = a > mx[n] ? a : mx[n]; }
				} else {
					for (int n = n0; n < n1; n++) { uint32_t a = ld_abs(s, (int64_t)n * J->sb_n, bt); mx[n] = a > mx[n] ? a : mx[n]; }
				}
			}
		}
		for (int n = n0; n < n1; n++) J->amax_part[n] = bitsf(mx[n]);
	}
}

/* power of two that puts `amax` near 2^14, well inside fp16 range on both ends */
static float pow2_scale(float amax) {
	if (!(amax > 0.f) || amax != amax || amax > 3e38f) return 1.f;
	int e;
	frexpf(amax, &e);            /* amax = f * 2^e, f in [0.5, 1) */
	int sh = 14 - e;
	if (sh > 100) sh = 100;
	if (sh < -100) sh = -100;
	return ldexpf(1.f, sh);
}

/* ------------------------------------------------------------------------------------
 * Batching: every range function sees a per-batch view of the job
 * ---------------------------------------------------------------------------------- */
static void job_at_batch(const job_t *J, job_t *L, int bb) {
	*L = *J;
	if (bb == 0) return;
	int ib = J->dt ? J->dt->in_bytes : 2, ob = J->dt ? J->dt->out_bytes : 4;
	if (L->A) L->A = eptr(L->A, bb * J->sa_b, J->at);
	if (L->B) L->B = eptr(L->B, bb * J->sb_b, J->bt);
	if (L->C) L->C += bb * J->sc_b;
	if (L->ap) L->ap = (char *)L->ap + (size_t)bb * J->a_bat * ib;
	if (L->bp) L->bp = (char *)L->bp + (size_t)bb * J->b_bat * ib;
	if (L->cp) L->cp = (char *)L->cp + (size_t)bb * J->c_bat * ob;
	if (L->a_row) L->a_row += (size_t)bb * J->M;
	if (L->b_col) L->b_col += (size_t)bb * J->N;
	if (L->b_inv) L->b_inv += (size_t)bb * J->N;
	if (L->amax_part) L->amax_part += (size_t)bb * J->part_stride;
}

typedef struct { job_t *J; range_fn fn; int per; } bwrap;

static void batched_range(void *v, int b, int e) {
	bwrap *W = v;
	for (int it = b; it < e;) {
		int bb = it / W->per, lo = it % W->per;
		int hi = (W->per - lo) < (e - it) ? W->per : lo + (e - it);
		job_t L;
		job_at_batch(W->J, &L, bb);
		W->fn(&L, lo, hi);
		it += hi - lo;
	}
}

static void pfor_batched(rk_ctx *ctx, job_t *J, int per, int grain, range_fn fn) {
	if (J->batch <= 1) { parallel_for(ctx, per, grain, fn, J); return; }
	bwrap W = { J, fn, per };
	parallel_for(ctx, per * J->batch, grain, batched_range, &W);
}

static float *scratch(rk_ctx *ctx, int which, size_t n);
static float amax_all(rk_ctx *ctx, job_t *J, int rows, range_fn fn);
static void amax_a_rows(void *v, int b, int e);
static void amax_b_cols(void *v, int b, int e);
static float pow2_scale(float amax);

/*
 * Packing records the largest 16-bit pattern it produced, one block at a time while the block is still in the L1/L2
 * cache. That one number serves the optimistic fp16 range check and the non-finite input check (inf / NaN, or an
 * overflow, are the largest patterns), so neither needs a pass of its own over the operand.
 */
static void pack_checked_a(void *v, int b, int e) {
	job_t *J = v;
	for (int it = b; it < e; it++) {
		J->pack_inner(J, it, it + 1);
		int j = it / J->nblk, bk = it % J->nblk;
		int r0 = bk * 16, r1 = r0 + 16 < J->Mp ? r0 + 16 : J->Mp;
		atomic_max_u32(J->hmax_p, blk_hmax((const uint16_t *)J->ap + (size_t)j * J->a_chunk + (size_t)r0 * J->Kc,
		                                   (size_t)(r1 - r0) * J->Kc));
	}
}
static void pack_checked_b(void *v, int b, int e) {
	job_t *J = v;
	const int G = J->dt->kgroup;
	for (int it = b; it < e; it++) {
		J->pack_inner(J, it, it + 1);
		int jc = it / (J->Nc / G), ng = it % (J->Nc / G);
		atomic_max_u32(J->hmax_p, blk_hmax((const uint16_t *)J->bp + (size_t)jc * J->b_tile + (size_t)ng * G * J->Kc,
		                                   (size_t)G * J->Kc));
	}
}
static inline int packed_nonfinite(int cv, uint32_t hmax) { return hmax >= (cv == CV_BF16 ? 0x7f80u : 0x7c00u); }

/* Packed at scale 1, is the operand comfortably inside fp16 (no overflow, largest value >= 2^-10 so the
 * rounding error of the large values dwarfs what subnormals lose)? 0x1400 = 2^-10, 0x7c00 = inf.
 * A maximum of 0 is not "ok": everything may have underflowed (an all-zero operand costs one scan). */
static inline int f16_range_ok(uint32_t hmax) { return hmax >= 0x1400 && hmax < 0x7c00; }

/* ------------------------------------------------------------------------------------
 * Engine: one tiled, chained, multi-core NPU matmul (or a batch of same-shape ones)
 * ---------------------------------------------------------------------------------- */
/* run fn over items [off, off + n) */
typedef struct { range_fn fn; void *arg; int off; } offwrap;
static void off_range(void *v, int b, int e) { offwrap *W = v; W->fn(W->arg, b + W->off, e + W->off); }
static void parallel_for_off(rk_ctx *ctx, int off, int n, int grain, range_fn fn, void *arg) {
	offwrap W = { fn, arg, off };
	parallel_for(ctx, n, grain, off_range, &W);
}

/* A submit (or a few, PC_TASK_LIMIT apart) run on a helper thread so the CPU can pack / unpack meanwhile */
typedef struct { rk_ctx *ctx; int start, count, per_submit, cores, rc; pthread_t th; } sub_thread;
static void *sub_thread_main(void *v) {
	sub_thread *S = v;
	S->rc = 0;
	for (int s = S->start; s < S->start + S->count; s += S->per_submit) {
		int cnt = S->start + S->count - s < S->per_submit ? S->start + S->count - s : S->per_submit;
		if (submit(S->ctx, s, cnt, (S->cores == 3 && cnt >= 3) ? 3 : 1) < 0) { S->rc = -1; break; }
	}
	return NULL;
}

/* Tile layout of one GEMM with K split into nk chunks. */
typedef struct { int Kc, Nc, nn, nk, Mp, Mt, nm, dbanks, wbanks, weights_fit; } layout_t;
typedef struct {
	int nn;         /* N chunks: 0 = as few as max_n allows */
	int ntot;       /* padded kernel count that nn chunks must cover exactly (0 = N rounded to the kernel group) */
	int m_parts;    /* the number of M tiles must be a multiple of this */
	int Kc;         /* fixed K chunk (weights already packed for it), 0 = choose */
} lreq_t;

static int plan_layout(rk_ctx *ctx, const dtype_t *dt, int M, int N, int K, int nk, const lreq_t *q, layout_t *L) {
	const int ib = dt->in_bytes, G = dt->kgroup;
	int Kc = q->Kc ? q->Kc : round_up(ceil_div(round_up(K, 32), nk), 32);
	int ntot = q->ntot ? q->ntot : round_up(N, G);
	int nn = q->nn ? q->nn : ceil_div(ntot, ctx->max_n);
	int Nc = round_up(ceil_div(ntot, nn), G);
	const int Mp0 = round_up(M, 4), parts = q->m_parts > 1 ? q->m_parts : 1;
	int cap_dbanks = CBUF_BANKS;
	for (;;) {
		/* weight banks: at least one kernel group, and (like librknnrt) up to 4 banks or
		 * whatever holds all weights; leaving a single bank for streamed weights hangs the CNA */
		int wbanks_min = ceil_div(G * Kc * ib, CBUF_BANK_SIZE);
		int wall = ceil_div(Kc * ib * Nc, CBUF_BANK_SIZE);
		int wfloor = ctx->min_wbanks;
		if (wall < wfloor) wfloor = wall;
		if (wbanks_min < wfloor) wbanks_min = wfloor;
		int dbanks_max = CBUF_BANKS - wbanks_min;
		if (dbanks_max > cap_dbanks) dbanks_max = cap_dbanks;
		if (dbanks_max < 1) return -1;
		/* rows per task: (rows + 1) must fit in the data banks so the CNA can preload rows + 1 */
		int Mt = (int)((dbanks_max * (long)CBUF_BANK_SIZE) / (Kc * ib)) - 1;
		Mt &= ~3;
		if (Mt > ctx->max_m) Mt = ctx->max_m & ~3;
		if (Mt > Mp0) Mt = Mp0;
		if (Mt < 4) return -1;
		int nm = ceil_div(Mp0, Mt);
		if (nm % parts) {
			nm = round_up(nm, parts);
			if (nm > Mp0 / 4) return -1;
		}
		Mt = round_up(ceil_div(Mp0, nm), 4);    /* rebalance */
		nm = ceil_div(Mp0, Mt);
		if (nm % parts) return -1;
		int dbanks = ceil_div((Mt + 1) * Kc * ib, CBUF_BANK_SIZE);
		int wbanks = CBUF_BANKS - dbanks;
		int wf = (long)Kc * ib * Nc <= (long)wbanks * CBUF_BANK_SIZE;
		/* Streamed weights (more than fit beside the data banks) hang the CNA for some K chunk
		 * sizes (e.g. 2016, 3008, 4000 with N = 64) and work for multiples of 512: pad the
		 * chunk with zeros in that case. A chunk that is already fixed by cached weights can't be
		 * padded, so keep the weights resident with shorter row tiles instead. */
		if (!wf && Kc % 512) {
			if (!q->Kc) { Kc = round_up(Kc, 512); continue; }
			if (wall >= CBUF_BANKS || cap_dbanks <= CBUF_BANKS - wall) return -1;
			cap_dbanks = CBUF_BANKS - wall;
			continue;
		}
		*L = (layout_t){ .Kc = Kc, .Nc = Nc, .nn = nn, .nk = nk, .Mp = Mt * nm, .Mt = Mt, .nm = nm,
		                 .dbanks = dbanks, .wbanks = wbanks, .weights_fit = wf };
		return 0;
	}
}

/* Model of one layout's time: NPU = max(MACs / peak, DRAM bytes / bandwidth), plus per-task overhead and the CPU
 * reduction of the K chunks' partial sums. `share` is the fraction of the 3-core MAC rate the tasks can use. */
static double layout_cost(rk_ctx *ctx, const dtype_t *dt, int M, int N, int K, const layout_t *L, double share) {
	const int ib = dt->in_bytes, ob = dt->out_bytes;
	const double peak = ctx->plan_peak_gmacs * 1e9 * (ctx->mode == 2 ? 1.0 : 1.0 / 2.2);
	const double bw = ctx->plan_npu_gbs * 1e9, cbw = ctx->plan_cpu_gbs * 1e9;
	double tasks = (double)L->nm * L->nk * L->nn;
	double wbytes = L->weights_fit ? (double)L->nk * L->nn * L->Nc * L->Kc * ib : tasks * L->Nc * L->Kc * ib;
	double bytes = tasks * ((double)L->Mt * L->Kc * ib + (double)L->Mt * L->Nc * ob) + wbytes;
	double macs = (double)M * N * K;
	double tm = macs / (peak * share), tb = bytes / bw;
	return (tm > tb ? tm : tb) + tasks * 5e-6 + (L->nk > 1 ? (double)(L->nk - 1) * M * N * ob / cbw : 0.0);
}

/* Pick the number of K chunks. More chunks mean taller M tiles (the data banks hold Mt rows of Kc), so the
 * streamed weights are re-read fewer times, but the fp32 partial results of every chunk are written by the NPU
 * and summed on the CPU.
 * Measured on the board: a 4096x4096x1024 GEMM goes from 61 ms to 31 ms of NPU time with 2 chunks (147 tasks
 * each streaming 8 MB of weights -> 69), while 2048^3, compute-bound already, gains nothing. */
static int plan_nk(rk_ctx *ctx, const dtype_t *dt, int M, int N, int K, int nb, int ntot) {
	int Kp = round_up(K, 32);
	int nk0 = ceil_div(Kp, ctx->max_k);
	/* only with 32-bit partials (fp32 / int32 out): fp16 partial sums would lose precision */
	if (!ctx->kplan || nb > 1 || dt->out_bytes != 4) return nk0;
	const lreq_t q = { .ntot = ntot };
	double best = 1e30;
	int best_nk = nk0;
	for (int nk = nk0; nk <= nk0 * 16; nk *= 2) {
		layout_t L;
		if (round_up(ceil_div(Kp, nk), 32) < 256 && nk > nk0) break;
		if (plan_layout(ctx, dt, M, N, K, nk, &q, &L)) continue;
		double t = layout_cost(ctx, dt, M, N, K, &L, 1.0);
		if (t < best * 0.97) { best = t; best_nk = nk; }
	}
	return best_nk;
}

/*
 * The driver only spreads a job over the three cores when it has at least three tasks, each core taking a contiguous
 * third of them. A GEMM with a small M (batch-32 inference, a decoding step) or a small output fits in one or two
 * tasks and used one core; 4 or 5 tasks leave the cores unevenly loaded. Re-tile such calls: split N (each core
 * re-reads A) or M (each core re-reads the weights), whichever adds less DRAM traffic. `base` is replaced when a
 * split is possible. cached_ntot != 0: the weights are already packed for base->nn chunks of base->Nc kernels.
 */
static void split_for_cores(rk_ctx *ctx, const dtype_t *dt, int M, int N, int K, int nb, const lreq_t *bq,
                            layout_t *base) {
	const int T = base->nm * base->nk * base->nn * nb;
	if (!ctx->split || ctx->mode != 2 || ctx->pipeline > 1 || T % 3 == 0 || T >= 12) return;
	if ((double)M * N * K * nb < (double)ctx->split_min) return;
	const int G = dt->kgroup, ib = dt->in_bytes;
	layout_t byN, byM;
	double extraN = 1e30, extraM = 1e30;
	{   /* three times as many N chunks */
		lreq_t q = *bq;
		q.nn = base->nn * 3;
		int ntot = bq->ntot ? base->nn * base->Nc : round_up(N, G);
		int Nc = round_up(ceil_div(ntot, q.nn), G);
		int ok = bq->Kc ? (base->Nc % 3 == 0 && (base->Nc / 3) % G == 0)         /* same packed bytes */
		                : (q.nn * Nc - ntot <= ntot / 8);                        /* little padding */
		if (ok && (q.nn - 1) * Nc < N) {
			q.ntot = bq->Kc ? ntot : q.nn * Nc;
			if (!plan_layout(ctx, dt, M, N, K, base->nk, &q, &byN) &&
			    (!bq->ntot || bq->Kc || 1) && byN.Kc == base->Kc)
				extraN = 2.0 * M * K * ib * nb;
		}
	}
	if (M >= 12) {   /* a multiple of three M tiles */
		lreq_t q = *bq;
		q.m_parts = 3;
		if (!plan_layout(ctx, dt, M, N, K, base->nk, &q, &byM) && byM.Kc == base->Kc &&
		    byM.Mp - round_up(M, 4) <= round_up(M, 4) / 4) {
			const double w = (double)base->nn * base->Nc * base->Kc * base->nk * ib * nb;
			extraM = byM.weights_fit ? 2.0 * w : (byM.nm - base->nm) * w;
		}
	}
	if (extraN < 1e30 && extraN <= extraM) *base = byN;
	else if (extraM < 1e30) *base = byM;
}

static int gemm_engine(rk_ctx *ctx, job_t *J) {
	const dtype_t *dt = J->dt;
	const int ib = dt->in_bytes, ob = dt->out_bytes, G = dt->kgroup;
	const int M = J->M, N = J->N, K = J->K;
	const int nbatch = J->batch > 1 ? J->batch : 1;
	const uint32_t dflags = MEM_FLAG_400 | RKNPU_MEM_CACHEABLE | RKNPU_MEM_NON_CONTIGUOUS;

	struct wc_entry *wc = J->wc;
	/* Cached weights use a kernel count padded to a multiple of three groups, so that later calls with another M
	 * can still spread the work over three cores without repacking. */
	int ntot = 0;
	if (wc && N >= 384) ntot = round_up(round_up(N, G), 3 * G);

	layout_t L;
	lreq_t q = { .ntot = ntot };
	int have = 0;
	if (wc && wc->packed) {
		/* Reuse the layout the weights were packed for. M changes from call to call (sequence lengths, batch sizes),
		 * and planning afresh would pick another K split and silently repack the weights every time. */
		lreq_t cq = { .Kc = wc->layout[0], .nn = wc->layout[3], .ntot = wc->layout[1] * wc->layout[3] };
		if (!plan_layout(ctx, dt, M, N, K, wc->layout[2], &cq, &L)) {
			have = 1;
			q = cq;
			if (!J->accumulate && nbatch == 1) {   /* unless that layout would be much slower for this M */
				int nk2 = plan_nk(ctx, dt, M, N, K, J->batch, ntot);
				layout_t L2;
				lreq_t q2 = { .ntot = ntot };
				if (nk2 != L.nk && !plan_layout(ctx, dt, M, N, K, nk2, &q2, &L2) &&
				    layout_cost(ctx, dt, M, N, K, &L, 1.0) > 2.0 * layout_cost(ctx, dt, M, N, K, &L2, 1.0)) {
					have = 0;
					q = q2;
				}
			}
		}
		if (!have) {   /* repack under the same key for a better (or feasible) layout */
			wc->packed = 0;
		}
	}
	if (!have) {
		int nk = J->accumulate ? ceil_div(round_up(K, 32), ctx->max_k) : plan_nk(ctx, dt, M, N, K, J->batch, ntot);
		if (plan_layout(ctx, dt, M, N, K, nk, &q, &L)) {
			set_err(ctx, "no NPU tiling for %d x %d x %d (K split %d)", M, K, N, nk);
			return RK_ERR_UNSUPPORTED;
		}
	}
	split_for_cores(ctx, dt, M, N, K, nbatch, &q, &L);

	const int nk = L.nk, Kc = L.Kc, Nc = L.Nc, nn = L.nn, Mt = L.Mt, nm = L.nm, Mp = L.Mp;
	const int dbanks = L.dbanks, wbanks = L.wbanks, weights_fit = L.weights_fit;
	int T = nm * nk * nn;                     /* tasks per batch element */
	int nb = J->batch > 1 ? J->batch : 1;
	int TT = T * nb;
	ctx->stats.m_tile = Mt; ctx->stats.k_tile = Kc; ctx->stats.n_tile = Nc;
	ctx->stats.tasks += TT;

	size_t a_chunk = (size_t)Mp * Kc, b_tile = (size_t)Nc * Kc, c_tile = (size_t)Mp * Nc;
	J->a_bat = a_chunk * nk; J->b_bat = b_tile * nk * nn; J->c_bat = c_tile * nk * nn;
	size_t a_bytes = J->a_bat * nb * ib, b_bytes = J->b_bat * nb * ib, c_bytes = J->c_bat * nb * ob;
	if (wc && !wc->packed) {
		if (wc->buf.ptr && wc->buf.size >= b_bytes) {}        /* repacking in place */
		else {
			if (wc->buf.ptr) { ctx->wc_bytes -= wc->buf.size; buf_free(ctx, &wc->buf); }
			wc = wc_alloc(ctx, wc, b_bytes);
		}
	}
	if (buf_ensure(ctx, &ctx->a, a_bytes, dflags) ||
	    (!wc && buf_ensure(ctx, &ctx->b, b_bytes, dflags)) ||
	    buf_ensure(ctx, &ctx->c, c_bytes, dflags) ||
	    buf_ensure(ctx, &ctx->regcmd, (size_t)TT * REGCMD_SLOTS * 8, dflags) ||
	    buf_ensure(ctx, &ctx->tasks, (size_t)TT * sizeof(struct rknpu_task), dflags | RKNPU_MEM_KERNEL_MAPPING))
		return -1;

	J->Mp = Mp; J->Kc = Kc; J->Nc = Nc; J->nk = nk; J->nn = nn;
	J->ap = ctx->a.ptr; J->bp = wc ? wc->buf.ptr : ctx->b.ptr; J->cp = ctx->c.ptr;
	const uint64_t b_dma = wc ? wc->buf.dma : ctx->b.dma;
	const int pack_b = J->B && !(wc && wc->packed);
	/* ReLU in the DPU when nothing is added after the NPU's own output */
	J->relu_dpu = J->relu && !J->bias && nk == 1 && !J->accumulate && dt->out_prec != PREC_FP16;
	J->a_chunk = a_chunk; J->b_tile = b_tile; J->c_tile = c_tile;
	J->nblk = ceil_div(Mp, 16);

	/* Pipelining (one GEMM, no batch, no accumulation): split the M tiles into waves; pack wave w+1 while the
	 * NPU runs wave w, and unpack wave w-1 meanwhile. Wave boundaries fall on 16-row pack blocks. */
	int W = 1, wtiles = nm;
	if (ctx->pipeline && nb == 1 && !J->accumulate && J->A && nm >= 2 &&
	    (long)M * K + (long)M * N >= (long)ctx->pipeline_min) {
		int step = 1;
		while ((step * Mt) % 16) step++;
		int want = nm < ctx->pipeline ? nm : ctx->pipeline;
		wtiles = round_up(ceil_div(nm, want), step);
		W = ceil_div(nm, wtiles);
		if (W < 2) { W = 1; wtiles = nm; }
	}
	ctx->stats.waves = W;
	J->hmax_p = &J->hmax;
	J->out_bad_p = &J->out_bad;
	J->check_out = ctx->check_finite;
	J->out_bad = 0;
	const int checked = J->cv != CV_I8;      /* int8 front end scans its operands for the quantization scales */

	double t0 = now_us();
	if (J->A && W == 1) {
		J->pack_inner = pack_a_range;
		J->hmax = 0;
		pfor_batched(ctx, J, nk * J->nblk, 4, checked ? pack_checked_a : pack_a_range);
		if (checked && (J->opt_a ? !f16_range_ok(J->hmax) : ctx->check_finite && packed_nonfinite(J->cv, J->hmax))) {
			/* outside the comfortable fp16 range at scale 1 (or inf / NaN): scan the source, scale, pack again
			 * (unless it really is all zeros) */
			float amax = amax_all(ctx, J, M, amax_a_rows);
			J->amax_part = NULL;
			if (ctx->check_finite && !isfinite(amax)) goto nonfinite;
			if (J->opt_a && amax != 0.f) {
				J->a_scale = pow2_scale(amax);
				pfor_batched(ctx, J, nk * J->nblk, 4, pack_a_range);
			}
		}
	}
	if (pack_b) {
		range_fn pb = pack_b_range;
		if (J->bg) pb = pack_b_gather_range;
		else if (J->cv != CV_I8 && G == 16) pb = pack_b16_range;
		else if (J->cv == CV_I8 && G == 32) pb = pack_b_i8_range;
		J->pack_inner = pb;
		J->hmax = 0;
		pfor_batched(ctx, J, nk * nn * (Nc / G), 1, checked ? pack_checked_b : pb);
		if (checked && (J->opt_b ? !f16_range_ok(J->hmax) : ctx->check_finite && packed_nonfinite(J->cv, J->hmax))) {
			float amax = amax_all(ctx, J, N, amax_b_cols);
			J->amax_part = NULL;
			if (ctx->check_finite && !isfinite(amax)) {
				if (wc) rk_wcache_drop(ctx, wc->key);
				goto nonfinite;
			}
			if (J->opt_b && amax != 0.f) {
				J->b_scale = pow2_scale(amax);
				pfor_batched(ctx, J, nk * nn * (Nc / G), 1, pb);
			}
		}
		if (wc) wc->scale = J->b_scale;
	}
	if ((J->opt_a || J->opt_b) && W == 1) J->out_mul = 1.f / (J->a_scale * J->b_scale);
	ctx->stats.pack_us += now_us() - t0;
	if (W == 1) buf_sync(ctx, &ctx->a, a_bytes, RKNPU_MEM_SYNC_TO_DEVICE);
	if (pack_b) {
		buf_sync(ctx, wc ? &wc->buf : &ctx->b, b_bytes, RKNPU_MEM_SYNC_TO_DEVICE);
		if (wc) {
			wc->packed = 1;
			wc->layout[0] = Kc; wc->layout[1] = Nc; wc->layout[2] = nk; wc->layout[3] = nn;
		}
	} else if (wc) {
		ctx->stats.cache_hits++;
	}

	/* register streams: task order (j, c, i) so consecutive tasks share weights */
	uint64_t *rc = ctx->regcmd.ptr;
	struct rknpu_task *tk = ctx->tasks.ptr;
	int cores = ctx->mode == 2 ? 3 : 1;
	int per_submit = ctx->mode == 0 ? 1 : PC_TASK_LIMIT;
	/* wave w covers tiles [w*wtiles, min(nm, (w+1)*wtiles)); its tasks are contiguous, ordered (j, c, i) */
	int wstart[65];
	wstart[0] = 0;
	for (int w = 0; w < W; w++) {
		int i0 = w * wtiles, i1 = i0 + wtiles < nm ? i0 + wtiles : nm;
		wstart[w + 1] = wstart[w] + (i1 - i0) * nk * nn * (W == 1 ? nb : 1);
	}
	for (int t = 0; t < TT; t++) {
		int bb, i, jc;
		int w = 0;
		while (t >= wstart[w + 1]) w++;
		if (W == 1) {
			bb = t / T;
			int tl = t % T;
			i = tl % nm; jc = tl / nm;
		} else {
			int i0 = w * wtiles, ni = (nm - i0 < wtiles ? nm - i0 : wtiles), tl = t - wstart[w];
			bb = 0; i = i0 + tl % ni; jc = tl / ni;
		}
		int j = jc / nn;
		int sub_start = wstart[w] + ((t - wstart[w]) / per_submit) * per_submit;
		int sub_count = wstart[w + 1] - sub_start < per_submit ? wstart[w + 1] - sub_start : per_submit;
		int first = 0, last = 0;
		if (ctx->mode == 0) first = last = 1;
		else if (cores == 1 || sub_count < 3) { first = t == sub_start; last = t == sub_start + sub_count - 1; }
		else {
			int base = sub_start;
			for (int cc = 0; cc < 3; cc++) {
				int n = sub_count / 3 + (cc < sub_count % 3);
				if (t == base) first = 1;
				if (t == base + n - 1) last = 1;
				base += n;
			}
		}
		task_desc d = {
			.dt = dt, .m = Mt, .k = Kc, .n = Nc, .grains = Mt + 1, .dbanks = dbanks, .wbanks = wbanks,
			.reuse = ctx->reuse && weights_fit && !first && i > (W == 1 ? 0 : (i / wtiles) * wtiles),
			.in_dma = (uint32_t)(ctx->a.dma + ((size_t)bb * J->a_bat + (size_t)j * a_chunk + (size_t)i * Mt * Kc) * ib),
			.w_dma = (uint32_t)(b_dma + ((size_t)bb * J->b_bat + (size_t)jc * b_tile) * ib),
			.out_dma = (uint32_t)(ctx->c.dma + ((size_t)bb * J->c_bat + (size_t)jc * c_tile + (size_t)i * Mt * Nc) * ob),
			.next_dma = last ? 0 : (uint32_t)(ctx->regcmd.dma + (size_t)(t + 1) * REGCMD_SLOTS * 8),
			.relu = J->relu_dpu,
		};
		emit_task(rc + (size_t)t * REGCMD_SLOTS, &d);
		struct rknpu_task td = {
			.flags = 0, .op_idx = 0, .enable_mask = 0xd, .int_mask = 0x300, .int_clear = 0x1ffff,
			.int_status = 0, .regcfg_amount = REGCFG_AMOUNT, .regcfg_offset = 0,
			.regcmd_addr = ctx->regcmd.dma + (size_t)t * REGCMD_SLOTS * 8,
		};
		tk[t] = td;
	}
	buf_sync(ctx, &ctx->regcmd, (size_t)TT * REGCMD_SLOTS * 8, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->tasks, (size_t)TT * sizeof(struct rknpu_task), RKNPU_MEM_SYNC_TO_DEVICE);

	if (W == 1) {
		npu_lock(ctx);
		for (int s = 0; s < TT; s += per_submit) {
			int cnt = TT - s < per_submit ? TT - s : per_submit;
			if (submit(ctx, s, cnt, (cores == 3 && cnt >= 3) ? 3 : 1) < 0) { npu_unlock(ctx); return -1; }
		}
		npu_unlock(ctx);

		buf_sync(ctx, &ctx->c, c_bytes, RKNPU_MEM_SYNC_FROM_DEVICE);
		if (J->C) {
			t0 = now_us();
			pfor_batched(ctx, J, M, 64, unpack_range);
			ctx->stats.unpack_us += now_us() - t0;
			if (J->out_bad) ctx->stats.out_nonfinite = 1;
		}
		return 0;
	}

	/* ---- pipelined waves ---- */
	float wmul[64];
	sub_thread S = { .ctx = ctx, .per_submit = per_submit, .cores = cores };
	int running = 0, prc = 0;
	double tp = 0, tu = 0;
	npu_lock(ctx);
	for (int w = 0; w <= W && !prc; w++) {
		if (w < W) {
			/* pack wave w */
			int r0 = w * wtiles * Mt, r1 = (w + 1) * wtiles * Mt < Mp ? (w + 1) * wtiles * Mt : Mp;
			int b0 = r0 / 16, nbk = ceil_div(r1, 16) - b0;
			t0 = now_us();
			float sc_save = J->a_scale;
			J->pack_inner = pack_a_range;
			J->hmax = 0;
			for (int j = 0; j < nk; j++)
				parallel_for_off(ctx, j * J->nblk + b0, nbk, 4, checked ? pack_checked_a : pack_a_range, J);
			if (checked && ctx->check_finite && !J->opt_a && packed_nonfinite(J->cv, J->hmax)) {
				float amax = amax_all(ctx, J, M, amax_a_rows);
				J->amax_part = NULL;
				if (!isfinite(amax)) { prc = RK_ERR_NONFINITE; break; }
			}
			if (checked && J->opt_a) {
				if (!f16_range_ok(J->hmax)) {
					int rr1 = r1 < M ? r1 : M;
					float amax = 0.f;
					if (rr1 > r0) {
						J->row_lo = r0; J->row_hi = rr1;
						J->amax_part = scratch(ctx, 0, (size_t)M);
						parallel_for(ctx, ceil_div(rr1 - r0, 64), 1, amax_a_rows, J);
						for (int m = r0; m < rr1; m++)
							if (!(J->amax_part[m] <= amax)) amax = J->amax_part[m];       /* keeps a NaN */
						J->row_lo = J->row_hi = 0; J->amax_part = NULL;
					}
					if (ctx->check_finite && !isfinite(amax)) { prc = RK_ERR_NONFINITE; break; }
					if (amax != 0.f) {
						J->a_scale = pow2_scale(amax);
						for (int j = 0; j < nk; j++) parallel_for_off(ctx, j * J->nblk + b0, nbk, 4, pack_a_range, J);
					}
				}
			}
			wmul[w] = J->opt_a || J->opt_b ? 1.f / (J->a_scale * J->b_scale) : J->out_mul;
			J->a_scale = sc_save;
			for (int j = 0; j < nk; j++)
				buf_sync_range(ctx, &ctx->a, ((size_t)j * a_chunk + (size_t)r0 * Kc) * ib, (size_t)(r1 - r0) * Kc * ib,
				               RKNPU_MEM_SYNC_TO_DEVICE);
			tp += now_us() - t0;
		}
		if (running) { pthread_join(S.th, NULL); running = 0; if (S.rc) { prc = -1; break; } }
		if (w < W) {
			S.start = wstart[w]; S.count = wstart[w + 1] - wstart[w];
			if (pthread_create(&S.th, NULL, sub_thread_main, &S)) { sub_thread_main(&S); if (S.rc) { prc = -1; break; } }
			else running = 1;
		}
		if (w > 0 && J->C) {
			/* unpack wave w-1 while the NPU runs wave w */
			int u = w - 1, r0 = u * wtiles * Mt, r1 = (u + 1) * wtiles * Mt;
			if (r1 > M) r1 = M;
			t0 = now_us();
			for (int jc = 0; jc < nk * nn; jc++)
				buf_sync_range(ctx, &ctx->c, ((size_t)jc * c_tile + (size_t)r0 * Nc) * ob, (size_t)(r1 - r0) * Nc * ob,
				               RKNPU_MEM_SYNC_FROM_DEVICE);
			J->out_mul = wmul[u];
			if (r1 > r0) parallel_for_off(ctx, r0, r1 - r0, 64, unpack_range, J);
			tu += now_us() - t0;
		}
	}
	if (running) { pthread_join(S.th, NULL); if (S.rc && !prc) prc = -1; }
	npu_unlock(ctx);
	ctx->stats.pack_us += tp;
	ctx->stats.unpack_us += tu;
	if (J->out_bad) ctx->stats.out_nonfinite = 1;
	return prc;
nonfinite:
	ctx->stats.pack_us += now_us() - t0;
	set_err(ctx, "non-finite input");
	return RK_ERR_NONFINITE;
}

/* ------------------------------------------------------------------------------------
 * Precision front-ends
 * ---------------------------------------------------------------------------------- */
static float *scratch(rk_ctx *ctx, int which, size_t n) {
	if (ctx->scr_n[which] < n) {
		free(ctx->scr[which]);
		ctx->scr[which] = malloc(n * sizeof(float));
		ctx->scr_n[which] = ctx->scr[which] ? n : 0;
	}
	return ctx->scr[which];
}

/* per-row (or per-column) max-abs for every batch element into amax_part[batch][rows] */
static float amax_all(rk_ctx *ctx, job_t *J, int rows, range_fn fn) {
	int nb = J->batch > 1 ? J->batch : 1;
	J->amax_part = scratch(ctx, 0, (size_t)rows * nb);
	J->part_stride = rows;
	/* items are 64-row blocks; the scan functions index amax_part by row */
	pfor_batched(ctx, J, ceil_div(rows, 64), 1, fn);
	uint32_t mx = 0;             /* compare bit patterns: a float comparison would silently drop a NaN */
	for (size_t i = 0; i < (size_t)rows * nb; i++) { uint32_t a = absbits(J->amax_part[i]); mx = a > mx ? a : mx; }
	return bitsf(mx);
}

/* split x*s into hi = fp16(x*s) and lo = fp16((x*s - hi) * 2^11); both are written as fp16, which the fp16
 * packers then copy as they are */
static inline void split8(const float *in, uint16_t *hi, uint16_t *lo, float sc) {
	float32x4_t a = vmulq_n_f32(vld1q_f32(in), sc), b = vmulq_n_f32(vld1q_f32(in + 4), sc);
	float16x4_t ha = vcvt_f16_f32(a), hb = vcvt_f16_f32(b);
	float16x4_t la = vcvt_f16_f32(vmulq_n_f32(vsubq_f32(a, vcvt_f32_f16(ha)), 2048.f));
	float16x4_t lb = vcvt_f16_f32(vmulq_n_f32(vsubq_f32(b, vcvt_f32_f16(hb)), 2048.f));
	vst1q_u16(hi, vreinterpretq_u16_f16(vcombine_f16(ha, hb)));
	vst1q_u16(lo, vreinterpretq_u16_f16(vcombine_f16(la, lb)));
}
/* split n elements p[off + i*stride] */
static void split_run(const void *p, int64_t off, int64_t stride, int t, int n, float sc, uint16_t *hi, uint16_t *lo) {
	int i = 0;
	float tmp[8];
	for (; i < n; i += 8) {
		const int c = n - i < 8 ? n - i : 8;
		const float *in = tmp;
		if (stride == 1 && t == RK_SRC_F32 && c == 8) in = (const float *)p + off + i;
		else for (int j = 0; j < 8; j++) tmp[j] = j < c ? ld_el(p, off + (int64_t)(i + j) * stride, t) : 0.f;
		if (c == 8) split8(in, hi + i, lo + i, sc);
		else {
			uint16_t h8[8], l8[8];
			split8(in, h8, l8, sc);
			memcpy(hi + i, h8, (size_t)c * 2);
			memcpy(lo + i, l8, (size_t)c * 2);
		}
	}
}
typedef struct { const job_t *J; uint16_t *dst; } split_job;
static void split_a_range(void *v, int b, int e) {
	split_job *S = v;   /* destination [M][2K]: hi then lo */
	const job_t *J = S->J;
	for (int m = b; m < e; m++) {
		uint16_t *d = S->dst + (size_t)m * 2 * J->K;
		split_run(J->A, (int64_t)m * J->sa_m, J->sa_k, J->at, J->K, J->a_scale, d, d + J->K);
	}
}
static void split_b_range(void *v, int b, int e) {
	split_job *S = v;   /* destination [2K][N]: rows 0..K-1 = lo, rows K..2K-1 = hi */
	const job_t *J = S->J;
	for (int k = b; k < e; k++)
		split_run(J->B, (int64_t)k * J->sb_k, J->sb_n, J->bt, J->N, J->b_scale,
		          S->dst + (size_t)(J->K + k) * J->N, S->dst + (size_t)k * J->N);
}

static int gemm_front(rk_ctx *ctx, int prec, int batch, int M, int N, int K,
                      const void *A, int64_t sa_b, int64_t sa_m, int64_t sa_k,
                      const void *B, int64_t sb_b, int64_t sb_k, int64_t sb_n,
                      float *C, int64_t sc_b, int64_t ldc, int accumulate) {
	job_t J = {
		.A = A, .B = B, .at = ctx->src_a, .bt = ctx->src_b, .sa_m = sa_m, .sa_k = sa_k, .sb_k = sb_k, .sb_n = sb_n,
		.M = M, .N = N, .K = K, .C = C, .ldc = ldc, .accumulate = accumulate,
		.a_scale = 1.f, .b_scale = 1.f, .out_mul = 1.f,
		.batch = batch, .sa_b = sa_b, .sb_b = sb_b, .sc_b = sc_b,
		.bias = ctx->epi_bias, .relu = ctx->epi_relu, .bg = ctx->bg_on ? &ctx->bg : NULL,
	};
	int r = -1;
	double t0;
	if (J.bg && prec != RK_PREC_FP16 && prec != RK_PREC_BF16) {
		set_err(ctx, "implicit im2col supports fp16 / bf16 only");
		return -1;
	}
	if (J.bg && J.bt != RK_SRC_F32) {
		set_err(ctx, "implicit im2col needs an fp32 x");
		return -1;
	}
	if (J.bg && (K != J.bg->oh * J.bg->ow || N != J.bg->C * J.bg->kh * J.bg->kw)) {
		set_err(ctx, "implicit im2col: shape mismatch");
		return -1;
	}
	/* packed-weight cache: B is the cached operand (single GEMM, single-pass precisions) */
	const int wd[2] = { K, N };
	struct wc_entry *hit = NULL, *fresh = NULL;
	if (ctx->wc_key && batch == 1 && prec != RK_PREC_FP16X3) {
		hit = wc_find(ctx, 1, prec, wd, 2);
		if (hit && !hit->packed) { rk_wcache_drop(ctx, hit->key); hit = NULL; }
	}
	switch (prec) {
	case RK_PREC_FP16:
	case RK_PREC_BF16:
	case RK_PREC_FP16_OUT16:
		J.dt = prec == RK_PREC_BF16 ? &DT_BF16_F32 : prec == RK_PREC_FP16 ? &DT_F16_F32 : &DT_F16_F16;
		J.cv = prec == RK_PREC_BF16 ? CV_BF16 : CV_F16;
		if (prec == RK_PREC_FP16 && ctx->autoscale == 1) {
			/* exact power-of-two scaling keeps both operands inside fp16 range */
			t0 = now_us();
			J.a_scale = pow2_scale(amax_all(ctx, &J, M, amax_a_rows));
			J.b_scale = hit ? hit->scale : pow2_scale(amax_all(ctx, &J, N, amax_b_cols));
			J.out_mul = 1.f / (J.a_scale * J.b_scale);
			J.amax_part = NULL;
			ctx->stats.pack_us += now_us() - t0;
			/* the scans above dropped nothing: a non-finite operand gives scale 1 and shows in the packed data */
		} else if (prec == RK_PREC_FP16 && ctx->autoscale >= 2) {
			/* optimistic: pack at scale 1 and check the packed fp16 range (half the bytes of a scan of the
			 * fp32 source); only operands outside [2^-10, 65504] get scanned and packed again with a
			 * power-of-two scale. Same results as autoscale 1 whenever no rescale is needed. */
			J.b_scale = hit ? hit->scale : 1.f;
			J.opt_a = 1;
			J.opt_b = !hit;
		}
		if (!hit && ctx->wc_key && batch == 1) {
			fresh = wc_new(ctx, 1, prec, wd, 2,
			               (size_t)round_up(K, 32) * (N >= 384 ? round_up(round_up(N, 16), 48) : round_up(N, 32)) * 2);
			if (fresh) fresh->scale = J.b_scale;
		}
		J.wc = hit ? hit : fresh;
		r = gemm_engine(ctx, &J);
		break;
	case RK_PREC_INT8: {
		/* symmetric per-row (A) / per-column (B) quantization, exact int32 accumulation */
		J.dt = &DT_I8_I32;
		J.cv = CV_I8;
		t0 = now_us();
		size_t RA = (size_t)M * batch, CB = (size_t)N * batch;
		float *ra = scratch(ctx, 1, RA), *cb = scratch(ctx, 2, 2 * CB);
		if (!ra || !cb) { set_err(ctx, "out of memory"); return -1; }
		if (!isfinite(amax_all(ctx, &J, M, amax_a_rows)) && ctx->check_finite) {
			set_err(ctx, "non-finite input");
			return RK_ERR_NONFINITE;
		}
		for (size_t m = 0; m < RA; m++) ra[m] = J.amax_part[m] > 0.f ? 127.f / J.amax_part[m] : 1.f;
		if (hit) {
			memcpy(cb, hit->col, 2 * CB * sizeof(float));
		} else {
			if (!isfinite(amax_all(ctx, &J, N, amax_b_cols)) && ctx->check_finite) {
				set_err(ctx, "non-finite input");
				return RK_ERR_NONFINITE;
			}
			for (size_t n = 0; n < CB; n++) {
				cb[n] = J.amax_part[n] > 0.f ? 127.f / J.amax_part[n] : 1.f;
				cb[CB + n] = 1.f / cb[n];
			}
			if (ctx->wc_key && batch == 1) {
				fresh = wc_new(ctx, 1, prec, wd, 2, (size_t)round_up(K, 32) * round_up(N, 32));
				if (fresh && (fresh->col = malloc(2 * CB * sizeof(float))))
					memcpy(fresh->col, cb, 2 * CB * sizeof(float));
				else if (fresh) { rk_wcache_drop(ctx, fresh->key); fresh = NULL; }
			}
		}
		J.wc = hit ? hit : fresh;
		J.a_row = ra;
		J.b_col = cb;
		J.b_inv = cb + CB;
		J.amax_part = NULL;
		ctx->stats.pack_us += now_us() - t0;
		r = gemm_engine(ctx, &J);
		break;
	}
	case RK_PREC_FP16X3: {
		if (batch > 1) {   /* one batch element at a time */
			r = 0;
			for (int bb = 0; bb < batch && !r; bb++)
				r = gemm_front(ctx, prec, 1, M, N, K, eptr(A, bb * sa_b, ctx->src_a), 0, sa_m, sa_k,
				               eptr(B, bb * sb_b, ctx->src_b), 0, sb_k, sb_n, C + bb * sc_b, 0, ldc, accumulate);
			break;
		}
		J.batch = 1;
		/* C = Ah*Bh + 2^-11 * (Ah*Bl' + Al'*Bh): two NPU GEMMs, ~fp32 accuracy */
		t0 = now_us();
		const float amx_a = amax_all(ctx, &J, M, amax_a_rows);
		const float amx_b = amax_all(ctx, &J, N, amax_b_cols);
		if (ctx->check_finite && (!isfinite(amx_a) || !isfinite(amx_b))) {
			set_err(ctx, "non-finite input");
			return RK_ERR_NONFINITE;
		}
		float sa = pow2_scale(amx_a), sb = pow2_scale(amx_b);
		/* fp16 hi / lo parts (two bytes per element each) in the float scratch buffers */
		uint16_t *A2 = (uint16_t *)scratch(ctx, 1, (size_t)M * K);
		uint16_t *B2 = (uint16_t *)scratch(ctx, 2, (size_t)K * N);
		if (!A2 || !B2) { set_err(ctx, "out of memory"); return -1; }
		job_t S = J;
		S.a_scale = sa; S.b_scale = sb;
		split_job SA = { &S, A2 }, SB = { &S, B2 };
		parallel_for(ctx, M, 8, split_a_range, &SA);
		parallel_for(ctx, K, 8, split_b_range, &SB);
		ctx->stats.pack_us += now_us() - t0;
		J.amax_part = NULL;
		/* pass 1: Ah (first K columns of A2) x Bh (rows K..2K-1 of B2) */
		job_t P = J;
		P.bias = NULL; P.relu = 0;
		P.dt = &DT_F16_F32; P.cv = CV_F16;
		P.at = P.bt = RK_SRC_F16;
		P.A = A2; P.sa_m = 2 * K; P.sa_k = 1;
		P.B = B2 + (size_t)K * N; P.sb_k = N; P.sb_n = 1;
		P.out_mul = 1.f / (sa * sb);
		r = gemm_engine(ctx, &P);
		if (r) break;
		/* pass 2: [Ah | Al'] x [Bl' ; Bh] over 2K, scaled by 2^-11 and added */
		job_t Q = J;
		Q.dt = &DT_F16_F32; Q.cv = CV_F16;
		Q.at = Q.bt = RK_SRC_F16;
		Q.A = A2; Q.sa_m = 2 * K; Q.sa_k = 1; Q.K = 2 * K;
		Q.B = B2; Q.sb_k = N; Q.sb_n = 1;
		Q.out_mul = 1.f / (2048.f * sa * sb);
		Q.accumulate = 1;
		r = gemm_engine(ctx, &Q);
		break;
	}
	default:
		set_err(ctx, "unknown precision %d", prec);
		return -1;
	}
	return r;
}

/* Split calls whose NPU buffers would exceed max_buf: batch halves first, then row bands. */
static int gemm_split(rk_ctx *ctx, int prec, int batch, int M, int N, int K,
                      const void *A, int64_t sa_b, int64_t sa_m, int64_t sa_k,
                      const void *B, int64_t sb_b, int64_t sb_k, int64_t sb_n,
                      float *C, int64_t sc_b, int64_t ldc, int accumulate) {
	size_t Kp = (size_t)round_up(K, 32), Np = (size_t)round_up(N, 32), Mp = (size_t)round_up(M, 4);
	size_t need = (size_t)batch * (Mp * Kp * 2 + Np * Kp * 2 + Mp * Np * 4);
	if (prec == RK_PREC_FP16X3) need *= 2;
	if (need > ctx->max_buf && batch > 1) {
		int b1 = batch / 2;
		int r = gemm_split(ctx, prec, b1, M, N, K, A, sa_b, sa_m, sa_k, B, sb_b, sb_k, sb_n, C, sc_b, ldc, accumulate);
		if (r) return r;
		return gemm_split(ctx, prec, batch - b1, M, N, K, eptr(A, b1 * sa_b, ctx->src_a), sa_b, sa_m, sa_k,
		                  eptr(B, b1 * sb_b, ctx->src_b), sb_b, sb_k, sb_n, C + b1 * sc_b, sc_b, ldc, accumulate);
	}
	if (need > ctx->max_buf && M > 64) {
		int m1 = (M / 2 + 3) & ~3;
		int r = gemm_split(ctx, prec, batch, m1, N, K, A, sa_b, sa_m, sa_k, B, sb_b, sb_k, sb_n, C, sc_b, ldc, accumulate);
		if (r) return r;
		return gemm_split(ctx, prec, batch, M - m1, N, K, eptr(A, (int64_t)m1 * sa_m, ctx->src_a), sa_b, sa_m, sa_k, B, sb_b, sb_k, sb_n,
		                  C + (int64_t)m1 * ldc, sc_b, ldc, accumulate);
	}
	return gemm_front(ctx, prec, batch, M, N, K, A, sa_b, sa_m, sa_k, B, sb_b, sb_k, sb_n, C, sc_b, ldc, accumulate);
}

int rk_gemm_batched(rk_ctx *ctx, int prec, int batch, int M, int N, int K,
                    const float *A, int64_t sa_b, int64_t sa_m, int64_t sa_k,
                    const float *B, int64_t sb_b, int64_t sb_k, int64_t sb_n,
                    float *C, int64_t sc_b, int64_t ldc, int accumulate) {
	double t_start = now_us();
	memset(&ctx->stats, 0, sizeof(ctx->stats));
	if (M <= 0 || N <= 0 || K <= 0 || batch <= 0) { set_err(ctx, "bad shape"); return -1; }
	int r = gemm_split(ctx, prec, batch, M, N, K, A, sa_b, sa_m, sa_k, B, sb_b, sb_k, sb_n, C, sc_b, ldc, accumulate);
	ctx->stats.total_us = now_us() - t_start;
	return r;
}

int rk_gemm_ex(rk_ctx *ctx, int prec, int M, int N, int K,
               const float *A, int64_t sa_m, int64_t sa_k,
               const float *B, int64_t sb_k, int64_t sb_n,
               float *C, int64_t ldc, int accumulate) {
	return rk_gemm_batched(ctx, prec, 1, M, N, K, A, 0, sa_m, sa_k, B, 0, sb_k, sb_n, C, 0, ldc, accumulate);
}


int rk_gemm_f32(rk_ctx *ctx, int M, int N, int K,
                const float *A, int64_t sa_m, int64_t sa_k,
                const float *B, int64_t sb_k, int64_t sb_n,
                float *C, int64_t ldc, int accumulate) {
	return rk_gemm_ex(ctx, RK_PREC_FP16, M, N, K, A, sa_m, sa_k, B, sb_k, sb_n, C, ldc, accumulate);
}

/* ------------------------------------------------------------------------------------
 * Raw probe: one task with caller-chosen precision codes and pre-laid-out bytes.
 * ---------------------------------------------------------------------------------- */
int rk_probe_raw(rk_ctx *ctx, const rk_probe_cfg *cfg, int M, int N, int K,
                 const void *a_rows, const void *w_bytes, void *c_rows) {
	dtype_t dt = { cfg->in_prec, cfg->proc_prec, cfg->out_prec, cfg->in_bytes, cfg->out_bytes,
	               cfg->kgroup, cfg->qd_en, cfg->bs_ow, cfg->cvt_scale, cfg->cvt_shift, cfg->surf_add };
	size_t a_bytes = (size_t)M * K * dt.in_bytes, w_bytes_n = (size_t)N * K * dt.in_bytes;
	size_t c_bytes = (size_t)M * N * dt.out_bytes;
	uint32_t dflags = MEM_FLAG_400 | RKNPU_MEM_CACHEABLE | RKNPU_MEM_NON_CONTIGUOUS;
	if (buf_ensure(ctx, &ctx->a, a_bytes, dflags) || buf_ensure(ctx, &ctx->b, w_bytes_n, dflags) ||
	    buf_ensure(ctx, &ctx->c, c_bytes, dflags) || buf_ensure(ctx, &ctx->regcmd, REGCMD_SLOTS * 8, dflags) ||
	    buf_ensure(ctx, &ctx->tasks, sizeof(struct rknpu_task), dflags | RKNPU_MEM_KERNEL_MAPPING))
		return -1;
	memcpy(ctx->a.ptr, a_rows, a_bytes);
	memcpy(ctx->b.ptr, w_bytes, w_bytes_n);
	memset(ctx->c.ptr, 0x7f, c_bytes);   /* poison, so "not written" is visible */
	buf_sync(ctx, &ctx->a, a_bytes, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->b, w_bytes_n, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->c, c_bytes, RKNPU_MEM_SYNC_TO_DEVICE);
	int dbanks = ceil_div((M + 1) * K * dt.in_bytes, CBUF_BANK_SIZE);
	task_desc d = { .dt = &dt, .m = M, .k = K, .n = N, .grains = M + 1, .dbanks = dbanks,
	                .wbanks = CBUF_BANKS - dbanks, .reuse = 0, .in_dma = (uint32_t)ctx->a.dma,
	                .w_dma = (uint32_t)ctx->b.dma, .out_dma = (uint32_t)ctx->c.dma, .next_dma = 0 };
	emit_task(ctx->regcmd.ptr, &d);
	struct rknpu_task td = { .enable_mask = 0xd, .int_mask = 0x300, .int_clear = 0x1ffff,
	                         .regcfg_amount = REGCFG_AMOUNT, .regcmd_addr = ctx->regcmd.dma };
	*(struct rknpu_task *)ctx->tasks.ptr = td;
	buf_sync(ctx, &ctx->regcmd, REGCMD_SLOTS * 8, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->tasks, sizeof(td), RKNPU_MEM_SYNC_TO_DEVICE);
	if (submit(ctx, 0, 1, 1) < 0) return -1;
	buf_sync(ctx, &ctx->c, c_bytes, RKNPU_MEM_SYNC_FROM_DEVICE);
	memcpy(c_rows, ctx->c.ptr, c_bytes);
	return 0;
}

/* ------------------------------------------------------------------------------------
 * Raw convolution probe: one task, NHWC fp16 input (whole image), caller-laid-out
 * weights, NHWC fp32 output. Used to work out the convolution register programming.
 * ---------------------------------------------------------------------------------- */
int rk_conv_raw(rk_ctx *ctx, const rk_conv_cfg *c, const void *in_nhwc, const void *w_bytes, void *out_nhwc) {
	dtype_t dtv = c->out16 ? DT_F16_F16 : DT_F16_F32;
	if (c->out16 && c->surf_add > 0) dtv.surf_add = c->surf_add;
	const dtype_t *dt = &dtv;
	/* c->c must be a multiple of 8 (fp16 atoms), c->n a multiple of 16 */
	size_t in_b = (size_t)c->h * c->w * c->c * 2, w_b = (size_t)(c->dw ? 1 : c->n) * c->kh * c->kw * c->c * 2;
	size_t out_b = (size_t)c->oh * c->ow * c->n * (c->out16 ? 2 : 4);
	uint32_t dflags = MEM_FLAG_400 | RKNPU_MEM_CACHEABLE | RKNPU_MEM_NON_CONTIGUOUS;
	if (buf_ensure(ctx, &ctx->a, in_b, dflags) || buf_ensure(ctx, &ctx->b, w_b, dflags) ||
	    buf_ensure(ctx, &ctx->c, out_b, dflags) || buf_ensure(ctx, &ctx->regcmd, REGCMD_SLOTS * 8, dflags) ||
	    buf_ensure(ctx, &ctx->tasks, sizeof(struct rknpu_task), dflags | RKNPU_MEM_KERNEL_MAPPING))
		return -1;
	memcpy(ctx->a.ptr, in_nhwc, in_b);
	memcpy(ctx->b.ptr, w_bytes, w_b);
	memset(ctx->c.ptr, 0x7f, out_b);
	buf_sync(ctx, &ctx->a, in_b, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->b, w_b, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->c, out_b, RKNPU_MEM_SYNC_TO_DEVICE);
	int dbanks = c->dbanks > 0 ? c->dbanks : ceil_div((int)in_b + c->w * c->c * 2, CBUF_BANK_SIZE);
	int wbanks = CBUF_BANKS - dbanks;
	task_desc d = { .dt = dt, .m = c->h, .k = c->c, .n = c->n, .grains = c->grains > 0 ? c->grains : c->h + 1,
	                .dbanks = dbanks, .wbanks = wbanks, .reuse = 0, .in_dma = (uint32_t)ctx->a.dma,
	                .w_dma = (uint32_t)ctx->b.dma, .out_dma = (uint32_t)ctx->c.dma, .next_dma = 0,
	                .in_w = c->w, .in_h = c->h, .out_w = c->ow, .out_h = c->oh, .kw = c->kw, .kh = c->kh,
	                .sx = c->sx, .sy = c->sy, .pl = c->pl, .pt = c->pt, .nc1hwc2 = c->layout,
	                .dw = c->dw, .relu = c->relu };
	emit_task(ctx->regcmd.ptr, &d);
	struct rknpu_task td = { .enable_mask = 0xd, .int_mask = 0x300, .int_clear = 0x1ffff,
	                         .regcfg_amount = REGCFG_AMOUNT, .regcmd_addr = ctx->regcmd.dma };
	*(struct rknpu_task *)ctx->tasks.ptr = td;
	buf_sync(ctx, &ctx->regcmd, REGCMD_SLOTS * 8, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->tasks, sizeof(td), RKNPU_MEM_SYNC_TO_DEVICE);
	npu_lock(ctx);
	int r = submit(ctx, 0, 1, 1);
	npu_unlock(ctx);
	if (r < 0) return -1;
	buf_sync(ctx, &ctx->c, out_b, RKNPU_MEM_SYNC_FROM_DEVICE);
	memcpy(out_nhwc, ctx->c.ptr, out_b);
	return 0;
}

/* ------------------------------------------------------------------------------------
 * Native convolution: fp32 NCHW in/out, NC1HWC2 on the NPU
 * ---------------------------------------------------------------------------------- */
typedef struct {
	const void *x, *w;             /* elements of type xt / wt (RK_SRC_*) */
	int xt, wt;
	pack_fn pack_inner;
	uint32_t hmax;                 /* largest packed |16-bit pattern| of the current packing pass */
	int check_out;
	uint32_t out_bad;
	float *y;
	int N, C, H, W, O, kh, kw, oh, ow;
	int G, Cg, Og;                 /* groups, input / output channels per group */
	int Cp, Cc, nk, Op;
	f16 *xp, *wp;                  /* packed fp16 (or bf16 bits) */
	float *yp;
	int bf16;
	float xs, ws, out_mul;
	int accumulate;
	const float *bias;             /* epilogue: + bias[o] */
	int relu, relu_dpu;
	int out16;                     /* NPU wrote fp16 [Op/8][oh][ow][8] (nk == 1 only) */
	volatile int ovf;              /* an fp16 output was not finite: redo in fp32 */
	size_t x_img, x_chunk, w_chunk, y_img, y_chunk;   /* elements (per group) */
	size_t x_grp, w_grp, y_grp;                       /* elements per group */
} conv_job;

static inline uint16_t h16(conv_job *J, float v) {
	if (J->bf16) return f32_to_bf16(v);
	f16 h = (f16)v;
	uint16_t u;
	memcpy(&u, &h, 2);
	return u;
}

/* x: items (group, b, chunk j, c1 group of 8 channels) -> [C1][H][W][8] */
static void conv_pack_x(void *v, int b, int e) {
	conv_job *J = v;
	const int HW = J->H * J->W, g8 = J->Cc / 8, xt = J->xt;
	const float sc = J->bf16 ? 1.f : J->xs;
	for (int it = b; it < e; it++) {
		int c1 = it % g8, j = (it / g8) % J->nk, bb = (it / (g8 * J->nk)) % J->N, gr = it / (g8 * J->nk * J->N);
		uint16_t *d = (uint16_t *)J->xp + (size_t)gr * J->x_grp + (size_t)bb * J->x_img + (size_t)j * J->x_chunk +
		              (size_t)c1 * HW * 8;
		int c0 = j * J->Cc + c1 * 8;
		const int64_t plane = ((int64_t)bb * J->C + (int64_t)gr * J->Cg + c0) * HW;    /* first of 8 channels */
		int p0 = 0;
		if (c0 + 8 <= J->Cg) {
			/* NCHW -> [H][W][8]: 8 channel rows x 8 pixels transposed in registers */
			const void *src = eptr(J->x, plane, xt);
			for (; p0 + 8 <= HW; p0 += 8)
				tr8x8_cvt(eptr(src, p0, xt), HW, d + (size_t)p0 * 8, 8, sc, J->bf16, xt);
		}
		const int nch = J->Cg - c0 < 8 ? J->Cg - c0 : 8;
		for (int p = p0; p < HW; p++)
			for (int t = 0; t < 8; t++)
				d[(size_t)p * 8 + t] = t < nch ? h16(J, ld_el(J->x, plane + (int64_t)t * HW + p, xt) * sc) : 0;
	}
}

/* w (O, Cg, kh, kw): items (group, chunk j, 16-kernel group) -> [Cc/32][kh][kw][16][32].
 * Each kernel's Cc * kh * kw source values are contiguous: convert that run with NEON, then scatter the 16-bit
 * results (a plain copy for 1x1 kernels, LD2-LD4 for 2..4 taps). */
static void conv_pack_w(void *v, int b, int e) {
	conv_job *J = v;
	const int ng = J->Op / 16, khw = J->kh * J->kw, Cc = J->Cc;
	uint16_t stackbuf[2048], *tmp = stackbuf;
	if ((size_t)Cc * khw > 2048) tmp = malloc((size_t)Cc * khw * 2);
	for (int it = b; it < e; it++) {
		int og = it % ng, j = (it / ng) % J->nk, gr = it / (ng * J->nk);
		uint16_t *d = (uint16_t *)J->wp + (size_t)gr * J->w_grp + (size_t)j * J->w_chunk + (size_t)og * 16 * Cc * khw;
		const int c0 = j * Cc, cn = J->Cg - c0 < Cc ? (J->Cg - c0 > 0 ? J->Cg - c0 : 0) : Cc;
		for (int o2 = 0; o2 < 16; o2++) {
			const int o = og * 16 + o2;
			const int valid = o < J->Og ? cn : 0;
			if (tmp) {
				if (valid) cvt_run(tmp, J->w, (((int64_t)gr * J->Og + o) * J->Cg + c0) * khw, valid * khw, J->wt,
				                   J->bf16 ? 1.f : J->ws, J->bf16);
				if (valid < Cc) memset(tmp + (size_t)valid * khw, 0, (size_t)(Cc - valid) * khw * 2);
				for (int cb = 0; cb < Cc / 32; cb++) {
					const uint16_t *src = tmp + (size_t)cb * 32 * khw;
					uint16_t *out = d + (size_t)cb * khw * 16 * 32 + (size_t)o2 * 32;     /* + kk * 16 * 32 */
					if (khw == 1) {
						memcpy(out, src, 64);
					} else if (khw == 2) {
						for (int c = 0; c < 32; c += 8) {
							uint16x8x2_t q = vld2q_u16(src + (size_t)c * 2);
							for (int k = 0; k < 2; k++) vst1q_u16(out + (size_t)k * 512 + c, q.val[k]);
						}
					} else if (khw == 3) {
						for (int c = 0; c < 32; c += 8) {
							uint16x8x3_t q = vld3q_u16(src + (size_t)c * 3);
							for (int k = 0; k < 3; k++) vst1q_u16(out + (size_t)k * 512 + c, q.val[k]);
						}
					} else if (khw == 4) {
						for (int c = 0; c < 32; c += 8) {
							uint16x8x4_t q = vld4q_u16(src + (size_t)c * 4);
							for (int k = 0; k < 4; k++) vst1q_u16(out + (size_t)k * 512 + c, q.val[k]);
						}
					} else {
						for (int k = 0; k < khw; k++) {
							uint16_t *dk = out + (size_t)k * 512;
							for (int c = 0; c < 32; c++) dk[c] = src[(size_t)c * khw + k];
						}
					}
				}
			} else {
				for (int c = 0; c < Cc; c++)
					for (int k = 0; k < khw; k++)
						d[(size_t)(c / 32) * khw * 512 + (size_t)k * 512 + (size_t)o2 * 32 + c % 32] =
						    c < valid ? h16(J, ld_el(J->w, (((int64_t)gr * J->Og + o) * J->Cg + c0 + c) * khw + k, J->wt) * J->ws) : 0;
			}
		}
	}
	if (tmp != stackbuf) free(tmp);
}

/* packing wrappers that record the largest packed bit pattern (see pack_checked_a) */
static void conv_pack_x_checked(void *v, int b, int e) {
	conv_job *J = v;
	const int HW = J->H * J->W, g8 = J->Cc / 8;
	for (int it = b; it < e; it++) {
		conv_pack_x(J, it, it + 1);
		int c1 = it % g8, j = (it / g8) % J->nk, bb = (it / (g8 * J->nk)) % J->N, gr = it / (g8 * J->nk * J->N);
		const uint16_t *d = (const uint16_t *)J->xp + (size_t)gr * J->x_grp + (size_t)bb * J->x_img +
		                    (size_t)j * J->x_chunk + (size_t)c1 * HW * 8;
		atomic_max_u32(&J->hmax, blk_hmax(d, (size_t)HW * 8));
	}
}
static void conv_pack_w_checked(void *v, int b, int e) {
	conv_job *J = v;
	const int ng = J->Op / 16, khw = J->kh * J->kw;
	for (int it = b; it < e; it++) {
		conv_pack_w(J, it, it + 1);
		int og = it % ng, j = (it / ng) % J->nk, gr = it / (ng * J->nk);
		const uint16_t *d = (const uint16_t *)J->wp + (size_t)gr * J->w_grp + (size_t)j * J->w_chunk +
		                    (size_t)og * 16 * J->Cc * khw;
		atomic_max_u32(&J->hmax, blk_hmax(d, (size_t)16 * J->Cc * khw));
	}
}

/* y: items (b, o) -> NCHW plane, summing channel chunks; source [Op/4][oh][ow][4] per group */
static void conv_unpack_y(void *v, int b, int e) {
	conv_job *J = v;
	const int OHW = J->oh * J->ow;
	const int relu = J->relu && !J->relu_dpu;
	for (int it = b; it < e; it++) {
		int o = it % J->O, bb = it / J->O, gr = o / J->Og, ol = o % J->Og;
#if HAVE_NEON8
		if (J->out16) {
			const uint16_t *s16 = (const uint16_t *)J->yp + (size_t)gr * J->y_grp + (size_t)bb * J->y_img +
			                      (size_t)(ol / 8) * OHW * 8;
			if ((ol & 7) == 0 && ol + 8 <= J->Og && it + 8 <= e) {
				float *d[8];
				float32x4_t bias[8];
				for (int c = 0; c < 8; c++) {
					d[c] = J->y + ((size_t)bb * J->O + o + c) * OHW;
					bias[c] = vdupq_n_f32(J->bias ? J->bias[o + c] : 0.f);
				}
				const float32x4_t mul = vdupq_n_f32(J->out_mul), zero = vdupq_n_f32(0.f);
				uint32x4_t bad = vdupq_n_u32(0);
				int p = 0;
				for (; p + 4 <= OHW; p += 4) {
					uint16x8x4_t v = vld4q_u16(s16 + (size_t)p * 8);
					for (int j = 0; j < 4; j++) {
						uint16x8_t q = v.val[j];
						float32x4_t lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vuzp1q_u16(q, q))));
						float32x4_t hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vuzp2q_u16(q, q))));
						bad = vorrq_u32(bad, vmvnq_u32(vceqq_f32(vsubq_f32(lo, lo), zero)));   /* x - x != 0: inf or nan */
						bad = vorrq_u32(bad, vmvnq_u32(vceqq_f32(vsubq_f32(hi, hi), zero)));
						lo = vaddq_f32(vmulq_f32(lo, mul), bias[j]);
						hi = vaddq_f32(vmulq_f32(hi, mul), bias[j + 4]);
						if (relu) { lo = vmaxq_f32(lo, zero); hi = vmaxq_f32(hi, zero); }
						vst1q_f32(d[j] + p, lo);
						vst1q_f32(d[j + 4] + p, hi);
					}
				}
				for (; p < OHW; p++)
					for (int c = 0; c < 8; c++) {
						f16 hv; memcpy(&hv, &s16[(size_t)p * 8 + c], 2);
						float acc = (float)hv;
						if (!isfinite(acc)) J->ovf = 1;
						acc = acc * J->out_mul + (J->bias ? J->bias[o + c] : 0.f);
						if (relu && acc < 0.f) acc = 0.f;
						d[c][p] = acc;
					}
				if (vmaxvq_u32(bad)) J->ovf = 1;
				it += 7;
				continue;
			}
			float *d = J->y + ((size_t)bb * J->O + o) * OHW;
			const float bias = J->bias ? J->bias[o] : 0.f;
			for (int p = 0; p < OHW; p++) {
				f16 hv; memcpy(&hv, &s16[(size_t)p * 8 + (ol & 7)], 2);
				float acc = (float)hv;
				if (!isfinite(acc)) J->ovf = 1;
				acc = acc * J->out_mul + bias;
				if (relu && acc < 0.f) acc = 0.f;
				d[p] = acc;
			}
			continue;
		}
		if (J->nk == 1 && (ol & 3) == 0 && ol + 4 <= J->Og && it + 4 <= e) {
			/* 4 channels at once: [p][4] atoms de-interleaved with LD4 */
			const float *src = J->yp + (size_t)gr * J->y_grp + (size_t)bb * J->y_img + (size_t)(ol / 4) * OHW * 4;
			float *d[4];
			float32x4_t bias[4];
			for (int c = 0; c < 4; c++) {
				d[c] = J->y + ((size_t)bb * J->O + o + c) * OHW;
				bias[c] = vdupq_n_f32(J->bias ? J->bias[o + c] : 0.f);
			}
			const float32x4_t mul = vdupq_n_f32(J->out_mul), zero = vdupq_n_f32(0.f);
			int p = 0;
			for (; p + 4 <= OHW; p += 4) {
				float32x4x4_t v = vld4q_f32(src + (size_t)p * 4);
				for (int c = 0; c < 4; c++) {
					float32x4_t a = vmulq_f32(v.val[c], mul);
					if (J->accumulate) a = vaddq_f32(a, vld1q_f32(d[c] + p));
					a = vaddq_f32(a, bias[c]);
					if (relu) a = vmaxq_f32(a, zero);
					vst1q_f32(d[c] + p, a);
				}
			}
			for (; p < OHW; p++)
				for (int c = 0; c < 4; c++) {
					float acc = src[(size_t)p * 4 + c] * J->out_mul;
					if (J->accumulate) acc += d[c][p];
					acc += J->bias ? J->bias[o + c] : 0.f;
					if (relu && acc < 0.f) acc = 0.f;
					d[c][p] = acc;
				}
			it += 3;
			continue;
		}
#endif
		float *d = J->y + ((size_t)bb * J->O + o) * OHW;
		const float *src = J->yp + (size_t)gr * J->y_grp + (size_t)bb * J->y_img + (size_t)(ol / 4) * OHW * 4 + (ol & 3);
		const float bias = J->bias ? J->bias[o] : 0.f;
		for (int p = 0; p < OHW; p++) {
			float acc = 0.f;
			for (int j = 0; j < J->nk; j++) acc += src[(size_t)j * J->y_chunk + (size_t)p * 4];
			acc *= J->out_mul;
			if (J->accumulate) acc += d[p];
			acc += bias;
			if (relu && acc < 0.f) acc = 0.f;
			d[p] = acc;
		}
	}
}

/* conv_unpack_y, then a non-finite check of the planes it just wrote (still in cache) */
static void conv_unpack_checked(void *v, int b, int e) {
	conv_job *J = v;
	conv_unpack_y(v, b, e);
	const size_t OHW = (size_t)J->oh * J->ow;
	for (int it = b; it < e; it++)
		if (blk_nonfinite(J->y + (size_t)it * OHW, OHW)) { __atomic_store_n(&J->out_bad, 1, __ATOMIC_RELAXED); break; }
}

typedef struct { const void *p; int t; size_t n; uint32_t *part; } amax_job;
static void amax_flat(void *v, int b, int e) {
	amax_job *A = v;
	for (int it = b; it < e; it++) {
		size_t i0 = (size_t)it * 65536, i1 = i0 + 65536 < A->n ? i0 + 65536 : A->n;
		uint32_t x = 0;
		if (A->t == RK_SRC_F32) {
			const uint32_t *s = A->p;
			for (size_t i = i0; i < i1; i++) { uint32_t a = s[i] & 0x7fffffffu; x = a > x ? a : x; }
		} else {
			for (size_t i = i0; i < i1; i++) { uint32_t a = ld_abs(A->p, (int64_t)i, A->t); x = a > x ? a : x; }
		}
		A->part[it] = x;
	}
}
static float amax_par(rk_ctx *ctx, const void *p, int t, size_t n) {
	int items = (int)((n + 65535) / 65536);
	uint32_t *part = (uint32_t *)scratch(ctx, 0, (size_t)items);
	if (!part) {
		uint32_t m = 0;
		for (size_t i = 0; i < n; i++) { uint32_t a = ld_abs(p, (int64_t)i, t); m = a > m ? a : m; }
		return bitsf(m);
	}
	amax_job A = { p, t, n, part };
	parallel_for(ctx, items, 1, amax_flat, &A);
	uint32_t m = 0;
	for (int i = 0; i < items; i++) m = part[i] > m ? part[i] : m;
	return bitsf(m);
}

/*
 * One row of a wide image with many channel groups (or a tall kernel) may not fit the convolution buffer beside
 * the weights: even the 7x7 / stride 2 stem of a ResNet at 224x224 doesn't. Compute the left and right halves of
 * the output as two convolutions over the (overlapping) column ranges of the input they need.
 */
int rk_conv2d_ex(rk_ctx *ctx, int prec, int N, int C, int H, int W, const float *x,
                 int O, int kh, int kw, const float *w, int sy, int sx, int pt, int pl,
                 int oh, int ow, float *y, int accumulate, int groups);
static int conv_split_width(rk_ctx *ctx, int prec, int N, int C, int H, int W, const float *x,
                            int O, int kh, int kw, const float *w, int sy, int sx, int pt, int pl,
                            int oh, int ow, float *y, int accumulate, int groups) {
	const int es = src_size(ctx->src_a), left = (ow + 1) / 2;
	for (int side = 0; side < 2; side++) {
		const int o0 = side ? left : 0, on = side ? ow - left : left;
		if (on <= 0) continue;
		int first = o0 * sx - pl;                                  /* first input column the tile reads */
		const int tpl = first < 0 ? -first : 0;
		if (first < 0) first = 0;
		int end = (o0 + on - 1) * sx - pl + kw;                    /* one past the last one */
		if (end > W) end = W;
		const int tw = end - first;
		if (tw < 1 || tw >= W) return RK_ERR_UNSUPPORTED;          /* a split would not narrow the image */
		char *tx = malloc((size_t)N * C * H * tw * es);
		float *ty = malloc((size_t)N * O * oh * on * sizeof(float));
		if (!tx || !ty) { free(tx); free(ty); set_err(ctx, "out of memory"); return -1; }
		for (size_t r = 0; r < (size_t)N * C * H; r++)
			memcpy(tx + r * tw * es, (const char *)x + (r * W + first) * es, (size_t)tw * es);
		int rc = rk_conv2d_ex(ctx, prec, N, C, H, tw, (const float *)tx, O, kh, kw, w, sy, sx, pt, tpl, oh, on, ty, 0,
		                      groups);
		if (!rc)
			for (size_t r = 0; r < (size_t)N * O * oh; r++) {
				float *d = y + r * ow + o0;
				if (accumulate) for (int i = 0; i < on; i++) d[i] += ty[r * on + i];
				else memcpy(d, ty + r * on, (size_t)on * sizeof(float));
			}
		free(tx);
		free(ty);
		if (rc) return rc;
	}
	return 0;
}

int rk_conv2d_ex(rk_ctx *ctx, int prec, int N, int C, int H, int W, const float *x,
                 int O, int kh, int kw, const float *w, int sy, int sx, int pt, int pl,
                 int oh, int ow, float *y, int accumulate, int groups) {
	if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || O <= 0 || kh <= 0 || kw <= 0 || oh <= 0 || ow <= 0 ||
	    kh > 31 || kw > 31 || sy < 1 || sx < 1 || sy > 7 || sx > 7 || pt < 0 || pl < 0 || pt > 15 || pl > 15 ||
	    W > 2047 || H > 2047 || groups < 1 || C % groups || O % groups) {
		set_err(ctx, "unsupported convolution geometry");
		return RK_ERR_UNSUPPORTED;
	}
	const dtype_t *dt = prec == RK_PREC_BF16 ? &DT_BF16_F32 : &DT_F16_F32;
	const int G = groups, Cg = C / G, Og = O / G;
	int out16 = 0;
	conv_job J = { .x = x, .w = w, .y = y, .N = N, .C = C, .H = H, .W = W, .O = O, .kh = kh, .kw = kw,
	               .oh = oh, .ow = ow, .G = G, .Cg = Cg, .Og = Og, .bf16 = prec == RK_PREC_BF16,
	               .xs = 1.f, .ws = 1.f, .out_mul = 1.f, .accumulate = accumulate,
	               .xt = ctx->src_a, .wt = ctx->src_b, .check_out = ctx->check_finite,
	               .bias = ctx->epi_bias, .relu = ctx->epi_relu };
	const int khw = kh * kw;
	/* channel chunks: a 16-kernel weight group must fit in <= 8 banks, and one input row in the rest */
	int Cp, Cc = round_up(Cg, 32), nk;
	while (Cc > 32 && (16L * khw * Cc * 2 > 8L * CBUF_BANK_SIZE)) Cc = round_up(Cc / 2, 32);
	int Op = round_up(Og, 16);
	if (Op > 4096) { set_err(ctx, "too many output channels (%d) for one convolution", O); return RK_ERR_UNSUPPORTED; }
	long wgroup, wall, entries_row;
	int wbanks, orows, nslice, max_in_rows, dbanks_all, weights_fit;
	int wstream = 0;               /* weight banks that have to be reserved because the weights are streamed */
	for (;;) {
		nk = ceil_div(round_up(Cg, 32), Cc);
		Cc = round_up(ceil_div(round_up(Cg, 32), nk), 32);
		Cp = Cc * nk;
		/* CBUF split */
		wgroup = 16L * khw * Cc * 2;
		wall = (long)Op * khw * Cc * 2;
		wbanks = (int)ceil_div((int)(wall < 4L * CBUF_BANK_SIZE ? wall : (wgroup > 4L * CBUF_BANK_SIZE ? wgroup : 4L * CBUF_BANK_SIZE)), CBUF_BANK_SIZE);
		if (wbanks < wstream) wbanks = wstream;
		if (wbanks < 1) wbanks = 1;
		const int dbanks_max = CBUF_BANKS - wbanks;
		entries_row = (W * 2L * (Cc / 8) + 7) / 8;                  /* CBUF entries (128 B) per input row */
		const long rows_fit = (dbanks_max * 256L) / entries_row;    /* input rows that fit */
		if (rows_fit < kh + 2) {
			if (wstream && Cc > 32) { Cc = round_up(Cc / 2, 32); wstream = 0; continue; }
			set_err(ctx, "image row too wide for CBUF (W=%d, C=%d)", W, Cg);
			if (ow < 2) return RK_ERR_UNSUPPORTED;
			return conv_split_width(ctx, prec, N, C, H, W, x, O, kh, kw, w, sy, sx, pt, pl, oh, ow, y, accumulate, groups);
		}
		/* output rows per slice: (rows-1)*sy + kh input rows (+1 preload) must fit */
		orows = (int)((rows_fit - 1 - kh) / sy) + 1;
		/* FEATURE_GRAINS (input rows + 1) is a 10-bit field */
		const int orows_grains = (1022 - kh) / sy + 1;
		if (orows > orows_grains) orows = orows_grains;
		if (orows > oh) orows = oh;
		nslice = ceil_div(oh, orows);
		orows = ceil_div(oh, nslice);
		max_in_rows = (orows - 1) * sy + kh;
		if (max_in_rows > H) max_in_rows = H;
		dbanks_all = ceil_div((int)(entries_row * (max_in_rows + 1)), 256);
		if (dbanks_all > dbanks_max) dbanks_all = dbanks_max;
		wbanks = CBUF_BANKS - dbanks_all;
		weights_fit = wall <= (long)wbanks * CBUF_BANK_SIZE;
		/* Streamed weights hang the NPU when one 16-kernel group nearly fills the weight banks (11x11 over 64
		 * channels: 7.6 of 8 banks; 11x11 over 32: 3.8 of 4), while 6.1 of 8 and 2.25 of 4 work. Keep a quarter
		 * of a group of headroom. */
		const int need = (int)ceil_div((int)(wgroup + wgroup / 4), CBUF_BANK_SIZE);
		if (weights_fit || wbanks >= need) break;
		if (need < CBUF_BANKS && need > wstream) { wstream = need; continue; }
		if (Cc > 32) { Cc = round_up(Cc / 2, 32); wstream = 0; continue; }
		set_err(ctx, "convolution kernel %dx%d is too large to stream", kh, kw);
		return RK_ERR_UNSUPPORTED;
	}
	J.Cp = Cp; J.Cc = Cc; J.nk = nk; J.Op = Op;
	/* a job needs three or more tasks to run on all three cores: cut a single image into more row slices */
	if (ctx->split && ctx->mode == 2) {
		const long T0 = (long)G * N * nk * nslice;
		if (T0 % 3 && T0 < 12 && (double)N * oh * ow * O * khw * Cg >= (double)ctx->split_min) {
			const int ns3 = round_up(nslice, 3), r3 = ceil_div(oh, ns3);
			if (r3 >= 4 && ceil_div(oh, r3) == ns3) { nslice = ns3; orows = r3; }
		}
	}
	max_in_rows = (orows - 1) * sy + kh;           /* fewer rows per slice may free data banks for weights */
	if (max_in_rows > H) max_in_rows = H;
	{
		const int need_d = ceil_div((int)(entries_row * (max_in_rows + 1)), 256);
		if (need_d < dbanks_all) dbanks_all = need_d;
	}
	wbanks = CBUF_BANKS - dbanks_all;
	weights_fit = wall <= (long)wbanks * CBUF_BANK_SIZE;
	/* Erratum (found with tests/test_conv.py's padding sweep): with 2 or more rows of zero padding at the
	 * top or bottom, a task that reuses the weights already in CBUF (CBUF_WEIGHT_REUSE) from the previous
	 * task computes wrong results, typically for every second image (e.g. C=96, 5x5 input, 3x3 kernel,
	 * padding 2; 5x5 kernels with padding 2-4). Sizing the data banks for the padded rows does not help;
	 * reloading the weights does. Large-padding convolutions mostly come from backward passes (dX of a
	 * "valid" convolution pads by k-1), so reload the weights for every task there. */
	int pad_bottom = (oh - 1) * sy + kh - H - pt;
	int reuse_ok = (pt < 2 && pad_bottom < 2) || env_int("RKNPU_CONV_REUSE_PAD", 0);   /* 1 = old behaviour */
	int T = G * N * nk * nslice;
	if (T > 64 * PC_TASK_LIMIT) { set_err(ctx, "convolution needs too many NPU tasks (%d)", T); return RK_ERR_UNSUPPORTED; }

	J.x_chunk = (size_t)Cc * H * W; J.x_img = J.x_chunk * nk; J.x_grp = J.x_img * N;
	J.w_chunk = (size_t)Op * khw * Cc; J.w_grp = J.w_chunk * nk;
	J.y_chunk = (size_t)Op * oh * ow; J.y_img = J.y_chunk * nk; J.y_grp = J.y_img * N;
	/* optional fp16 output (half the write/readback traffic): single channel chunk, fp16 precision, no accumulate */
	if (ctx->conv_out16 && prec != RK_PREC_BF16 && nk == 1 && !accumulate && !ctx->conv_no16) {
		out16 = 1; J.out16 = 1; dt = &DT_F16_F16;
	}
	const int ob = out16 ? 2 : 4;
	size_t xb = J.x_grp * G * 2, wb = J.w_grp * G * 2, yb = J.y_grp * G * ob;
	uint32_t dflags = MEM_FLAG_400 | RKNPU_MEM_CACHEABLE | RKNPU_MEM_NON_CONTIGUOUS;
	if (xb + wb + yb > ctx->max_buf * 2 && N > 1) {
		/* split the batch to bound NPU memory (the weight cache entry is reused by both halves) */
		int n1 = N / 2;
		int r = rk_conv2d_ex(ctx, prec, n1, C, H, W, x, O, kh, kw, w, sy, sx, pt, pl, oh, ow, y, accumulate, groups);
		if (r) return r;
		return rk_conv2d_ex(ctx, prec, N - n1, C, H, W, eptr(x, (int64_t)n1 * C * H * W, ctx->src_a), O, kh, kw, w,
		                    sy, sx, pt, pl, oh, ow, y + (size_t)n1 * O * oh * ow, accumulate, groups);
	}
	ctx->stats.tasks += T;

	/* packed-weight cache */
	const int wd[6] = { O, Cg, kh, kw, G, Cc };
	struct wc_entry *wc = NULL;
	int pack_w = 1;
	if (ctx->wc_key) {
		wc = wc_find(ctx, 2, prec, wd, 6);
		if (wc && wc->packed) pack_w = 0;
		else {
			if (wc) rk_wcache_drop(ctx, wc->key);
			wc = wc_new(ctx, 2, prec, wd, 6, wb);
			if (wc) wc = wc_alloc(ctx, wc, wb);
		}
	}
	if (buf_ensure(ctx, &ctx->a, xb, dflags) || (!wc && buf_ensure(ctx, &ctx->b, wb, dflags)) ||
	    buf_ensure(ctx, &ctx->c, yb, dflags) ||
	    buf_ensure(ctx, &ctx->regcmd, (size_t)T * REGCMD_SLOTS * 8, dflags) ||
	    buf_ensure(ctx, &ctx->tasks, (size_t)T * sizeof(struct rknpu_task), dflags | RKNPU_MEM_KERNEL_MAPPING))
		return -1;
	J.xp = ctx->a.ptr; J.wp = wc ? wc->buf.ptr : ctx->b.ptr; J.yp = ctx->c.ptr;
	const uint64_t w_dma = wc ? wc->buf.dma : ctx->b.dma;
	J.relu_dpu = J.relu && !J.bias && nk == 1 && !accumulate;

	double t0 = now_us();
	const int opt = !J.bf16 && ctx->autoscale >= 2;    /* optimistic fp16 scaling, as in gemm_front */
	const size_t xn = (size_t)N * C * H * W, wn = (size_t)O * Cg * khw;
	if (!J.bf16 && ctx->autoscale == 1) {
		J.xs = pow2_scale(amax_par(ctx, x, J.xt, xn));
		J.ws = pack_w ? pow2_scale(amax_par(ctx, w, J.wt, wn)) : wc->scale;
	} else if (opt && !pack_w) {
		J.ws = wc->scale;
	}
	J.hmax = 0;
	parallel_for(ctx, G * N * nk * (Cc / 8), 1, conv_pack_x_checked, &J);
	if (opt ? !f16_range_ok(J.hmax) : ctx->check_finite && packed_nonfinite(J.bf16 ? CV_BF16 : CV_F16, J.hmax)) {
		float amax = amax_par(ctx, x, J.xt, xn);
		if (ctx->check_finite && !isfinite(amax)) {
			if (wc && pack_w) rk_wcache_drop(ctx, wc->key);
			goto nonfinite;
		}
		if (opt && amax != 0.f) {
			J.xs = pow2_scale(amax);
			parallel_for(ctx, G * N * nk * (Cc / 8), 1, conv_pack_x, &J);
		}
	}
	if (pack_w) {
		J.hmax = 0;
		parallel_for(ctx, G * nk * (Op / 16), 1, conv_pack_w_checked, &J);
		if (opt ? !f16_range_ok(J.hmax) : ctx->check_finite && packed_nonfinite(J.bf16 ? CV_BF16 : CV_F16, J.hmax)) {
			float amax = amax_par(ctx, w, J.wt, wn);
			if (ctx->check_finite && !isfinite(amax)) {
				if (wc) rk_wcache_drop(ctx, wc->key);
				goto nonfinite;
			}
			if (opt && amax != 0.f) {
				J.ws = pow2_scale(amax);
				parallel_for(ctx, G * nk * (Op / 16), 1, conv_pack_w, &J);
			}
		}
	}
	J.out_mul = 1.f / (J.xs * J.ws);
	ctx->stats.pack_us += now_us() - t0;
	buf_sync(ctx, &ctx->a, xb, RKNPU_MEM_SYNC_TO_DEVICE);
	if (pack_w) {
		buf_sync(ctx, wc ? &wc->buf : &ctx->b, wb, RKNPU_MEM_SYNC_TO_DEVICE);
		if (wc) { wc->packed = 1; wc->scale = J.ws; }
	} else {
		ctx->stats.cache_hits++;
	}

	uint64_t *rc = ctx->regcmd.ptr;
	struct rknpu_task *tk = ctx->tasks.ptr;
	int cores = ctx->mode == 2 ? 3 : 1;
	int per_submit = ctx->mode == 0 ? 1 : PC_TASK_LIMIT;
	for (int t = 0; t < T; t++) {
		int sl = t % nslice, j = (t / nslice) % nk, bb = (t / (nslice * nk)) % N, gr = t / (nslice * nk * N);
		int r0 = sl * orows, r1 = r0 + orows < oh ? r0 + orows : oh;
		int in0 = r0 * sy - pt, in1 = (r1 - 1) * sy - pt + kh;
		int ptop = in0 < 0 ? -in0 : 0;
		if (in0 < 0) in0 = 0;
		if (in1 > H) in1 = H;
		int sub_start = (t / per_submit) * per_submit;
		int sub_count = T - sub_start < per_submit ? T - sub_start : per_submit;
		int first = 0, last = 0;
		if (ctx->mode == 0) first = last = 1;
		else if (cores == 1 || sub_count < 3) { first = t == sub_start; last = t == sub_start + sub_count - 1; }
		else {
			int base = sub_start;
			for (int cc = 0; cc < 3; cc++) {
				int n = sub_count / 3 + (cc < sub_count % 3);
				if (t == base) first = 1;
				if (t == base + n - 1) last = 1;
				base += n;
			}
		}
		int in_rows = in1 - in0;
		/* the same CBUF split for every task: the weight-reuse bit assumes weights stay in
		 * the same banks, which breaks if an edge slice (fewer rows) moved the boundary.
		 * A new group (bb == 0 && sl == 0) brings new weights. */
		int dbanks = dbanks_all;
		size_t xo = (size_t)gr * J.x_grp + (size_t)bb * J.x_img + (size_t)j * J.x_chunk + (size_t)in0 * W * 8;
		/* elements per output row of one surface: 4-channel fp32 atoms, or 8-channel fp16 atoms */
		size_t yo = (size_t)gr * J.y_grp + (size_t)bb * J.y_img + (size_t)j * J.y_chunk + (size_t)r0 * ow * (out16 ? 8 : 4);
		task_desc d = {
			.dt = dt, .m = in_rows, .k = Cc, .n = Op, .grains = in_rows + 1,
			.dbanks = dbanks, .wbanks = CBUF_BANKS - dbanks,
			.reuse = ctx->reuse && reuse_ok && weights_fit && !first && (sl > 0 || bb > 0) && nk == 1,
			.in_dma = (uint32_t)(ctx->a.dma + xo * 2),
			.w_dma = (uint32_t)(w_dma + ((size_t)gr * J.w_grp + (size_t)j * J.w_chunk) * 2),
			.out_dma = (uint32_t)(ctx->c.dma + yo * ob),
			.next_dma = last ? 0 : (uint32_t)(ctx->regcmd.dma + (size_t)(t + 1) * REGCMD_SLOTS * 8),
			.in_w = W, .in_h = in_rows, .out_w = ow, .out_h = r1 - r0, .kw = kw, .kh = kh, .sx = sx, .sy = sy,
			.pl = pl, .pt = ptop, .nc1hwc2 = 1, .surf_in_h = H, .surf_out_hw = oh * ow, .relu = J.relu_dpu,
		};
		emit_task(rc + (size_t)t * REGCMD_SLOTS, &d);
		struct rknpu_task td = {
			.enable_mask = 0xd, .int_mask = 0x300, .int_clear = 0x1ffff,
			.regcfg_amount = REGCFG_AMOUNT, .regcmd_addr = ctx->regcmd.dma + (size_t)t * REGCMD_SLOTS * 8,
		};
		tk[t] = td;
	}
	buf_sync(ctx, &ctx->regcmd, (size_t)T * REGCMD_SLOTS * 8, RKNPU_MEM_SYNC_TO_DEVICE);
	buf_sync(ctx, &ctx->tasks, (size_t)T * sizeof(struct rknpu_task), RKNPU_MEM_SYNC_TO_DEVICE);
	npu_lock(ctx);
	for (int s0 = 0; s0 < T; s0 += per_submit) {
		int cnt = T - s0 < per_submit ? T - s0 : per_submit;
		if (submit(ctx, s0, cnt, (cores == 3 && cnt >= 3) ? 3 : 1) < 0) { npu_unlock(ctx); return -1; }
	}
	npu_unlock(ctx);
	buf_sync(ctx, &ctx->c, yb, RKNPU_MEM_SYNC_FROM_DEVICE);
	t0 = now_us();
	parallel_for(ctx, N * O, out16 ? 8 : 4, J.check_out ? conv_unpack_checked : conv_unpack_y, &J);
	ctx->stats.unpack_us += now_us() - t0;
	if (J.out_bad && !(out16 && J.ovf)) ctx->stats.out_nonfinite = 1;
	if (out16 && J.ovf) {            /* an fp16 output overflowed: redo this convolution with fp32 outputs */
		ctx->conv_no16 = 1;
		int r = rk_conv2d_ex(ctx, prec, N, C, H, W, x, O, kh, kw, w, sy, sx, pt, pl, oh, ow, y, accumulate, groups);
		ctx->conv_no16 = 0;
		return r;
	}
	return 0;
nonfinite:
	ctx->stats.pack_us += now_us() - t0;
	set_err(ctx, "non-finite input");
	return RK_ERR_NONFINITE;
}

int rk_conv2d_grouped(rk_ctx *ctx, int prec, int N, int C, int H, int W, const float *x,
                      int O, int kh, int kw, const float *w, int sy, int sx, int pt, int pl,
                      int oh, int ow, float *y, int accumulate, int groups) {
	double t_start = now_us();
	memset(&ctx->stats, 0, sizeof(ctx->stats));
	int r = rk_conv2d_ex(ctx, prec, N, C, H, W, x, O, kh, kw, w, sy, sx, pt, pl, oh, ow, y, accumulate, groups);
	ctx->stats.total_us = now_us() - t_start;
	return r;
}

int rk_conv2d(rk_ctx *ctx, int prec, int N, int C, int H, int W, const float *x,
              int O, int kh, int kw, const float *w, int sy, int sx, int pt, int pl,
              int oh, int ow, float *y, int accumulate) {
	return rk_conv2d_grouped(ctx, prec, N, C, H, W, x, O, kh, kw, w, sy, sx, pt, pl, oh, ow, y, accumulate, 1);
}

#include "rknpu_eltwise.c"
#include "rknpu_dwconv.c"
#include "rknpu_bnorm.c"
#include "rknpu_norm.c"
#include "rknpu_attn.c"
#include "rknpu_im2col.c"
#include "rknpu_cpumm.c"
#include "rknpu_optim.c"
#include "rknpu_tensorops.c"
