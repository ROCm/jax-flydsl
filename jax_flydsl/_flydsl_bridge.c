/*
 * Copyright 2025 The jax-flydsl Authors.
 *
 * Thin C trampoline bridging XLA's GPU custom call to FlyDSL's bare-pointer
 * (ciface) calling convention.
 *
 *   XLA  : void fn(hipStream_t stream, void** buffers,
 *                  const char* opaque, size_t opaque_len)
 *   FlyDSL: void fn(void** packed)  where packed[i] = &storage[i] and
 *           storage[i] is a buffer pointer, an embedded scalar, or the stream.
 *
 * Buffers come from XLA. Everything else -- scalars, argument layout, buffer
 * permutation -- comes from `opaque`, so it cannot be shared between call
 * sites. Only function pointers live in a table, since an address cannot be
 * serialized into a payload.
 *
 * Opaque layout (little-endian, all fields memcpy'd so alignment never matters):
 *
 *   offset 0   uint32  magic == FLYDSL_OPAQUE_MAGIC
 *   offset 4   int32   compile_idx   -- row in g_compiles
 *   offset 8   int32   n_total       -- args excluding stream
 *   offset 12  int32   reserved (0)
 *   offset 16  int32   is_scalar[n_total]
 *   ...        int32   buf_idx[n_total]
 *   ...        int64   scalar_val[n_total]
 *
 * Total size is 16 + 16*n_total, which dispatch checks exactly.
 *
 * Multi-GPU: a host wrapper's hipModule_t is bound to one device, so each
 * compile holds one wrapper per device. Dispatch reads the owning device of
 * the first buffer, makes it current, and calls that wrapper. HIP is resolved
 * via dlopen so single-GPU builds work without libamdhip64.
 *
 * Build: cc -shared -fPIC -O2 -o _flydsl_bridge.so _flydsl_bridge.c -lpthread -ldl
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <dlfcn.h>

#define MAX_ARGS 128
#define MAX_DEVICES 16

typedef void (*flydsl_func_t)(void **packed);

/* Holds only what a payload cannot carry: the JIT'd code addresses. */
typedef struct {
    flydsl_func_t func[MAX_DEVICES]; /* one host wrapper per device ordinal */
    int      n_devices;              /* number of valid entries in func[] */
} compile_t;

/* One row per distinct compiled module, not per call site. Adding per-call
 * data to compile_t would break that bound. */
#define MAX_COMPILES 1024

/* Rejects a payload from a mismatched build instead of reading it as garbage.
 * Bump on any layout change. */
#define FLYDSL_OPAQUE_MAGIC 0x464C5931u  /* "FLY1" */

/* dispatch() reads this without the lock, so the storage must never move and
 * g_count is published only after a row is fully written. A reader therefore
 * sees a complete row, or with a stale count sees none. */
static compile_t g_compiles[MAX_COMPILES];
static int g_count = 0;  /* release-stored, acquire-loaded */
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

/* bridge.py reads these rather than repeating the numbers, so the two halves
 * cannot drift apart. */
int flydsl_bridge_max_args(void)     { return MAX_ARGS; }
int flydsl_bridge_max_devices(void)  { return MAX_DEVICES; }
int flydsl_bridge_max_compiles(void) { return MAX_COMPILES; }
unsigned flydsl_bridge_opaque_magic(void) { return FLYDSL_OPAQUE_MAGIC; }

/* ---------------------------------------------------------------------------
 * Lazily-loaded HIP runtime symbols (via dlopen, no hard link dependency).
 * ------------------------------------------------------------------------- */

/* Mirror of hipPointerAttribute_t up to `.device`, the only field read. The
 * trailing padding is generous so a longer runtime struct cannot overrun. */
typedef struct {
    int   type;            /* hipMemoryType enum */
    int   device;          /* device ordinal owning the allocation */
    void *devicePointer;
    void *hostPointer;
    char  _reserved[64];   /* padding for ABI-version differences */
} hip_ptr_attr_t;

typedef int (*hipGetDevice_t)(int *);
typedef int (*hipSetDevice_t)(int);
typedef int (*hipPointerGetAttributes_t)(hip_ptr_attr_t *, const void *);

static hipGetDevice_t            p_hipGetDevice = NULL;
static hipSetDevice_t            p_hipSetDevice = NULL;
static hipPointerGetAttributes_t p_hipPointerGetAttributes = NULL;
static pthread_once_t            g_hip_once = PTHREAD_ONCE_INIT;

/* Tried in order. bridge.py reads this list rather than keeping its own, so
 * both halves bind the same runtime. */
static const char *const HIP_SONAMES[] = {
    "libamdhip64.so",
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so.5",
    NULL,
};

const char *const *flydsl_bridge_hip_sonames(void) { return HIP_SONAMES; }

static void load_hip_syms(void) {
    void *h = NULL;
    for (int i = 0; HIP_SONAMES[i] && !h; i++)
        h = dlopen(HIP_SONAMES[i], RTLD_NOW | RTLD_GLOBAL);
    if (!h)
        return;  /* leave pointers NULL -> dispatch falls back to device 0 */
    p_hipGetDevice = (hipGetDevice_t)dlsym(h, "hipGetDevice");
    p_hipSetDevice = (hipSetDevice_t)dlsym(h, "hipSetDevice");
    p_hipPointerGetAttributes =
        (hipPointerGetAttributes_t)dlsym(h, "hipPointerGetAttributes");
}

/* Determine the device that owns `ptr`. Returns -1 if it cannot be determined. */
static int device_of_ptr(const void *ptr) {
    if (!p_hipPointerGetAttributes || !ptr)
        return -1;
    hip_ptr_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    if (p_hipPointerGetAttributes(&attr, ptr) != 0)
        return -1;
    return attr.device;
}

/* Register one compiled module's per-device host wrappers. Returns the row
 * index the caller embeds in every opaque built for that module. */
int flydsl_bridge_register(void **func_ptrs, int n_devices) {
    /* Bound n_devices so we cannot overflow func[MAX_DEVICES]. */
    if (n_devices < 1 || n_devices > MAX_DEVICES)
        return -2;

    pthread_mutex_lock(&g_lock);
    int idx = g_count;
    if (idx >= MAX_COMPILES) {
        pthread_mutex_unlock(&g_lock);
        return -3;  /* distinct from the argument error above so Python can
                     * report which one happened */
    }
    compile_t *s = &g_compiles[idx];
    s->n_devices = n_devices;
    for (int d = 0; d < n_devices; d++)
        s->func[d] = (flydsl_func_t)func_ptrs[d];
    /* Publish only after the row is fully populated. */
    __atomic_store_n(&g_count, idx + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_lock);
    return idx;
}

/* A malformed opaque is never recoverable. Returning quietly would leave the
 * output buffer unwritten and hand the caller uninitialized memory. */
static void opaque_fatal(const char *why, size_t len, long long value) {
    fprintf(stderr,
            "[flydsl_bridge] fatal: malformed custom-call opaque (%s); "
            "opaque_len=%zu value=%lld. This usually means a compiled "
            "executable was replayed against a process that never registered "
            "its kernels, or the bridge .so does not match the caller.\n",
            why, len, value);
    abort();
}

/*
 * Called by XLA for every kernel dispatch. Repacks (stream, buffers) plus the
 * opaque's layout and scalars into FlyDSL's packed void** convention, then
 * calls the wrapper for the device owning the first buffer.
 */
void flydsl_bridge_dispatch(void *stream, void **buffers,
                            const char *opaque, size_t opaque_len) {
    if (!opaque || opaque_len < 16)
        opaque_fatal("shorter than the 16-byte header", opaque_len, 0);

    uint32_t magic;
    int32_t idx, nt, reserved;
    memcpy(&magic,    opaque +  0, 4);
    memcpy(&idx,      opaque +  4, 4);
    memcpy(&nt,       opaque +  8, 4);
    memcpy(&reserved, opaque + 12, 4);

    if (magic != FLYDSL_OPAQUE_MAGIC)
        opaque_fatal("bad magic", opaque_len, (long long)magic);
    if (nt < 0 || nt > MAX_ARGS)
        opaque_fatal("n_total out of range", opaque_len, (long long)nt);
    if (opaque_len != (size_t)(16 + 16 * nt))
        opaque_fatal("length disagrees with n_total", opaque_len, (long long)nt);
    if (idx < 0 || idx >= __atomic_load_n(&g_count, __ATOMIC_ACQUIRE))
        opaque_fatal("compile index not registered", opaque_len, (long long)idx);

    /* XLA gives no alignment guarantee for the payload and the scalars are
     * int64, so copy out rather than read in place. */
    int32_t is_scalar[MAX_ARGS];
    int32_t buf_idx[MAX_ARGS];
    int64_t scalar_val[MAX_ARGS];
    if (nt > 0) {
        memcpy(is_scalar,  opaque + 16,             (size_t)nt * 4);
        memcpy(buf_idx,    opaque + 16 + 4 * nt,    (size_t)nt * 4);
        memcpy(scalar_val, opaque + 16 + 8 * nt,    (size_t)nt * 8);
    }

    compile_t *s = &g_compiles[idx];

    pthread_once(&g_hip_once, load_hip_syms);

    /* The first buffer's owning device is authoritative; XLA may have left a
     * different one current on this thread. */
    int dev = -1;
    for (int i = 0; i < nt; i++) {
        if (!is_scalar[i]) {
            dev = device_of_ptr(buffers[buf_idx[i]]);
            break;
        }
    }
    if (dev < 0) {
        /* No buffer operand or query failed: fall back to current device. */
        if (p_hipGetDevice)
            p_hipGetDevice(&dev);
        if (dev < 0)
            dev = 0;
    }
    /* One wrapper per HIP device is loaded at compile time. A device past that
     * has no module; launching device 0's would run on the wrong GPU. */
    if (dev >= s->n_devices) {
        fprintf(stderr,
                "[flydsl_bridge] fatal: buffers are on HIP device %d but this kernel "
                "was loaded on %d device(s) only (MAX_DEVICES=%d). Restrict the "
                "visible GPUs with HIP_VISIBLE_DEVICES.\n",
                dev, s->n_devices, MAX_DEVICES);
        abort();
    }
    if (p_hipSetDevice)
        p_hipSetDevice(dev);

    static int debug = -1;  /* benign race: every thread computes the same value */
    if (debug < 0)
        debug = getenv("FLYDSL_BRIDGE_DEBUG") != NULL;
    if (debug) {
        int cur = -1;
        if (p_hipGetDevice)
            p_hipGetDevice(&cur);
        fprintf(stderr,
                "[flydsl_bridge] compile=%d n_total=%d detected_dev=%d "
                "cur_dev=%d n_devices=%d have_ptrattr=%d have_setdev=%d\n",
                idx, nt, dev, cur, s->n_devices,
                p_hipPointerGetAttributes != NULL, p_hipSetDevice != NULL);
    }

    void *storage[MAX_ARGS + 1];
    void *packed[MAX_ARGS + 1];

    for (int i = 0; i < nt; i++) {
        if (is_scalar[i]) {
            memcpy(&storage[i], &scalar_val[i], sizeof(void *));
        } else {
            storage[i] = buffers[buf_idx[i]];
        }
        packed[i] = &storage[i];
    }
    storage[nt] = stream;
    packed[nt]  = &storage[nt];

    s->func[dev](packed);
}
