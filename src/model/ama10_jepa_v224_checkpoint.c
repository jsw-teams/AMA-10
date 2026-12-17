#include "ama10_jepa_v224_checkpoint.h"

#include "ama10_sha256.h"

#include <ctype.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if CHAR_BIT != 8
#error "JVC1 requires 8-bit bytes"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error "JVC1 requires IEEE-754 binary32 float"
#endif

_Static_assert(sizeof(float) == 4, "JVC1 requires 32-bit float");

#define JVC_HEADER_BYTES (240u + AMA10_JEPA_V224_CKPT_TENSOR_COUNT * 8u)
#define JVC_TRAILER_BYTES 36u
#define JTX_BYTES 72u
#define JVC_ENDIAN_MARKER 0x01020304u
#define JVC_IO_CHUNK_FLOATS 4096u

_Static_assert(JVC_HEADER_BYTES == 344u,
               "JVC1 header size must include all 13 typed synaptic tensors");

static unsigned g_selftest_fault_point;

typedef struct {
    uint32_t query_schema_version;
    uint32_t objective_schema_version;
    uint32_t pair_filter_version;
    uint64_t optimizer_step;
    uint64_t sampler_epoch;
    uint64_t next_train_record;
    uint64_t train_record_count;
    uint64_t sampler_seed;
    uint64_t sampler_rng_state;
    uint8_t source_core_sha256[32];
    uint8_t source_vision_sha256[32];
    uint8_t v224_pack_sha256[32];
    uint8_t pair_filter_sha256[32];
} jvc_meta_t;

typedef struct {
    uint64_t payload_bytes;
    uint64_t counts[AMA10_JEPA_V224_CKPT_TENSOR_COUNT];
    jvc_meta_t meta;
} jvc_header_t;

static int checked_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || b > UINT64_MAX - a) return -1;
    *out = a + b;
    return 0;
}

static int checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (!out || (a != 0 && b > UINT64_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

static void put_u32le(uint8_t *p, uint32_t x) {
    p[0] = (uint8_t)x;
    p[1] = (uint8_t)(x >> 8);
    p[2] = (uint8_t)(x >> 16);
    p[3] = (uint8_t)(x >> 24);
}

static uint32_t get_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u64le(uint8_t *p, uint64_t x) {
    unsigned i;
    for (i = 0; i < 8; ++i) p[i] = (uint8_t)(x >> (8u * i));
}

static uint64_t get_u64le(const uint8_t *p) {
    uint64_t x = 0;
    unsigned i;
    for (i = 0; i < 8; ++i) x |= (uint64_t)p[i] << (8u * i);
    return x;
}

static void put_float_le(uint8_t *p, float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    put_u32le(p, u);
}

static float get_float_le(const uint8_t *p) {
    uint32_t u = get_u32le(p);
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

size_t ama10_jepa_v224_checkpoint_tensor_count(ama10_jepa_v224_tensor_id_t id) {
    switch (id) {
        case AMA10_JEPA_V224_T_W_SEED:
            return (size_t)AMA10_QCPS_NODES * (size_t)AMA10_QCPS_WIDTH;
        case AMA10_JEPA_V224_T_W_QUERY_SEED:
            return (size_t)AMA10_QCPS_NODES * (size_t)AMA10_QCPS_QUERY;
        case AMA10_JEPA_V224_T_W_READ:
            return (size_t)AMA10_QCPS_WIDTH * (size_t)AMA10_QCPS_NODES;
        case AMA10_JEPA_V224_T_EDGE_R:
        case AMA10_JEPA_V224_T_EDGE_B:
        case AMA10_JEPA_V224_T_EDGE_AF:
        case AMA10_JEPA_V224_T_EDGE_AS:
            return AMA10_QCPS_EDGES;
        case AMA10_JEPA_V224_T_EDGE_U:
        case AMA10_JEPA_V224_T_EDGE_V:
        case AMA10_JEPA_V224_T_EDGE_W:
            return (size_t)AMA10_QCPS_EDGES * (size_t)AMA10_QCPS_QUERY;
        case AMA10_JEPA_V224_T_NODE_ALPHA:
        case AMA10_JEPA_V224_T_NODE_BIAS:
        case AMA10_JEPA_V224_T_NODE_TAU:
            return AMA10_QCPS_NODES;
        default:
            return 0;
    }
}

static int state_is_initialized(const ama10_jepa_v224_checkpoint_state_t *s) {
    size_t i;
    if (!s) return 0;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t expected = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (!expected || s->tensors[i].count != expected || !s->tensors[i].weight ||
            !s->tensors[i].adam_m || !s->tensors[i].adam_v) return 0;
    }
    return 1;
}

int ama10_jepa_v224_checkpoint_state_init(ama10_jepa_v224_checkpoint_state_t *state) {
    size_t i;
    if (!state) return -1;
    memset(state, 0, sizeof(*state));
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t count = ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i);
        if (count == 0 || count > SIZE_MAX / sizeof(float)) {
            ama10_jepa_v224_checkpoint_state_free(state);
            return -2;
        }
        state->tensors[i].count = count;
        state->tensors[i].weight = (float *)calloc(count, sizeof(float));
        state->tensors[i].adam_m = (float *)calloc(count, sizeof(float));
        state->tensors[i].adam_v = (float *)calloc(count, sizeof(float));
        if (!state->tensors[i].weight || !state->tensors[i].adam_m || !state->tensors[i].adam_v) {
            ama10_jepa_v224_checkpoint_state_free(state);
            return -3;
        }
    }
    return 0;
}

void ama10_jepa_v224_checkpoint_state_free(ama10_jepa_v224_checkpoint_state_t *state) {
    size_t i;
    if (!state) return;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        free(state->tensors[i].weight);
        free(state->tensors[i].adam_m);
        free(state->tensors[i].adam_v);
    }
    memset(state, 0, sizeof(*state));
}

static int sha256_path(const char *path, uint8_t digest[32]) {
    FILE *fp;
    uint8_t block[65536];
    size_t n;
    ama10_sha256_ctx_t ctx;
    if (!path || !*path || !digest) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    ama10_sha256_init(&ctx);
    while ((n = fread(block, 1, sizeof(block), fp)) != 0)
        ama10_sha256_update(&ctx, block, n);
    if (ferror(fp)) {
        fclose(fp);
        return -3;
    }
    if (fclose(fp) != 0) return -3;
    ama10_sha256_final(&ctx, digest);
    return 0;
}

static int compute_source_hashes(const char *core_path, const char *vision_path,
                                 const char *pack_path, const char *filter_path,
                                 jvc_meta_t *out) {
    if (!out || !core_path || !vision_path || !pack_path || !filter_path)
        return -1;
    if (sha256_path(core_path, out->source_core_sha256) != 0 ||
        sha256_path(vision_path, out->source_vision_sha256) != 0 ||
        sha256_path(pack_path, out->v224_pack_sha256) != 0 ||
        sha256_path(filter_path, out->pair_filter_sha256) != 0) return -2;
    return 0;
}

static int digest_equal(const uint8_t a[32], const uint8_t b[32]) {
    return memcmp(a, b, 32) == 0;
}

static unsigned char path_ascii_lower(unsigned char c) {
    return c >= 'A' && c <= 'Z' ? (unsigned char)(c - 'A' + 'a') : c;
}

static int path_normalize(const char *src, char *out, size_t capacity) {
    size_t segment_start[1024];
    unsigned char segment_parent[1024];
    size_t i = 0, n = 0, segment_count = 0;
    int absolute = 0, drive = 0;
    if (!src || !out || capacity == 0) return -1;
    out[0] = '\0';
    if (((src[0] >= 'A' && src[0] <= 'Z') || (src[0] >= 'a' && src[0] <= 'z')) &&
        src[1] == ':') {
        out[n++] = (char)path_ascii_lower((unsigned char)src[0]);
        out[n++] = ':';
        i = 2;
        drive = 1;
        if (src[i] == '/' || src[i] == '\\') {
            out[n++] = '\\';
            absolute = 1;
            while (src[i] == '/' || src[i] == '\\') ++i;
        }
    } else if (src[0] == '/' || src[0] == '\\') {
        out[n++] = '\\';
        absolute = 1;
        if ((src[1] == '/' || src[1] == '\\') &&
            n + 1 < capacity) out[n++] = '\\';
        while (src[i] == '/' || src[i] == '\\') ++i;
    }
    for (;;) {
        size_t start, length, rollback;
        while (src[i] == '/' || src[i] == '\\') ++i;
        if (!src[i]) break;
        start = i;
        while (src[i] && src[i] != '/' && src[i] != '\\') ++i;
        length = i - start;
        if (length == 1 && src[start] == '.') continue;
        if (length == 2 && src[start] == '.' && src[start + 1] == '.') {
            if (segment_count && !segment_parent[segment_count - 1]) {
                n = segment_start[--segment_count];
                out[n] = '\0';
                continue;
            }
            if (absolute) continue;
        }
        if (segment_count >= sizeof(segment_start) / sizeof(segment_start[0]) ||
            length > capacity - n - 1) return -1;
        rollback = n;
        if (n != 0 && out[n - 1] != '\\' && !(drive && n == 2)) {
            if (n + 1 >= capacity) return -1;
            out[n++] = '\\';
        }
        if (length > capacity - n - 1) return -1;
        segment_start[segment_count] = rollback;
        segment_parent[segment_count] = (unsigned char)(length == 2 &&
            src[start] == '.' && src[start + 1] == '.');
        ++segment_count;
        for (size_t j = 0; j < length; ++j)
            out[n++] = (char)path_ascii_lower((unsigned char)src[start + j]);
        out[n] = '\0';
    }
    if (n == 0) { out[0] = '.'; out[1] = '\0'; }
    return 0;
}

static int path_same(const char *a, const char *b) {
    char na[2048], nb[2048];
    if (!a || !b || path_normalize(a, na, sizeof(na)) != 0 ||
        path_normalize(b, nb, sizeof(nb)) != 0) return -1;
    return strcmp(na, nb) == 0;
}

static int protected_candidate_path(const char *path) {
    const char *base;
    size_t n;
    static const char *const protected_names[] = {"protected_baseline.ama"};
    size_t k;
    if (!path || !*path) return 1;
    base = path;
    for (const char *p = path; *p; ++p)
        if (*p == '/' || *p == '\\') base = p + 1;
    n = strlen(base);
    for (k = 0; k < sizeof(protected_names) / sizeof(protected_names[0]); ++k) {
        size_t m = strlen(protected_names[k]);
        size_t i;
        if (n < m || (n > m && base[m] != '.')) continue;
        for (i = 0; i < m; ++i)
            if (tolower((unsigned char)base[i]) != tolower((unsigned char)protected_names[k][i])) break;
        if (i == m) return 1;
    }
    return 0;
}

static int candidate_extension_is_jvc(const char *path) {
    const char *base, *dot = NULL;
    size_t i;
    static const char ext[] = ".jvc";
    if (!path || !*path) return 0;
    base = path;
    for (const char *p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
        else if (*p == '.') dot = p;
    }
    if (!dot || dot < base || strlen(dot) != sizeof(ext) - 1) return 0;
    for (i = 0; i < sizeof(ext) - 1; ++i)
        if (tolower((unsigned char)dot[i]) != ext[i]) return 0;
    return 1;
}

static int candidate_extension_is_amj1(const char *path) {
    const char *base, *dot = NULL;
    size_t i;
    static const char ext[] = ".amj1";
    if (!path || !*path) return 0;
    base = path;
    for (const char *p = path; *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
        else if (*p == '.') dot = p;
    }
    if (!dot || dot < base || strlen(dot) != sizeof(ext) - 1) return 0;
    for (i = 0; i < sizeof(ext) - 1; ++i)
        if (tolower((unsigned char)dot[i]) != ext[i]) return 0;
    return 1;
}

static int path_has_parent_component(const char *path) {
    size_t i = 0;
    if (!path || !path[0]) return 1;
    while (path[i]) {
        size_t start;
        while (path[i] == '/' || path[i] == '\\') ++i;
        start = i;
        while (path[i] && path[i] != '/' && path[i] != '\\') ++i;
        if (i - start == 2 && path[start] == '.' && path[start + 1] == '.') return 1;
    }
    return 0;
}

static int append_suffix(char *out, size_t cap, const char *path, const char *suffix);

static int path_safe(const char *candidate, const char *core, const char *vision,
                     const char *pack, const char *filter) {
    static const char *const suffixes[] = {
        ".new", ".old", ".txn", ".txn.new", ".txn.old", ".lock"
    };
    const char *sources[4] = {core, vision, pack, filter};
    char sidecars[sizeof(suffixes) / sizeof(suffixes[0])][1024];
    if (!candidate || !candidate[0] || path_has_parent_component(candidate) ||
        protected_candidate_path(candidate) ||
        !candidate_extension_is_jvc(candidate)) return 0;
    for (size_t i = 0; i < 4; ++i)
        if (!sources[i] || !sources[i][0] || path_has_parent_component(sources[i]) ||
            path_same(candidate, sources[i]) != 0) return 0;
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
        if (append_suffix(sidecars[i], sizeof(sidecars[i]), candidate, suffixes[i]) != 0)
            return 0;
        for (size_t j = 0; j < 4; ++j)
            if (path_same(sidecars[i], sources[j]) != 0) return 0;
    }
    return 1;
}

static int generation_path_safe(const char *candidate, const char *core,
                                const char *vision, const char *pack,
                                const char *filter) {
    static const char *const suffixes[] = {
        ".opt", ".opt.tmp", ".txn", ".txn.tmp", ".txn-new",
        ".txn-new.tmp", ".txn-old", ".txn-new.opt",
        ".txn-new.opt.tmp", ".txn-old.opt", ".lock"
    };
    const char *sources[4] = {core, vision, pack, filter};
    char sidecar[1024];
    if (!candidate || !candidate[0] || path_has_parent_component(candidate) ||
        protected_candidate_path(candidate) || !candidate_extension_is_amj1(candidate)) return 0;
    for (size_t i = 0; i < 4; ++i) {
        if (!sources[i] || !sources[i][0] || path_has_parent_component(sources[i]) ||
            path_same(candidate, sources[i]) != 0) return 0;
    }
    for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
        if (append_suffix(sidecar, sizeof(sidecar), candidate, suffixes[i]) != 0 ||
            protected_candidate_path(sidecar)) return 0;
        for (size_t j = 0; j < 4; ++j)
            if (path_same(sidecar, sources[j]) != 0) return 0;
    }
    for (unsigned i = 0; i < 64; ++i) {
        int n = snprintf(sidecar, sizeof(sidecar), "%s.txn.rollback.%u", candidate, i);
        if (n < 0 || (size_t)n >= sizeof(sidecar) || protected_candidate_path(sidecar)) return 0;
        for (size_t j = 0; j < 4; ++j)
            if (path_same(sidecar, sources[j]) != 0) return 0;
    }
    return 1;
}

static int append_suffix(char *out, size_t cap, const char *path, const char *suffix) {
    int n;
    if (!out || !path || !suffix) return -1;
    n = snprintf(out, cap, "%s%s", path, suffix);
    return n < 0 || (size_t)n >= cap ? -1 : 0;
}

static int file_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;
    fclose(fp);
    return 1;
}

typedef struct {
    char path[1024];
    FILE *file;
} jvc_lock_t;

/* C11's x mode creates the lock path atomically and fails if another writer
 * already owns it. A crashed writer deliberately leaves a stale lock. */
static int jvc_lock_acquire(const char *candidate_path, jvc_lock_t *lock) {
    if (!candidate_path || !lock ||
        append_suffix(lock->path, sizeof(lock->path), candidate_path, ".lock") != 0)
        return -1;
    lock->file = fopen(lock->path, "wx");
    if (!lock->file) return AMA10_JEPA_V224_CKPT_ERR_LOCKED;
    if (fprintf(lock->file, "JVL1 %lld\n", (long long)time(NULL)) < 0 ||
        fflush(lock->file) != 0 || ferror(lock->file)) {
        (void)fclose(lock->file);
        lock->file = NULL;
        (void)remove(lock->path);
        return -2;
    }
    return 0;
}

static int jvc_lock_release(jvc_lock_t *lock) {
    int close_rc, remove_rc;
    if (!lock || !lock->file) return -1;
    close_rc = fclose(lock->file);
    lock->file = NULL;
    remove_rc = remove(lock->path);
    return close_rc == 0 && remove_rc == 0 ? 0 : -1;
}

int ama10_jepa_v224_checkpoint_paths_valid(
    const char *candidate_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path) {
    return path_safe(candidate_path, source_core_core_path, source_vision_mmb2_path,
                     v224_pack_path, pair_filter_descriptor_path) ? 0 : -1;
}

int ama10_jepa_v224_checkpoint_generation_paths_valid(
    const char *generation_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path) {
    return generation_path_safe(generation_path, source_core_core_path,
        source_vision_mmb2_path, v224_pack_path, pair_filter_descriptor_path) ? 0 : -1;
}

static int file_size_bytes(const char *path, uint64_t *bytes) {
    FILE *fp;
    long end;
    if (!path || !bytes) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0, SEEK_END) != 0 || (end = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -3;
    }
    if (fclose(fp) != 0) return -3;
    *bytes = (uint64_t)(unsigned long)end;
    return 0;
}

static int payload_size_bytes(const uint64_t counts[AMA10_JEPA_V224_CKPT_TENSOR_COUNT],
                              uint64_t *out) {
    uint64_t sum = 0;
    size_t i;
    if (!counts || !out) return -1;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        uint64_t bytes, triple;
        if (counts[i] != (uint64_t)ama10_jepa_v224_checkpoint_tensor_count((ama10_jepa_v224_tensor_id_t)i) ||
            checked_mul_u64(counts[i], sizeof(float), &bytes) != 0 ||
            checked_mul_u64(bytes, 3u, &triple) != 0 || checked_add_u64(sum, triple, &sum) != 0)
            return -2;
    }
    *out = sum;
    return 0;
}

static void serialize_meta_header(uint8_t out[JVC_HEADER_BYTES], const jvc_meta_t *meta,
                                  const uint64_t counts[AMA10_JEPA_V224_CKPT_TENSOR_COUNT],
                                  uint64_t payload_bytes) {
    size_t off = 0, i;
    memcpy(out + off, "JVC1", 4); off += 4;
    put_u32le(out + off, AMA10_JEPA_V224_CKPT_VERSION); off += 4;
    put_u32le(out + off, JVC_ENDIAN_MARKER); off += 4;
    put_u32le(out + off, JVC_HEADER_BYTES); off += 4;
    put_u64le(out + off, payload_bytes); off += 8;
    put_u64le(out + off, meta->optimizer_step); off += 8;
    put_u64le(out + off, meta->sampler_epoch); off += 8;
    put_u64le(out + off, meta->next_train_record); off += 8;
    put_u64le(out + off, meta->train_record_count); off += 8;
    put_u64le(out + off, meta->sampler_seed); off += 8;
    put_u64le(out + off, meta->sampler_rng_state); off += 8;
    put_u32le(out + off, meta->query_schema_version); off += 4;
    put_u32le(out + off, meta->objective_schema_version); off += 4;
    put_u32le(out + off, meta->pair_filter_version); off += 4;
    put_u32le(out + off, AMA10_QCPS_WIDTH); off += 4;
    put_u32le(out + off, AMA10_QCPS_NODES); off += 4;
    put_u32le(out + off, AMA10_QCPS_EDGES); off += 4;
    put_u32le(out + off, AMA10_QCPS_QUERY); off += 4;
    put_u32le(out + off, AMA10_JEPA_V224_CKPT_TENSOR_COUNT); off += 4;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        put_u64le(out + off, counts[i]); off += 8;
    }
    memcpy(out + off, meta->source_core_sha256, 32); off += 32;
    memcpy(out + off, meta->source_vision_sha256, 32); off += 32;
    memcpy(out + off, meta->v224_pack_sha256, 32); off += 32;
    memcpy(out + off, meta->pair_filter_sha256, 32); off += 32;
    put_u64le(out + off, 0u); off += 8;
    if (off != JVC_HEADER_BYTES) memset(out, 0, JVC_HEADER_BYTES);
}

static int parse_header(const uint8_t in[JVC_HEADER_BYTES], jvc_header_t *h) {
    size_t off = 0, i;
    uint64_t declared_payload;
    if (!in || !h || memcmp(in, "JVC1", 4) != 0) return -1;
    off += 4;
    if (get_u32le(in + off) != AMA10_JEPA_V224_CKPT_VERSION) return -2;
    off += 4;
    if (get_u32le(in + off) != JVC_ENDIAN_MARKER) return -2;
    off += 4;
    if (get_u32le(in + off) != JVC_HEADER_BYTES) return -2;
    off += 4;
    declared_payload = get_u64le(in + off); off += 8;
    h->payload_bytes = declared_payload;
    h->meta.optimizer_step = get_u64le(in + off); off += 8;
    h->meta.sampler_epoch = get_u64le(in + off); off += 8;
    h->meta.next_train_record = get_u64le(in + off); off += 8;
    h->meta.train_record_count = get_u64le(in + off); off += 8;
    h->meta.sampler_seed = get_u64le(in + off); off += 8;
    h->meta.sampler_rng_state = get_u64le(in + off); off += 8;
    h->meta.query_schema_version = get_u32le(in + off); off += 4;
    h->meta.objective_schema_version = get_u32le(in + off); off += 4;
    h->meta.pair_filter_version = get_u32le(in + off); off += 4;
    if (get_u32le(in + off) != AMA10_QCPS_WIDTH) return -3;
    off += 4;
    if (get_u32le(in + off) != AMA10_QCPS_NODES) return -3;
    off += 4;
    if (get_u32le(in + off) != AMA10_QCPS_EDGES) return -3;
    off += 4;
    if (get_u32le(in + off) != AMA10_QCPS_QUERY) return -3;
    off += 4;
    if (get_u32le(in + off) != AMA10_JEPA_V224_CKPT_TENSOR_COUNT) return -3;
    off += 4;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        h->counts[i] = get_u64le(in + off); off += 8;
    }
    memcpy(h->meta.source_core_sha256, in + off, 32); off += 32;
    memcpy(h->meta.source_vision_sha256, in + off, 32); off += 32;
    memcpy(h->meta.v224_pack_sha256, in + off, 32); off += 32;
    memcpy(h->meta.pair_filter_sha256, in + off, 32); off += 32;
    if (get_u64le(in + off) != 0u) return -2;
    off += 8;
    if (off != JVC_HEADER_BYTES || h->meta.query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        h->meta.objective_schema_version == 0 || h->meta.pair_filter_version == 0 ||
        h->meta.train_record_count == 0 || h->meta.next_train_record > h->meta.train_record_count ||
        payload_size_bytes(h->counts, &h->payload_bytes) != 0 ||
        h->payload_bytes != declared_payload) return -4;
    return 0;
}

static void encode_float_chunk(uint8_t *dst, const float *src, size_t n) {
    size_t i;
    for (i = 0; i < n; ++i) put_float_le(dst + i * 4u, src[i]);
}

static int write_float_array(FILE *fp, ama10_sha256_ctx_t *sha, const float *values, size_t count) {
    uint8_t *buf;
    size_t pos = 0;
    if (!fp || !sha || !values || count > SIZE_MAX / sizeof(float)) return -1;
    buf = (uint8_t *)malloc((size_t)JVC_IO_CHUNK_FLOATS * sizeof(float));
    if (!buf) return -2;
    while (pos < count) {
        size_t n = count - pos;
        size_t bytes;
        if (n > JVC_IO_CHUNK_FLOATS) n = JVC_IO_CHUNK_FLOATS;
        bytes = n * sizeof(float);
        encode_float_chunk(buf, values + pos, n);
        if (fwrite(buf, 1, bytes, fp) != bytes) { free(buf); return -3; }
        ama10_sha256_update(sha, buf, bytes);
        pos += n;
    }
    free(buf);
    return 0;
}

static int read_float_array(FILE *fp, ama10_sha256_ctx_t *sha, float *values, size_t count) {
    uint8_t *buf;
    size_t pos = 0;
    if (!fp || !sha || !values || count > SIZE_MAX / sizeof(float)) return -1;
    buf = (uint8_t *)malloc((size_t)JVC_IO_CHUNK_FLOATS * sizeof(float));
    if (!buf) return -2;
    while (pos < count) {
        size_t n = count - pos, i, bytes;
        if (n > JVC_IO_CHUNK_FLOATS) n = JVC_IO_CHUNK_FLOATS;
        bytes = n * sizeof(float);
        if (fread(buf, 1, bytes, fp) != bytes) { free(buf); return -3; }
        ama10_sha256_update(sha, buf, bytes);
        for (i = 0; i < n; ++i) values[pos + i] = get_float_le(buf + i * sizeof(float));
        pos += n;
    }
    free(buf);
    return 0;
}

static int all_finite_state(const ama10_jepa_v224_checkpoint_state_t *state) {
    size_t t, i;
    for (t = 0; t < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++t) {
        const ama10_jepa_v224_tensor_state_t *x = &state->tensors[t];
        for (i = 0; i < x->count; ++i)
            if (!isfinite(x->weight[i]) || !isfinite(x->adam_m[i]) || !isfinite(x->adam_v[i])) return 0;
    }
    return 1;
}

static int write_checkpoint_file(const char *path, const ama10_jepa_v224_checkpoint_state_t *state) {
    FILE *fp;
    uint8_t header[JVC_HEADER_BYTES], trailer[36], digest[32];
    uint64_t counts[AMA10_JEPA_V224_CKPT_TENSOR_COUNT], payload = 0;
    jvc_meta_t meta;
    ama10_sha256_ctx_t sha;
    size_t i;
    int rc = -1;
    if (!state_is_initialized(state) || !state->sources_bound || !all_finite_state(state)) return -1;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) counts[i] = state->tensors[i].count;
    if (payload_size_bytes(counts, &payload) != 0 ||
        state->query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        state->objective_schema_version == 0 || state->pair_filter_version == 0 ||
        state->train_record_count == 0 || state->next_train_record > state->train_record_count) return -1;
    memset(&meta, 0, sizeof(meta));
    meta.query_schema_version = state->query_schema_version;
    meta.objective_schema_version = state->objective_schema_version;
    meta.pair_filter_version = state->pair_filter_version;
    meta.optimizer_step = state->optimizer_step;
    meta.sampler_epoch = state->sampler_epoch;
    meta.next_train_record = state->next_train_record;
    meta.train_record_count = state->train_record_count;
    meta.sampler_seed = state->sampler_seed;
    meta.sampler_rng_state = state->sampler_rng_state;
    memcpy(meta.source_core_sha256, state->source_core_sha256, 32);
    memcpy(meta.source_vision_sha256, state->source_vision_sha256, 32);
    memcpy(meta.v224_pack_sha256, state->v224_pack_sha256, 32);
    memcpy(meta.pair_filter_sha256, state->pair_filter_sha256, 32);
    serialize_meta_header(header, &meta, counts, payload);
    fp = fopen(path, "wb");
    if (!fp) return -2;
    ama10_sha256_init(&sha);
    if (fwrite(header, 1, sizeof(header), fp) != sizeof(header)) goto done;
    ama10_sha256_update(&sha, header, sizeof(header));
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        const ama10_jepa_v224_tensor_state_t *x = &state->tensors[i];
        if (write_float_array(fp, &sha, x->weight, x->count) != 0 ||
            write_float_array(fp, &sha, x->adam_m, x->count) != 0 ||
            write_float_array(fp, &sha, x->adam_v, x->count) != 0) goto done;
    }
    ama10_sha256_final(&sha, digest);
    memcpy(trailer, "ENDJ", 4);
    memcpy(trailer + 4, digest, sizeof(digest));
    if (fwrite(trailer, 1, sizeof(trailer), fp) != sizeof(trailer)) goto done;
    if (fflush(fp) != 0) goto done;
    rc = 0;
done:
    if (fclose(fp) != 0 && rc == 0) rc = -3;
    return rc;
}

static int verify_checkpoint_file(const char *path, uint8_t full_sha256[32], jvc_header_t *out_header) {
    FILE *fp;
    uint8_t header[JVC_HEADER_BYTES], block[65536], trailer[JVC_TRAILER_BYTES], digest[32];
    uint64_t size = 0, expected_size = 0, remaining;
    size_t n;
    jvc_header_t parsed;
    ama10_sha256_ctx_t sha;
    if (!path || file_size_bytes(path, &size) != 0) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fread(header, 1, sizeof(header), fp) != sizeof(header) || parse_header(header, &parsed) != 0 ||
        checked_add_u64(JVC_HEADER_BYTES, parsed.payload_bytes, &expected_size) != 0 ||
        checked_add_u64(expected_size, JVC_TRAILER_BYTES, &expected_size) != 0 || size != expected_size) {
        fclose(fp);
        return -2;
    }
    ama10_sha256_init(&sha);
    ama10_sha256_update(&sha, header, sizeof(header));
    remaining = parsed.payload_bytes;
    while (remaining > 0) {
        size_t want = remaining > sizeof(block) ? sizeof(block) : (size_t)remaining;
        n = fread(block, 1, want, fp);
        if (n != want) { fclose(fp); return -3; }
        ama10_sha256_update(&sha, block, n);
        remaining -= n;
    }
    if (fread(trailer, 1, sizeof(trailer), fp) != sizeof(trailer) || fgetc(fp) != EOF || ferror(fp)) {
        fclose(fp);
        return -4;
    }
    if (fclose(fp) != 0 || memcmp(trailer, "ENDJ", 4) != 0) return -4;
    ama10_sha256_final(&sha, digest);
    if (!digest_equal(digest, trailer + 4)) return -5;
    if (full_sha256 && sha256_path(path, full_sha256) != 0) return -6;
    if (out_header) *out_header = parsed;
    return 0;
}

static int write_txn_file(const char *path, const uint8_t desired_sha[32]) {
    uint8_t record[JTX_BYTES], digest[32];
    FILE *fp;
    memcpy(record, "JTX1", 4);
    put_u32le(record + 4, 1u);
    memcpy(record + 8, desired_sha, 32);
    ama10_sha256_bytes(record, 40, digest);
    memcpy(record + 40, digest, 32);
    fp = fopen(path, "wb");
    if (!fp) return -1;
    if (fwrite(record, 1, sizeof(record), fp) != sizeof(record) || fflush(fp) != 0) {
        fclose(fp);
        return -2;
    }
    if (fclose(fp) != 0) return -2;
    return 0;
}

static int read_txn_file(const char *path, uint8_t desired_sha[32]) {
    uint8_t record[JTX_BYTES], digest[32];
    FILE *fp;
    if (!path || !desired_sha) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fread(record, 1, sizeof(record), fp) != sizeof(record) || fgetc(fp) != EOF || ferror(fp)) {
        fclose(fp);
        return -3;
    }
    if (fclose(fp) != 0) return -3;
    if (memcmp(record, "JTX1", 4) != 0 || get_u32le(record + 4) != 1u) return -4;
    ama10_sha256_bytes(record, 40, digest);
    if (!digest_equal(digest, record + 40)) return -5;
    memcpy(desired_sha, record + 8, 32);
    return 0;
}

static int promote_txn_record(const char *txn_new, const char *txn, const char *txn_old) {
    if (file_exists(txn_old)) return -1;
    if (file_exists(txn) && rename(txn, txn_old) != 0) return -2;
    if (rename(txn_new, txn) != 0) {
        if (file_exists(txn_old)) (void)rename(txn_old, txn);
        return -3;
    }
    return 0;
}

static int validate_checkpoint_artifact(const char *path) {
    if (!file_exists(path)) return 0;
    return verify_checkpoint_file(path, NULL, NULL) == 0 ? 0 : -1;
}

static int validate_txn_artifact(const char *path) {
    uint8_t digest[32];
    if (!file_exists(path)) return 0;
    return read_txn_file(path, digest) == 0 ? 0 : -1;
}

static int cleanup_txn_artifacts(const char *stage, const char *old,
                                 const char *txn, const char *txn_new,
                                 const char *txn_old) {
    /* Validate every artifact before deleting any of them. A source file that
       aliases a sidecar must be preserved even during startup recovery. */
    if (validate_checkpoint_artifact(stage) != 0 ||
        validate_checkpoint_artifact(old) != 0 ||
        validate_txn_artifact(txn) != 0 ||
        validate_txn_artifact(txn_new) != 0 ||
        validate_txn_artifact(txn_old) != 0) return -1;
    if ((file_exists(stage) && remove(stage) != 0) ||
        (file_exists(old) && remove(old) != 0) ||
        (file_exists(txn_new) && remove(txn_new) != 0) ||
        (file_exists(txn_old) && remove(txn_old) != 0) ||
        (file_exists(txn) && remove(txn) != 0)) return -1;
    return 0;
}

static int checkpoint_recover_locked(const char *candidate_path) {
    char stage[1024], old[1024], txn[1024], txn_new[1024], txn_old[1024];
    uint8_t desired[32], got[32];
    int txn_rc;
    if (!candidate_path || protected_candidate_path(candidate_path) ||
        !candidate_extension_is_jvc(candidate_path)) return -1;
    if (append_suffix(stage, sizeof(stage), candidate_path, ".new") != 0 ||
        append_suffix(old, sizeof(old), candidate_path, ".old") != 0 ||
        append_suffix(txn, sizeof(txn), candidate_path, ".txn") != 0 ||
        append_suffix(txn_new, sizeof(txn_new), candidate_path, ".txn.new") != 0 ||
        append_suffix(txn_old, sizeof(txn_old), candidate_path, ".txn.old") != 0) return -2;

    txn_rc = read_txn_file(txn, desired);
    if (txn_rc != 0) {
        if (file_exists(txn)) return -3;
        if (file_exists(candidate_path) && verify_checkpoint_file(candidate_path, NULL, NULL) != 0)
            return -5;
        if (file_exists(txn_old)) {
            uint8_t prior[32];
            if (read_txn_file(txn_old, prior) != 0 ||
                validate_txn_artifact(txn_new) != 0 ||
                validate_checkpoint_artifact(stage) != 0 ||
                rename(txn_old, txn) != 0) return -4;
            return checkpoint_recover_locked(candidate_path);
        }
        if (file_exists(old)) return -5;
        if (validate_txn_artifact(txn_new) != 0 ||
            validate_checkpoint_artifact(stage) != 0) return -10;
        if ((file_exists(txn_new) && remove(txn_new) != 0) ||
            (file_exists(stage) && remove(stage) != 0)) return -11;
        return 0;
    }

    if (verify_checkpoint_file(candidate_path, got, NULL) == 0 && digest_equal(got, desired)) {
        return cleanup_txn_artifacts(stage, old, txn, txn_new, txn_old) == 0 ? 0 : -12;
    }
    if (!file_exists(stage) || verify_checkpoint_file(stage, got, NULL) != 0 || !digest_equal(got, desired))
        return -6;
    if (validate_checkpoint_artifact(old) != 0 ||
        validate_txn_artifact(txn_new) != 0 ||
        validate_txn_artifact(txn_old) != 0) return -12;
    if (file_exists(candidate_path)) {
        if (file_exists(old) || rename(candidate_path, old) != 0) return -7;
    }
    if (rename(stage, candidate_path) != 0) {
        if (file_exists(old)) (void)rename(old, candidate_path);
        return -8;
    }
    if (verify_checkpoint_file(candidate_path, got, NULL) != 0 || !digest_equal(got, desired)) {
        (void)remove(candidate_path);
        if (file_exists(old)) (void)rename(old, candidate_path);
        return -9;
    }
    return cleanup_txn_artifacts(stage, old, txn, txn_new, txn_old) == 0 ? 0 : -12;
}

int ama10_jepa_v224_checkpoint_recover(const char *candidate_path) {
    jvc_lock_t lock;
    int rc, release_rc;
    memset(&lock, 0, sizeof(lock));
    if (!candidate_path || protected_candidate_path(candidate_path) ||
        !candidate_extension_is_jvc(candidate_path)) return -1;
    rc = jvc_lock_acquire(candidate_path, &lock);
    if (rc != 0) return rc;
    rc = checkpoint_recover_locked(candidate_path);
    release_rc = jvc_lock_release(&lock);
    if (release_rc != 0 && rc == 0) return -13;
    return rc;
}

static int meta_matches_state(const jvc_meta_t *meta, const ama10_jepa_v224_checkpoint_state_t *state) {
    return meta->query_schema_version == state->query_schema_version &&
           meta->objective_schema_version == state->objective_schema_version &&
           meta->pair_filter_version == state->pair_filter_version &&
           meta->train_record_count == state->train_record_count &&
           digest_equal(meta->source_core_sha256, state->source_core_sha256) &&
           digest_equal(meta->source_vision_sha256, state->source_vision_sha256) &&
           digest_equal(meta->v224_pack_sha256, state->v224_pack_sha256) &&
           digest_equal(meta->pair_filter_sha256, state->pair_filter_sha256);
}

int ama10_jepa_v224_checkpoint_bind_sources(
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint32_t query_schema_version,
    uint32_t objective_schema_version,
    uint32_t pair_filter_version,
    uint64_t train_record_count) {
    jvc_meta_t meta;
    if (!state_is_initialized(state) || query_schema_version != AMA10_JEPA_QUERY_SCHEMA_VERSION ||
        objective_schema_version == 0 || pair_filter_version == 0 || train_record_count == 0) return -1;
    memset(&meta, 0, sizeof(meta));
    if (compute_source_hashes(source_core_core_path, source_vision_mmb2_path, v224_pack_path,
                              pair_filter_descriptor_path, &meta) != 0) return -2;
    state->query_schema_version = query_schema_version;
    state->objective_schema_version = objective_schema_version;
    state->pair_filter_version = pair_filter_version;
    state->train_record_count = train_record_count;
    memcpy(state->source_core_sha256, meta.source_core_sha256, 32);
    memcpy(state->source_vision_sha256, meta.source_vision_sha256, 32);
    memcpy(state->v224_pack_sha256, meta.v224_pack_sha256, 32);
    memcpy(state->pair_filter_sha256, meta.pair_filter_sha256, 32);
    state->sources_bound = 1;
    return 0;
}

static int verify_inputs_against_state(const ama10_jepa_v224_checkpoint_state_t *state,
                                      const char *core_path, const char *vision_path,
                                      const char *pack_path, const char *filter_path) {
    jvc_meta_t actual;
    if (!state || !state->sources_bound || !state_is_initialized(state)) return -1;
    memset(&actual, 0, sizeof(actual));
    if (compute_source_hashes(core_path, vision_path, pack_path, filter_path, &actual) != 0) return -2;
    return digest_equal(actual.source_core_sha256, state->source_core_sha256) &&
           digest_equal(actual.source_vision_sha256, state->source_vision_sha256) &&
           digest_equal(actual.v224_pack_sha256, state->v224_pack_sha256) &&
           digest_equal(actual.pair_filter_sha256, state->pair_filter_sha256) ? 0 : -3;
}

static int checkpoint_save_locked(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    const uint8_t expected_sha256[32],
    int require_absent,
    uint8_t out_sha256[32]) {
    char stage[1024], old[1024], txn[1024], txn_new[1024], txn_old[1024];
    uint8_t full_sha[32], current_sha[32];
    int rc;
    if (!path_safe(candidate_path, source_core_core_path, source_vision_mmb2_path,
                   v224_pack_path, pair_filter_descriptor_path)) return -1;
    if (verify_inputs_against_state(state, source_core_core_path, source_vision_mmb2_path,
                                   v224_pack_path, pair_filter_descriptor_path) != 0) return -1;
    rc = checkpoint_recover_locked(candidate_path);
    if (rc != 0) return -2;
    if (expected_sha256) {
        if (!file_exists(candidate_path) ||
            verify_checkpoint_file(candidate_path, current_sha, NULL) != 0 ||
            !digest_equal(current_sha, expected_sha256)) return AMA10_JEPA_V224_CKPT_ERR_STALE;
    } else if (require_absent && file_exists(candidate_path)) {
        return AMA10_JEPA_V224_CKPT_ERR_STALE;
    }
    if (append_suffix(stage, sizeof(stage), candidate_path, ".new") != 0 ||
        append_suffix(old, sizeof(old), candidate_path, ".old") != 0 ||
        append_suffix(txn, sizeof(txn), candidate_path, ".txn") != 0 ||
        append_suffix(txn_new, sizeof(txn_new), candidate_path, ".txn.new") != 0 ||
        append_suffix(txn_old, sizeof(txn_old), candidate_path, ".txn.old") != 0) return -3;
    if (write_checkpoint_file(stage, state) != 0 ||
        verify_checkpoint_file(stage, full_sha, NULL) != 0) {
        (void)remove(stage);
        return -4;
    }
    if (g_selftest_fault_point == 1u) {
        g_selftest_fault_point = 0;
        (void)remove(stage);
        return -5;
    }
    if (write_txn_file(txn_new, full_sha) != 0) {
        (void)remove(stage);
        (void)remove(txn_new);
        return -5;
    }
    rc = promote_txn_record(txn_new, txn, txn_old);
    if (rc != 0) {
        (void)remove(stage);
        (void)remove(txn_new);
        return -6;
    }
    if (g_selftest_fault_point == 2u) {
        g_selftest_fault_point = 0;
        return -7;
    }
    rc = checkpoint_recover_locked(candidate_path);
    if (rc != 0 || verify_checkpoint_file(candidate_path, full_sha, NULL) != 0)
        return -8;
    if (out_sha256) memcpy(out_sha256, full_sha, 32);
    return 0;
}

static int checkpoint_save_with_lock(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    const uint8_t expected_sha256[32],
    int require_absent,
    uint8_t out_sha256[32]) {
    jvc_lock_t lock;
    int rc, release_rc;
    memset(&lock, 0, sizeof(lock));
    if (!path_safe(candidate_path, source_core_core_path, source_vision_mmb2_path,
                   v224_pack_path, pair_filter_descriptor_path)) return -1;
    rc = jvc_lock_acquire(candidate_path, &lock);
    if (rc != 0) return rc;
    rc = checkpoint_save_locked(candidate_path, state, source_core_core_path,
        source_vision_mmb2_path, v224_pack_path, pair_filter_descriptor_path,
        expected_sha256, require_absent, out_sha256);
    release_rc = jvc_lock_release(&lock);
    if (release_rc != 0 && rc == 0) return -13;
    return rc;
}

int ama10_jepa_v224_checkpoint_save_atomic(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path) {
    /* The fresh-candidate API is create-only. Existing candidates must use the
       revision-checked API so concurrent callers cannot silently replace one. */
    return checkpoint_save_with_lock(candidate_path, state, source_core_core_path,
        source_vision_mmb2_path, v224_pack_path, pair_filter_descriptor_path,
        NULL, 1, NULL);
}

int ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(
    const char *candidate_path,
    const ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    const uint8_t expected_sha256[32],
    uint8_t out_sha256[32]) {
    if (!expected_sha256 || !out_sha256) return -1;
    return checkpoint_save_with_lock(candidate_path, state, source_core_core_path,
        source_vision_mmb2_path, v224_pack_path, pair_filter_descriptor_path,
        expected_sha256, 0, out_sha256);
}

int ama10_jepa_v224_checkpoint_revision(
    const char *candidate_path,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint8_t out_sha256[32]) {
    jvc_lock_t lock;
    jvc_meta_t source_meta;
    jvc_header_t header;
    int rc, release_rc;
    memset(&lock, 0, sizeof(lock));
    if (!out_sha256 || !path_safe(candidate_path, source_core_core_path,
            source_vision_mmb2_path, v224_pack_path, pair_filter_descriptor_path)) return -1;
    rc = jvc_lock_acquire(candidate_path, &lock);
    if (rc != 0) return rc;
    memset(&source_meta, 0, sizeof(source_meta));
    rc = compute_source_hashes(source_core_core_path, source_vision_mmb2_path,
        v224_pack_path, pair_filter_descriptor_path, &source_meta);
    if (rc == 0) rc = checkpoint_recover_locked(candidate_path);
    if (rc == 0 && verify_checkpoint_file(candidate_path, out_sha256, &header) != 0) rc = -2;
    if (rc == 0 && (!digest_equal(header.meta.source_core_sha256, source_meta.source_core_sha256) ||
        !digest_equal(header.meta.source_vision_sha256, source_meta.source_vision_sha256) ||
        !digest_equal(header.meta.v224_pack_sha256, source_meta.v224_pack_sha256) ||
        !digest_equal(header.meta.pair_filter_sha256, source_meta.pair_filter_sha256))) rc = -3;
    release_rc = jvc_lock_release(&lock);
    if (release_rc != 0 && rc == 0) return -13;
    return rc;
}

static int header_matches_expected(const jvc_header_t *h,
                                  const ama10_jepa_v224_checkpoint_state_t *state) {
    size_t i;
    if (!h || !state || !meta_matches_state(&h->meta, state)) return 0;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i)
        if (h->counts[i] != state->tensors[i].count) return 0;
    return 1;
}

static int checkpoint_load_locked_operation(
    const char *candidate_path,
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint8_t out_sha256[32]) {
    ama10_jepa_v224_checkpoint_state_t staged;
    FILE *fp = NULL;
    uint8_t header[JVC_HEADER_BYTES], trailer[JVC_TRAILER_BYTES], digest[32];
    uint64_t file_size = 0, expected_size = 0;
    jvc_header_t parsed;
    ama10_sha256_ctx_t sha;
    size_t i;
    int rc = -1, lock_held = 0, release_rc;
    jvc_lock_t lock;
    memset(&staged, 0, sizeof(staged));
    memset(&lock, 0, sizeof(lock));
    if (!path_safe(candidate_path, source_core_core_path, source_vision_mmb2_path,
                   v224_pack_path, pair_filter_descriptor_path)) return -1;
    rc = jvc_lock_acquire(candidate_path, &lock);
    if (rc != 0) return rc;
    lock_held = 1;
    if (!state_is_initialized(state) || !state->sources_bound ||
        verify_inputs_against_state(state, source_core_core_path, source_vision_mmb2_path,
                                    v224_pack_path, pair_filter_descriptor_path) != 0) {
        rc = -1; goto done;
    }
    if (checkpoint_recover_locked(candidate_path) != 0) { rc = -2; goto done; }
    if (ama10_jepa_v224_checkpoint_state_init(&staged) != 0) { rc = -3; goto done; }
    fp = fopen(candidate_path, "rb");
    if (!fp) { rc = -4; goto done; }
    if (file_size_bytes(candidate_path, &file_size) != 0 ||
        fread(header, 1, sizeof(header), fp) != sizeof(header) || parse_header(header, &parsed) != 0 ||
        !header_matches_expected(&parsed, state) ||
        checked_add_u64(JVC_HEADER_BYTES, parsed.payload_bytes, &expected_size) != 0 ||
        checked_add_u64(expected_size, JVC_TRAILER_BYTES, &expected_size) != 0 || file_size != expected_size) {
        rc = -5;
        goto done;
    }
    staged.optimizer_step = parsed.meta.optimizer_step;
    staged.sampler_epoch = parsed.meta.sampler_epoch;
    staged.next_train_record = parsed.meta.next_train_record;
    staged.train_record_count = parsed.meta.train_record_count;
    staged.sampler_seed = parsed.meta.sampler_seed;
    staged.sampler_rng_state = parsed.meta.sampler_rng_state;
    ama10_sha256_init(&sha);
    ama10_sha256_update(&sha, header, sizeof(header));
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        ama10_jepa_v224_tensor_state_t *x = &staged.tensors[i];
        if (read_float_array(fp, &sha, x->weight, x->count) != 0 ||
            read_float_array(fp, &sha, x->adam_m, x->count) != 0 ||
            read_float_array(fp, &sha, x->adam_v, x->count) != 0) {
            rc = -6;
            goto done;
        }
    }
    if (fread(trailer, 1, sizeof(trailer), fp) != sizeof(trailer) || fgetc(fp) != EOF || ferror(fp) ||
        memcmp(trailer, "ENDJ", 4) != 0) { rc = -7; goto done; }
    ama10_sha256_final(&sha, digest);
    if (!digest_equal(digest, trailer + 4) || !all_finite_state(&staged)) { rc = -8; goto done; }
    if (out_sha256 && verify_checkpoint_file(candidate_path, out_sha256, NULL) != 0) {
        rc = -10; goto done;
    }
    if (fclose(fp) != 0) { fp = NULL; rc = -9; goto done; }
    fp = NULL;

    /* Commit only after all file, source and payload checks pass. */
    state->optimizer_step = staged.optimizer_step;
    state->sampler_epoch = staged.sampler_epoch;
    state->next_train_record = staged.next_train_record;
    state->sampler_seed = staged.sampler_seed;
    state->sampler_rng_state = staged.sampler_rng_state;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t bytes = state->tensors[i].count * sizeof(float);
        memcpy(state->tensors[i].weight, staged.tensors[i].weight, bytes);
        memcpy(state->tensors[i].adam_m, staged.tensors[i].adam_m, bytes);
        memcpy(state->tensors[i].adam_v, staged.tensors[i].adam_v, bytes);
    }
    rc = 0;
done:
    if (fp && fclose(fp) != 0 && rc == 0) rc = -9;
    ama10_jepa_v224_checkpoint_state_free(&staged);
    if (lock_held) {
        release_rc = jvc_lock_release(&lock);
        if (release_rc != 0 && rc == 0) rc = -13;
    }
    return rc;
}

int ama10_jepa_v224_checkpoint_load(
    const char *candidate_path,
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path) {
    return checkpoint_load_locked_operation(candidate_path, state,
        source_core_core_path, source_vision_mmb2_path, v224_pack_path,
        pair_filter_descriptor_path, NULL);
}

int ama10_jepa_v224_checkpoint_load_with_revision(
    const char *candidate_path,
    ama10_jepa_v224_checkpoint_state_t *state,
    const char *source_core_core_path,
    const char *source_vision_mmb2_path,
    const char *v224_pack_path,
    const char *pair_filter_descriptor_path,
    uint8_t out_sha256[32]) {
    if (!out_sha256) return -1;
    return checkpoint_load_locked_operation(candidate_path, state,
        source_core_core_path, source_vision_mmb2_path, v224_pack_path,
        pair_filter_descriptor_path, out_sha256);
}

static int selftest_path_exists(const char *path) { return file_exists(path); }

static int write_unique_file(char *path, size_t cap, const char *stem, const char *extension,
                             const void *data, size_t bytes, unsigned *serial) {
    unsigned tries;
    time_t now = time(NULL);
    for (tries = 0; tries < 1000u; ++tries) {
        FILE *fp;
        unsigned id = (*serial)++;
        int n = snprintf(path, cap, "runs/acceptance_20261216/%s_%ld_%u%s",
                         stem, (long)now, id, extension);
        if (n < 0 || (size_t)n >= cap) return -1;
        if (selftest_path_exists(path)) continue;
        fp = fopen(path, "wb");
        if (!fp) continue;
        if (fwrite(data, 1, bytes, fp) != bytes) {
            fclose(fp);
            (void)remove(path);
            return -2;
        }
        if (fclose(fp) != 0) {
            (void)remove(path);
            return -2;
        }
        return 0;
    }
    return -3;
}

static int clone_file(const char *src, const char *dst) {
    FILE *in = NULL, *out = NULL;
    uint8_t block[65536];
    size_t n;
    int rc = -1;
    in = fopen(src, "rb");
    if (!in) return -1;
    if (file_exists(dst)) { fclose(in); return -2; }
    out = fopen(dst, "wb");
    if (!out) { fclose(in); return -2; }
    while ((n = fread(block, 1, sizeof(block), in)) != 0)
        if (fwrite(block, 1, n, out) != n) goto done;
    if (ferror(in) || fflush(out) != 0) goto done;
    rc = 0;
done:
    if (fclose(in) != 0) rc = -3;
    if (fclose(out) != 0) rc = -3;
    if (rc != 0) (void)remove(dst);
    return rc;
}

static int flip_file_byte(const char *path, long offset) {
    FILE *fp = fopen(path, "r+b");
    int c;
    if (!fp) return -1;
    if (fseek(fp, offset, SEEK_SET) != 0 || (c = fgetc(fp)) == EOF ||
        fseek(fp, offset, SEEK_SET) != 0 || fputc(c ^ 0x40, fp) == EOF || fflush(fp) != 0) {
        fclose(fp);
        return -2;
    }
    return fclose(fp) == 0 ? 0 : -3;
}

static int file_hash_equal(const char *path, const uint8_t expected[32]) {
    uint8_t got[32];
    return sha256_path(path, got) == 0 && digest_equal(got, expected);
}

static void fill_test_state(ama10_jepa_v224_checkpoint_state_t *state, uint32_t seed) {
    size_t t, i;
    uint32_t x = seed;
    for (t = 0; t < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++t) {
        ama10_jepa_v224_tensor_state_t *a = &state->tensors[t];
        for (i = 0; i < a->count; ++i) {
            x = x * 1664525u + 1013904223u;
            a->weight[i] = ((float)(x >> 8) / 16777216.0f - 0.5f) * 0.02f;
            x = x * 1664525u + 1013904223u;
            a->adam_m[i] = ((float)(x >> 8) / 16777216.0f - 0.5f) * 0.002f;
            x = x * 1664525u + 1013904223u;
            a->adam_v[i] = (float)(x >> 8) / 16777216.0f * 0.001f;
        }
    }
}

static int states_equal(const ama10_jepa_v224_checkpoint_state_t *a,
                        const ama10_jepa_v224_checkpoint_state_t *b) {
    size_t i;
    if (a->optimizer_step != b->optimizer_step || a->sampler_epoch != b->sampler_epoch ||
        a->next_train_record != b->next_train_record || a->train_record_count != b->train_record_count ||
        a->sampler_seed != b->sampler_seed || a->sampler_rng_state != b->sampler_rng_state) return 0;
    for (i = 0; i < AMA10_JEPA_V224_CKPT_TENSOR_COUNT; ++i) {
        size_t bytes = a->tensors[i].count * sizeof(float);
        if (memcmp(a->tensors[i].weight, b->tensors[i].weight, bytes) != 0 ||
            memcmp(a->tensors[i].adam_m, b->tensors[i].adam_m, bytes) != 0 ||
            memcmp(a->tensors[i].adam_v, b->tensors[i].adam_v, bytes) != 0) return 0;
    }
    return 1;
}

static void cleanup_test_paths(const char *ckpt, const char *core, const char *vision,
                               const char *pack, const char *filter, const char *altcore,
                               const char *altpack, const char *altfilter, const char *bad) {
    char suffix[1024];
    if (ckpt) {
        (void)remove(ckpt);
        static const char *const sfx[] = {".new", ".old", ".txn", ".txn.new", ".txn.old", ".lock"};
        size_t i;
        for (i = 0; i < sizeof(sfx) / sizeof(sfx[0]); ++i)
            if (append_suffix(suffix, sizeof(suffix), ckpt, sfx[i]) == 0) (void)remove(suffix);
    }
    if (bad) {
        (void)remove(bad);
        static const char *const sfx[] = {".new", ".old", ".txn", ".txn.new", ".txn.old", ".lock"};
        size_t i;
        for (i = 0; i < sizeof(sfx) / sizeof(sfx[0]); ++i)
            if (append_suffix(suffix, sizeof(suffix), bad, sfx[i]) == 0) (void)remove(suffix);
    }
    if (core) (void)remove(core);
    if (vision) (void)remove(vision);
    if (pack) (void)remove(pack);
    if (filter) (void)remove(filter);
    if (altcore) (void)remove(altcore);
    if (altpack) (void)remove(altpack);
    if (altfilter) (void)remove(altfilter);
}

int ama10_jepa_v224_checkpoint_self_test(void) {
    ama10_jepa_v224_checkpoint_state_t a, b, mismatch;
    char core[512] = {0}, vision[512] = {0}, pack[512] = {0}, filter[512] = {0};
    char altcore[512] = {0}, altpack[512] = {0}, altfilter[512] = {0};
    char ckpt[512] = {0}, bad[512] = {0}, lock_path[1024] = {0};
    char stage_path[1024] = {0}, txn_path[1024] = {0};
    const char core_bytes[] = "CORE-source-fixture-v1";
    const char vision_bytes[] = "MMB2-vision-fixture-v1";
    const char pack_bytes[] = "V224-pack-fixture-v1";
    const char altcore_bytes[] = "CORE-source-fixture-v2";
    const char altpack_bytes[] = "V224-pack-fixture-v2";
    const char filter_bytes[] = "V224:text-caption[utf8,nonempty];target:image:grid7x7;train_only";
    const char alt_filter_bytes[] = "V224:text-caption[utf8,nonempty];target:image:grid7x7;train_only;v2";
    const uint32_t qschema = AMA10_JEPA_QUERY_SCHEMA_VERSION;
    const uint32_t objective = 1u, filter_version = 1u;
    uint8_t original_sha[32], after_sha[32], filter_sha[32], vision_sha[32], pack_sha[32];
    uint8_t revision_before[32], revision_after[32], stage_sha[32], txn_sha[32];
    unsigned serial = 1;
    int stage = 0;
    int a_init = 0, b_init = 0, m_init = 0, rc = -1;
    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b)); memset(&mismatch, 0, sizeof(mismatch));
    g_selftest_fault_point = 0;

    if (write_unique_file(core, sizeof(core), "jepa_ckpt_core", ".ama", core_bytes, sizeof(core_bytes) - 1, &serial) != 0 ||
        write_unique_file(vision, sizeof(vision), "jepa_ckpt_vision", ".mmb2", vision_bytes, sizeof(vision_bytes) - 1, &serial) != 0 ||
        write_unique_file(pack, sizeof(pack), "jepa_ckpt_pack", ".bin", pack_bytes, sizeof(pack_bytes) - 1, &serial) != 0 ||
        write_unique_file(filter, sizeof(filter), "jepa_ckpt_filter", ".jvc", filter_bytes, sizeof(filter_bytes) - 1, &serial) != 0 ||
        write_unique_file(altcore, sizeof(altcore), "jepa_ckpt_core_alt", ".ama", altcore_bytes, sizeof(altcore_bytes) - 1, &serial) != 0 ||
        write_unique_file(altpack, sizeof(altpack), "jepa_ckpt_pack_alt", ".bin", altpack_bytes, sizeof(altpack_bytes) - 1, &serial) != 0 ||
        write_unique_file(altfilter, sizeof(altfilter), "jepa_ckpt_filter_alt", ".jvc", alt_filter_bytes, sizeof(alt_filter_bytes) - 1, &serial) != 0) goto done;
    stage = 1;
    {
        int n = snprintf(ckpt, sizeof(ckpt), "runs/acceptance_20261216/jepa_v224_state_%ld_%u.jvc", (long)time(NULL), serial++);
        if (n < 0 || (size_t)n >= sizeof(ckpt) || selftest_path_exists(ckpt)) goto done;
        n = snprintf(bad, sizeof(bad), "runs/acceptance_20261216/jepa_v224_corrupt_%ld_%u.jvc", (long)time(NULL), serial++);
        if (n < 0 || (size_t)n >= sizeof(bad) || selftest_path_exists(bad)) goto done;
    }
    if (ama10_jepa_v224_checkpoint_state_init(&a) != 0) goto done;
    a_init = 1;
    if (ama10_jepa_v224_checkpoint_state_init(&b) != 0) goto done;
    b_init = 1;
    if (ama10_jepa_v224_checkpoint_state_init(&mismatch) != 0) goto done;
    m_init = 1;
    stage = 2;
    if (ama10_jepa_v224_checkpoint_bind_sources(&a, core, vision, pack, filter,
            qschema, objective, filter_version, 12000) != 0 ||
        ama10_jepa_v224_checkpoint_bind_sources(&b, core, vision, pack, filter,
            qschema, objective, filter_version, 12000) != 0) goto done;
    if (sha256_path(filter, filter_sha) != 0 || sha256_path(vision, vision_sha) != 0 ||
        sha256_path(pack, pack_sha) != 0) goto done;
    stage = 3;
    a.optimizer_step = 37;
    a.sampler_epoch = 4;
    a.next_train_record = 961;
    a.sampler_seed = 0x123456789abcdef0ULL;
    a.sampler_rng_state = 0x0fedcba987654321ULL;
    fill_test_state(&a, 0xA11CE55u);
    if (ama10_jepa_v224_checkpoint_save_atomic(ckpt, &a, core, vision, pack, filter) != 0 ||
        sha256_path(ckpt, original_sha) != 0 ||
        ama10_jepa_v224_checkpoint_load(ckpt, &b, core, vision, pack, filter) != 0 ||
        !states_equal(&a, &b) ||
        ama10_jepa_v224_checkpoint_revision(ckpt, core, vision, pack, filter,
                                             revision_before) != 0 ||
        !digest_equal(original_sha, revision_before)) goto done;
    stage = 4;

    /* A second writer must fail while the exclusive lock is held and leave
       the committed candidate and its transaction artifacts untouched. */
    if (append_suffix(lock_path, sizeof(lock_path), ckpt, ".lock") != 0) goto done;
    {
        FILE *lock_file = fopen(lock_path, "wx");
        size_t written;
        int close_rc;
        if (!lock_file) goto done;
        written = fwrite("JVL1 selftest\n", 1, sizeof("JVL1 selftest\n") - 1, lock_file);
        close_rc = fclose(lock_file);
        if (written != sizeof("JVL1 selftest\n") - 1 || close_rc != 0) goto done;
    }
    a.optimizer_step = 38;
    if (ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &a, core, vision,
            pack, filter, revision_before, revision_after) != AMA10_JEPA_V224_CKPT_ERR_LOCKED ||
        ama10_jepa_v224_checkpoint_revision(ckpt, core, vision, pack, filter,
            revision_after) != AMA10_JEPA_V224_CKPT_ERR_LOCKED ||
        !file_hash_equal(ckpt, original_sha) || remove(lock_path) != 0) goto done;
    a.optimizer_step = 37;

    /* Candidate-side transaction names cannot alias any source, including the
       final filter descriptor. */
    {
        static const char *const sidecar_suffixes[] = {
            ".new", ".old", ".txn", ".txn.new", ".txn.old", ".lock"
        };
        char alias[1024];
        for (size_t i = 0; i < sizeof(sidecar_suffixes) / sizeof(sidecar_suffixes[0]); ++i) {
            if (append_suffix(alias, sizeof(alias), ckpt, sidecar_suffixes[i]) != 0 ||
                ama10_jepa_v224_checkpoint_paths_valid(ckpt, core, vision, alias, filter) == 0 ||
                ama10_jepa_v224_checkpoint_paths_valid(ckpt, core, vision, pack, alias) == 0 ||
                ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &a,
                    core, vision, alias, filter, revision_before, after_sha) == 0)
                goto done;
        }
        if (!file_hash_equal(pack, pack_sha) || !file_hash_equal(filter, filter_sha) ||
            !file_hash_equal(ckpt, original_sha)) goto done;
    }

    /* The startup recovery entry point has no source-path arguments. It must
       preserve unknown files at sidecar names instead of deleting them. */
    if (append_suffix(stage_path, sizeof(stage_path), bad, ".new") != 0) goto done;
    {
        FILE *stage_file = fopen(stage_path, "wb");
        size_t written;
        int close_rc;
        if (!stage_file) goto done;
        written = fwrite(pack_bytes, 1, sizeof(pack_bytes) - 1, stage_file);
        close_rc = fclose(stage_file);
        if (written != sizeof(pack_bytes) - 1 || close_rc != 0 ||
            sha256_path(stage_path, stage_sha) != 0 ||
            ama10_jepa_v224_checkpoint_recover(bad) == 0 ||
            !file_hash_equal(stage_path, stage_sha)) goto done;
        (void)remove(stage_path);
    }

    /* A different source, pack, or pair-filter identity must leave bytes/state untouched. */
    if (ama10_jepa_v224_checkpoint_bind_sources(&mismatch, altcore, vision, pack, filter,
            qschema, objective, filter_version, 12000) != 0) goto done;
    mismatch.optimizer_step = 909;
    mismatch.tensors[0].weight[0] = 123.0f;
    if (ama10_jepa_v224_checkpoint_load(ckpt, &mismatch, altcore, vision, pack, filter) == 0 ||
        mismatch.optimizer_step != 909 || mismatch.tensors[0].weight[0] != 123.0f ||
        !file_hash_equal(ckpt, original_sha)) goto done;
    if (ama10_jepa_v224_checkpoint_load(ckpt, &b, core, vision, altpack, filter) == 0 ||
        !file_hash_equal(ckpt, original_sha)) goto done;
    if (ama10_jepa_v224_checkpoint_load(ckpt, &b, core, vision, pack, altfilter) == 0 ||
        !file_hash_equal(ckpt, original_sha)) goto done;
    stage = 5;

    if (clone_file(ckpt, bad) != 0 || flip_file_byte(bad, (long)JVC_HEADER_BYTES + 13L) != 0 ||
        sha256_path(bad, after_sha) != 0) goto done;
    b.optimizer_step = 777;
    if (ama10_jepa_v224_checkpoint_load(bad, &b, core, vision, pack, filter) == 0 ||
        b.optimizer_step != 777 ||
        !file_hash_equal(bad, after_sha)) goto done;
    stage = 6;

    if (ama10_jepa_v224_checkpoint_save_atomic("runs/acceptance_20261216/candidate.ama",
            &a, core, vision, pack, filter) == 0 ||
        ama10_jepa_v224_checkpoint_recover("runs/acceptance_20261216/protected_baseline.ama.rollback") == 0)
        goto done;
    /* Candidate paths may not alias any bound source, including a .jvc filter file. */
    b.optimizer_step = 778;
    if (ama10_jepa_v224_checkpoint_save_atomic(filter, &a, core, vision, pack, filter) == 0 ||
        ama10_jepa_v224_checkpoint_load(filter, &b, core, vision, pack, filter) == 0 ||
        b.optimizer_step != 778 || !file_hash_equal(filter, filter_sha)) goto done;
    if (ama10_jepa_v224_checkpoint_recover(filter) == 0 ||
        !file_hash_equal(filter, filter_sha) ||
        ama10_jepa_v224_checkpoint_recover(vision) == 0 ||
        !file_hash_equal(vision, vision_sha) ||
        ama10_jepa_v224_checkpoint_recover(pack) == 0 ||
        !file_hash_equal(pack, pack_sha)) goto done;
    stage = 7;

    /* First writer commits against the observed revision. A second writer
       holding the old revision is rejected, rather than replacing that commit. */
    a.optimizer_step = 38;
    a.next_train_record = 962;
    if (ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &a, core, vision,
            pack, filter, revision_before, revision_after) != 0 ||
        digest_equal(revision_before, revision_after) ||
        !file_hash_equal(ckpt, revision_after)) goto done;
    b.optimizer_step = 39;
    if (ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &b, core, vision,
            pack, filter, revision_before, after_sha) != AMA10_JEPA_V224_CKPT_ERR_STALE ||
        !file_hash_equal(ckpt, revision_after)) goto done;
    memcpy(original_sha, revision_after, 32);
    stage = 8;

    /* Fault before the JTX1 commit point leaves the previous candidate bytes intact. */
    a.optimizer_step = 39;
    a.next_train_record = 963;
    g_selftest_fault_point = 1;
    if (ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &a, core, vision,
            pack, filter, revision_after, after_sha) != -5 ||
        !file_hash_equal(ckpt, original_sha)) goto done;

    /* Simulated crash after JTX1 promotion. A stale lock blocks recovery and
       leaves both target and transaction bytes intact until explicitly cleared. */
    g_selftest_fault_point = 2;
    if (ama10_jepa_v224_checkpoint_save_atomic_if_unchanged(ckpt, &a, core, vision,
            pack, filter, revision_after, after_sha) != -7 ||
        !file_hash_equal(ckpt, original_sha) ||
        append_suffix(stage_path, sizeof(stage_path), ckpt, ".new") != 0 ||
        append_suffix(txn_path, sizeof(txn_path), ckpt, ".txn") != 0 ||
        sha256_path(stage_path, stage_sha) != 0 || sha256_path(txn_path, txn_sha) != 0) goto done;
    {
        FILE *stale_lock = fopen(lock_path, "wx");
        size_t written;
        int close_rc;
        if (!stale_lock) goto done;
        written = fwrite("JVL1 stale-test\n", 1, sizeof("JVL1 stale-test\n") - 1,
                         stale_lock);
        close_rc = fclose(stale_lock);
        if (written != sizeof("JVL1 stale-test\n") - 1 || close_rc != 0) goto done;
    }
    if (ama10_jepa_v224_checkpoint_recover(ckpt) != AMA10_JEPA_V224_CKPT_ERR_LOCKED ||
        !file_hash_equal(ckpt, original_sha) || !file_hash_equal(stage_path, stage_sha) ||
        !file_hash_equal(txn_path, txn_sha) || !file_hash_equal(pack, pack_sha) ||
        remove(lock_path) != 0 || ama10_jepa_v224_checkpoint_recover(ckpt) != 0 ||
        ama10_jepa_v224_checkpoint_load(ckpt, &b, core, vision, pack, filter) != 0 ||
        b.optimizer_step != 39 || b.next_train_record != 963) goto done;
    stage = 9;
    rc = 0;
done:
    if (rc == 0)
        fprintf(stderr, "[JEPA-V224-CHECKPOINT-SELF-TEST] PASS tensors=%u roundtrip/path+sidecar alias reject/revision CAS/stale writer lock/stale-lock recovery/fault recovery\n",
                (unsigned)AMA10_JEPA_V224_CKPT_TENSOR_COUNT);
    else
        fprintf(stderr, "[JEPA-V224-CHECKPOINT-SELF-TEST] FAIL stage=%d rc=%d\n", stage, rc);
    g_selftest_fault_point = 0;
    if (a_init) ama10_jepa_v224_checkpoint_state_free(&a);
    if (b_init) ama10_jepa_v224_checkpoint_state_free(&b);
    if (m_init) ama10_jepa_v224_checkpoint_state_free(&mismatch);
    cleanup_test_paths(ckpt[0] ? ckpt : NULL, core[0] ? core : NULL,
        vision[0] ? vision : NULL, pack[0] ? pack : NULL, filter[0] ? filter : NULL,
        altcore[0] ? altcore : NULL, altpack[0] ? altpack : NULL,
        altfilter[0] ? altfilter : NULL,
        bad[0] ? bad : NULL);
    return rc;
}
