/* artichoke_store.c: Artichoke on-disk vectorized semantic database storage engine.
 * Zero-SQLite, crash-safe MVCC ping-pong SHA3-512 superblocks, 64-byte cache-line hot records,
 * 64-byte aligned IEEE-754 F16 VEX SIMD vector slabs, zero-copy F16 vocabulary hash table,
 * physical zero-wipe secure-delete, and single-file .art archive backup/restore/merge. */
#define _POSIX_C_SOURCE 200809L
#include "artichoke_internal.h"
#include "crypto.h"
#include "pool.h"
#include "sha256.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ---- utility helpers -------------------------------------------------------------------- */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t fnv64(const void *data, size_t n)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static uint32_t stride_for_dim(size_t dim)
{
    size_t s = (dim + ART_VEC_STRIDE_ALIGN - 1u) & ~(size_t)(ART_VEC_STRIDE_ALIGN - 1u);
    return (uint32_t)(s ? s : ART_VEC_STRIDE_ALIGN);
}

static uint64_t align_up_64(uint64_t n)
{
    return (n + 63ull) & ~63ull;
}

xksm_status art__fail(art_db *db, xksm_status s, const char *fmt, ...)
{
    if (db) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(db->err, sizeof db->err, fmt, ap);
        va_end(ap);
    }
    return s;
}

const char *art_errmsg(const art_db *db)
{
    return (db && db->err[0]) ? db->err : "ok";
}

const char *art_path(const art_db *db)
{
    return db ? db->dir : "";
}

int art_schema_version(const art_db *db)
{
    return db ? (int)db->sb.schema : 0;
}

uint64_t art_generation(const art_db *db)
{
    return db ? db->sb.generation : 0;
}

int art__mkdir_p(const char *path)
{
    if (!path || !*path)
        return 0;
    char buf[4096];
    size_t n = strlen(path);
    if (n >= sizeof buf)
        return 0;
    memcpy(buf, path, n + 1);
    for (size_t i = 1; i < n; ++i) {
        if (buf[i] == '/') {
            buf[i] = 0;
            if (mkdir(buf, 0700) != 0 && errno != EEXIST)
                return 0;
            buf[i] = '/';
        }
    }
    if (mkdir(buf, 0700) != 0 && errno != EEXIST)
        return 0;
    return 1;
}

int art__pwrite_all(int fd, const void *buf, size_t n, uint64_t off)
{
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        if (w == 0)
            return 0;
        done += (size_t)w;
    }
    return 1;
}

int art__pread_all(int fd, void *buf, size_t n, uint64_t off)
{
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR)
                continue;
            return 0;
        }
        if (r == 0)
            return 0;
        done += (size_t)r;
    }
    return 1;
}

static int art__fdatasync(int fd)
{
    if (fd < 0)
        return 1;
    for (;;) {
        if (fdatasync(fd) == 0)
            return 1;
        if (errno == EINTR)
            continue;
        if (errno == EINVAL || errno == EROFS)
            return 1;
        return 0;
    }
}

static int art__fsync_fd(int fd)
{
    if (fd < 0)
        return 1;
    for (;;) {
        if (fsync(fd) == 0)
            return 1;
        if (errno == EINTR)
            continue;
        if (errno == EINVAL || errno == EROFS)
            return 1;
        return 0;
    }
}

static int art__fsync_dir_of(const char *path)
{
    char dir[4200];
    const char *slash = strrchr(path, '/');
    if (slash) {
        size_t n = (size_t)(slash - path);
        if (n == 0) {
            dir[0] = '/';
            dir[1] = 0;
        } else if (n < sizeof dir) {
            memcpy(dir, path, n);
            dir[n] = 0;
        } else {
            return 1;
        }
    } else {
        dir[0] = '.';
        dir[1] = 0;
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0)
        return 1;
    int ok = art__fsync_fd(dfd);
    close(dfd);
    return ok;
}

int art__write_file_atomic(const char *path, const void *data, size_t len)
{
    char tmp[4200];
    static unsigned seq = 0;
    int fd = -1;
    for (int attempt = 0; attempt < 32; ++attempt) {
        unsigned s = __atomic_fetch_add(&seq, 1u, __ATOMIC_RELAXED);
        int n = snprintf(tmp, sizeof tmp, "%s.tmp.%ld.%u", path, (long)getpid(), s);
        if (n < 0 || (size_t)n >= sizeof tmp)
            return 0;
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0)
            break;
        if (errno != EEXIST)
            return 0;
    }
    if (fd < 0)
        return 0;
    int ok = len == 0 || art__pwrite_all(fd, data, len, 0);
    if (ok && !art__fsync_fd(fd))
        ok = 0;
    if (close(fd) != 0)
        ok = 0;
    if (!ok || rename(tmp, path) != 0) {
        unlink(tmp);
        return 0;
    }
    (void)art__fsync_dir_of(path);
    return 1;
}

static int file_path(const art_db *db, const char *name, char *out, size_t cap)
{
    int n = snprintf(out, cap, "%s/%s", db->dir, name);
    return n > 0 && (size_t)n < cap;
}

static int open_slab_fd(const art_db *db, const char *name, int read_only)
{
    char p[4200];
    if (!file_path(db, name, p, sizeof p))
        return -1;
    int flags = read_only ? (O_RDONLY | O_CLOEXEC) : (O_RDWR | O_CREAT | O_CLOEXEC);
    return open(p, flags, 0600);
}

void art__unmap(art_mmap *m)
{
    if (!m)
        return;
    if (m->ptr && m->ptr != MAP_FAILED && m->map_len > 0)
        munmap(m->ptr, m->map_len);
    m->ptr = NULL;
    m->map_len = 0;
}

static void close_mmap(art_mmap *m)
{
    if (!m)
        return;
    art__unmap(m);
    if (m->fd >= 0) {
        close(m->fd);
        m->fd = -1;
    }
    m->file_len = 0;
}

/* Ensure slab file is at least min_len bytes (when writable) and mapped cleanly.
 * Uses geometric over-allocation on writes so remaps are O(log N). */
int art__remap(art_mmap *m, uint64_t min_len, int writable)
{
    if (!m || m->fd < 0)
        return 0;
    struct stat st;
    if (fstat(m->fd, &st) != 0)
        return 0;
    uint64_t cur = (uint64_t)(st.st_size > 0 ? st.st_size : 0);
    if (writable && cur < min_len) {
        uint64_t target = cur ? cur : 4096ull;
        while (target < min_len) {
            if (target < (16ull << 20))
                target *= 2ull;
            else
                target += (16ull << 20);
        }
        if (ftruncate(m->fd, (off_t)target) != 0)
            return 0;
        cur = target;
    }
    m->file_len = cur;
    if (cur == 0) {
        art__unmap(m);
        return 1;
    }
    if (m->ptr && m->map_len >= cur)
        return 1;
    art__unmap(m);
    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void *p = mmap(NULL, (size_t)cur, prot, MAP_SHARED, m->fd, 0);
    if (p == MAP_FAILED)
        return 0;
    m->ptr = p;
    m->map_len = (size_t)cur;
    return 1;
}

/* ---- superblock validation & commit ----------------------------------------------------- */

static int super_valid(const art_superblock *sb)
{
    if (!sb)
        return 0;
    if (memcmp(sb->magic, ART_MAGIC, ART_MAGIC_LEN) != 0)
        return 0;
    if (sb->version != ART_FORMAT_VERSION)
        return 0;
    uint8_t digest[64];
    xksm__sha3_512(sb, offsetof(art_superblock, sha3_512), digest);
    return memcmp(digest, sb->sha3_512, 64) == 0;
}

static void super_seal(art_superblock *sb)
{
    memcpy(sb->magic, ART_MAGIC, ART_MAGIC_LEN);
    sb->version = ART_FORMAT_VERSION;
    sb->schema = XKSM_SCHEMA_VERSION;
    xksm__sha3_512(sb, offsetof(art_superblock, sha3_512), sb->sha3_512);
}

static int super_read_best(art_db *db, art_superblock *out, int *found_any)
{
    art_superblock s[2];
    int ok[2] = {0, 0};
    for (int i = 0; i < 2; ++i) {
        if (db->super_fd[i] >= 0 && art__pread_all(db->super_fd[i], &s[i], sizeof s[i], 0))
            ok[i] = super_valid(&s[i]);
    }
    if (found_any)
        *found_any = ok[0] || ok[1];
    if (ok[0] && ok[1]) {
        *out = (s[1].generation > s[0].generation) ? s[1] : s[0];
        return 1;
    }
    if (ok[0]) {
        *out = s[0];
        return 1;
    }
    if (ok[1]) {
        *out = s[1];
        return 1;
    }
    return 0;
}

static uint64_t super_peek_gen(const art_db *db)
{
    uint64_t g0 = 0, g1 = 0;
    if (db->super_map[0])
        g0 = __atomic_load_n(&db->super_map[0]->generation, __ATOMIC_ACQUIRE);
    if (db->super_map[1])
        g1 = __atomic_load_n(&db->super_map[1]->generation, __ATOMIC_ACQUIRE);
    return g1 > g0 ? g1 : g0;
}

/* ---- auxiliary table serialization (ns.tbl, models.tbl, sessions.idx, kv.bin) ----------- */

static void free_ns(art_db *db)
{
    for (uint32_t i = 0; i < db->n_ns; ++i)
        free(db->ns_names[i]);
    free(db->ns_names);
    db->ns_names = NULL;
    db->n_ns = db->cap_ns = 0;
}

static int ns_push_internal(art_db *db, const char *s, size_t len)
{
    if (db->n_ns == db->cap_ns) {
        uint32_t nc = db->cap_ns ? db->cap_ns * 2u : 16u;
        char **nv = realloc(db->ns_names, (size_t)nc * sizeof *nv);
        if (!nv)
            return 0;
        db->ns_names = nv;
        db->cap_ns = nc;
    }
    char *cp = malloc(len + 1);
    if (!cp)
        return 0;
    memcpy(cp, s, len);
    cp[len] = 0;
    db->ns_names[db->n_ns++] = cp;
    return 1;
}

static int load_ns_tbl(art_db *db)
{
    free_ns(db);
    char p[4200];
    if (!file_path(db, "ns.tbl", p, sizeof p))
        return 0;
    FILE *f = fopen(p, "rb");
    if (!f) {
        /* Fresh store: id 0 = "default" */
        return ns_push_internal(db, "default", 7);
    }
    uint32_t n = 0;
    if (fread(&n, sizeof n, 1, f) != 1) {
        fclose(f);
        return ns_push_internal(db, "default", 7);
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len = 0;
        if (fread(&len, sizeof len, 1, f) != 1 || len > 4096u) {
            fclose(f);
            return 0;
        }
        char buf[4097];
        if (len > 0 && fread(buf, 1, len, f) != len) {
            fclose(f);
            return 0;
        }
        buf[len] = 0;
        if (!ns_push_internal(db, buf, len)) {
            fclose(f);
            return 0;
        }
    }
    fclose(f);
    if (db->n_ns == 0)
        return ns_push_internal(db, "default", 7);
    return 1;
}

static int save_ns_tbl(art_db *db)
{
    size_t sz = sizeof(uint32_t);
    for (uint32_t i = 0; i < db->n_ns; ++i)
        sz += sizeof(uint32_t) + strlen(db->ns_names[i]);
    uint8_t *buf = malloc(sz);
    if (!buf)
        return 0;
    size_t off = 0;
    uint32_t n = db->n_ns;
    memcpy(buf + off, &n, sizeof n);
    off += sizeof n;
    for (uint32_t i = 0; i < db->n_ns; ++i) {
        uint32_t l = (uint32_t)strlen(db->ns_names[i]);
        memcpy(buf + off, &l, sizeof l);
        off += sizeof l;
        memcpy(buf + off, db->ns_names[i], l);
        off += l;
    }
    char p[4200];
    int ok = file_path(db, "ns.tbl", p, sizeof p) && art__write_file_atomic(p, buf, off);
    free(buf);
    if (ok)
        db->ns_dirty = 0;
    return ok;
}

static void close_all_models(art_db *db)
{
    for (uint32_t i = 0; i < db->n_models; ++i) {
        close_mmap(&db->models[i].vecs);
        close_mmap(&db->models[i].bits);
        close_mmap(&db->models[i].q4);
        close_mmap(&db->models[i].q4n);
        close_mmap(&db->models[i].bin);
    }
    memset(db->models, 0, sizeof db->models);
    for (uint32_t i = 0; i < ART_MAX_MODELS; ++i) {
        db->models[i].vecs.fd = -1;
        db->models[i].bits.fd = -1;
        db->models[i].q4.fd = -1;
        db->models[i].q4n.fd = -1;
        db->models[i].bin.fd = -1;
    }
    db->n_models = 0;
}

static int open_quant_slabs_writable(art_db *db, art_model_slab *ms, uint64_t slots)
{
    if (db->read_only)
        return 0;
    if (ms->q4.fd < 0)
        ms->q4.fd = open_slab_fd(db, "vectors.q4", 0);
    if (ms->q4n.fd < 0)
        ms->q4n.fd = open_slab_fd(db, "vectors.q4n", 0);
    if (ms->bin.fd < 0)
        ms->bin.fd = open_slab_fd(db, "vectors.bin", 0);
    if (ms->q4.fd < 0 || ms->q4n.fd < 0 || ms->bin.fd < 0)
        return 0;
    uint64_t n = slots ? slots : 1ull;
    if (!art__remap(&ms->q4, n * 64ull, 1) || !art__remap(&ms->q4n, n * 4ull, 1) ||
        !art__remap(&ms->bin, n * 16ull, 1))
        return 0;
    return 1;
}

static int open_model_slabs(art_db *db, uint32_t idx)
{
    art_model_slab *ms = &db->models[idx];
    char vname[64], bname[64];
    if (idx == 0) {
        snprintf(vname, sizeof vname, "vectors.f16");
    } else {
        snprintf(vname, sizeof vname, "vec_%u.f16", idx);
        snprintf(bname, sizeof bname, "vec_%u.bits", idx);
    }
    if (ms->vecs.fd < 0)
        ms->vecs.fd = open_slab_fd(db, vname, db->read_only);
    if (ms->vecs.fd >= 0) {
        uint64_t need = (ms->dim > 0) ? (db->sb.mem_slot_count * (uint64_t)ms->stride_u16 * 2ull) : 0ull;
        if (!art__remap(&ms->vecs, need, !db->read_only))
            return 0;
    }
    if (idx == 0 && ms->dim == 128u) {
        char pq4[4200], pq4n[4200], pbin[4200];
        struct stat s1, s2, s3;
        if (file_path(db, "vectors.q4", pq4, sizeof pq4) &&
            file_path(db, "vectors.q4n", pq4n, sizeof pq4n) &&
            file_path(db, "vectors.bin", pbin, sizeof pbin) &&
            stat(pq4, &s1) == 0 && stat(pq4n, &s2) == 0 && stat(pbin, &s3) == 0 &&
            s1.st_size > 0 && s2.st_size > 0 && s3.st_size > 0) {
            if (ms->q4.fd < 0)
                ms->q4.fd = open_slab_fd(db, "vectors.q4", db->read_only);
            if (ms->q4n.fd < 0)
                ms->q4n.fd = open_slab_fd(db, "vectors.q4n", db->read_only);
            if (ms->bin.fd < 0)
                ms->bin.fd = open_slab_fd(db, "vectors.bin", db->read_only);
            if (ms->q4.fd >= 0 && ms->q4n.fd >= 0 && ms->bin.fd >= 0) {
                uint64_t n = db->sb.mem_slot_count;
                if (!art__remap(&ms->q4, n * 64ull, !db->read_only) ||
                    !art__remap(&ms->q4n, n * 4ull, !db->read_only) ||
                    !art__remap(&ms->bin, n * 16ull, !db->read_only)) {
                    close_mmap(&ms->q4);
                    close_mmap(&ms->q4n);
                    close_mmap(&ms->bin);
                }
            } else {
                close_mmap(&ms->q4);
                close_mmap(&ms->q4n);
                close_mmap(&ms->bin);
            }
        }
    }
    if (idx > 0) {
        if (ms->bits.fd < 0)
            ms->bits.fd = open_slab_fd(db, bname, db->read_only);
        if (ms->bits.fd >= 0) {
            uint64_t bneed = (db->sb.mem_slot_count + 7ull) / 8ull;
            if (!art__remap(&ms->bits, bneed, !db->read_only))
                return 0;
        }
    }
    return 1;
}

static int load_models_tbl(art_db *db)
{
    close_all_models(db);
    char p[4200];
    if (!file_path(db, "models.tbl", p, sizeof p))
        return 0;
    FILE *f = fopen(p, "rb");
    if (!f) {
        /* Default model 0 = XKSM_SEMANTIC_MODEL */
        snprintf(db->models[0].name, sizeof db->models[0].name, "%s", XKSM_SEMANTIC_MODEL);
        db->models[0].model_id = 0;
        db->models[0].dim = 0;
        db->models[0].stride_u16 = 0;
        db->models[0].count = 0;
        db->n_models = 1;
        return open_model_slabs(db, 0);
    }
    uint32_t n = 0;
    if (fread(&n, sizeof n, 1, f) != 1 || n == 0 || n > ART_MAX_MODELS) {
        fclose(f);
        snprintf(db->models[0].name, sizeof db->models[0].name, "%s", XKSM_SEMANTIC_MODEL);
        db->models[0].model_id = 0;
        db->models[0].dim = 0;
        db->models[0].stride_u16 = 0;
        db->models[0].count = 0;
        /* Self-heal from vocab.f16 + meta_hot.idx if models.tbl was truncated on crash */
        if (db->vocab.ptr && db->vocab.file_len >= sizeof(art_vocab_hdr)) {
            const art_vocab_hdr *vh = (const art_vocab_hdr *)db->vocab.ptr;
            if (!memcmp(vh->magic, ART_VOCAB_MAGIC, 8) && vh->dim > 0 &&
                vh->stride_u16 >= vh->dim) {
                char vp[4200];
                struct stat vst;
                if (file_path(db, "vectors.f16", vp, sizeof vp) && stat(vp, &vst) == 0 &&
                    (uint64_t)vst.st_size >= (uint64_t)vh->stride_u16 * 2ull) {
                    uint64_t cnt = 0;
                    if (db->meta_hot.ptr) {
                        const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
                        for (uint64_t s = 0; s < db->sb.mem_slot_count; ++s)
                            if (mh[s].id > 0 && mh[s].state == XKSM_STATE_ACTIVE && mh[s].has_vec)
                                cnt++;
                    }
                    if (cnt > 0) {
                        db->models[0].dim = vh->dim;
                        db->models[0].stride_u16 = vh->stride_u16;
                        db->models[0].count = cnt;
                    }
                }
            }
        }
        db->n_models = 1;
        return open_model_slabs(db, 0);
    }
    for (uint32_t i = 0; i < n; ++i) {
        art_model_slab *ms = &db->models[i];
        if (fread(ms->name, 1, sizeof ms->name, f) != sizeof ms->name ||
            fread(&ms->model_id, sizeof ms->model_id, 1, f) != 1 ||
            fread(&ms->dim, sizeof ms->dim, 1, f) != 1 ||
            fread(&ms->stride_u16, sizeof ms->stride_u16, 1, f) != 1 ||
            fread(&ms->count, sizeof ms->count, 1, f) != 1) {
            fclose(f);
            return 0;
        }
        ms->name[sizeof ms->name - 1] = 0;
        db->n_models = i + 1u;
        if (!open_model_slabs(db, i)) {
            fclose(f);
            return 0;
        }
    }
    fclose(f);
    return 1;
}

static int save_models_tbl(art_db *db)
{
    size_t rec_sz = sizeof(db->models[0].name) + sizeof(uint32_t) * 3u + sizeof(uint64_t);
    size_t sz = sizeof(uint32_t) + (size_t)db->n_models * rec_sz;
    uint8_t *buf = malloc(sz);
    if (!buf)
        return 0;
    size_t off = 0;
    uint32_t n = db->n_models;
    memcpy(buf + off, &n, sizeof n);
    off += sizeof n;
    for (uint32_t i = 0; i < db->n_models; ++i) {
        const art_model_slab *ms = &db->models[i];
        memcpy(buf + off, ms->name, sizeof ms->name);
        off += sizeof ms->name;
        memcpy(buf + off, &ms->model_id, sizeof ms->model_id);
        off += sizeof ms->model_id;
        memcpy(buf + off, &ms->dim, sizeof ms->dim);
        off += sizeof ms->dim;
        memcpy(buf + off, &ms->stride_u16, sizeof ms->stride_u16);
        off += sizeof ms->stride_u16;
        memcpy(buf + off, &ms->count, sizeof ms->count);
        off += sizeof ms->count;
    }
    char p[4200];
    int ok = file_path(db, "models.tbl", p, sizeof p) && art__write_file_atomic(p, buf, off);
    free(buf);
    if (ok)
        db->models_dirty = 0;
    return ok;
}

static void free_kvs(art_db *db)
{
    for (size_t i = 0; i < db->n_kv; ++i) {
        free(db->kvs[i].key);
        free(db->kvs[i].val);
    }
    free(db->kvs);
    db->kvs = NULL;
    db->n_kv = db->cap_kv = 0;
}

static int load_kv_bin(art_db *db)
{
    free_kvs(db);
    char p[4200];
    if (!file_path(db, "kv.bin", p, sizeof p))
        return 0;
    FILE *f = fopen(p, "rb");
    if (!f)
        return 1;
    uint32_t n = 0;
    if (fread(&n, sizeof n, 1, f) != 1) {
        fclose(f);
        return 1;
    }
    if (n > 0) {
        db->kvs = calloc(n, sizeof *db->kvs);
        if (!db->kvs) {
            fclose(f);
            return 0;
        }
        db->cap_kv = n;
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t kl = 0, vl = 0;
        if (fread(&kl, sizeof kl, 1, f) != 1 || fread(&vl, sizeof vl, 1, f) != 1 ||
            kl > (1u << 20) || vl > (64u << 20)) {
            fclose(f);
            return 0;
        }
        char *k = malloc((size_t)kl + 1u);
        uint8_t *v = malloc(vl ? vl : 1u);
        if (!k || !v || (kl > 0 && fread(k, 1, kl, f) != kl) ||
            (vl > 0 && fread(v, 1, vl, f) != vl)) {
            free(k);
            free(v);
            fclose(f);
            return 0;
        }
        k[kl] = 0;
        db->kvs[db->n_kv++] = (art_kv_entry){k, kl, v, vl};
    }
    fclose(f);
    return 1;
}

static int save_kv_bin(art_db *db)
{
    size_t sz = sizeof(uint32_t);
    for (size_t i = 0; i < db->n_kv; ++i)
        sz += sizeof(uint32_t) * 2u + db->kvs[i].key_len + db->kvs[i].val_len;
    uint8_t *buf = malloc(sz);
    if (!buf)
        return 0;
    size_t off = 0;
    uint32_t n = (uint32_t)db->n_kv;
    memcpy(buf + off, &n, sizeof n);
    off += sizeof n;
    for (size_t i = 0; i < db->n_kv; ++i) {
        uint32_t kl = (uint32_t)db->kvs[i].key_len;
        uint32_t vl = (uint32_t)db->kvs[i].val_len;
        memcpy(buf + off, &kl, sizeof kl);
        off += sizeof kl;
        memcpy(buf + off, &vl, sizeof vl);
        off += sizeof vl;
        if (kl) {
            memcpy(buf + off, db->kvs[i].key, kl);
            off += kl;
        }
        if (vl) {
            memcpy(buf + off, db->kvs[i].val, vl);
            off += vl;
        }
    }
    char p[4200];
    int ok = file_path(db, "kv.bin", p, sizeof p) && art__write_file_atomic(p, buf, off);
    free(buf);
    if (ok)
        db->kv_dirty = 0;
    return ok;
}

static void free_sessions(art_db *db)
{
    for (size_t i = 0; i < db->n_sess; ++i) {
        free(db->sessions[i].harness);
        free(db->sessions[i].id);
        free(db->sessions[i].cwd);
    }
    free(db->sessions);
    db->sessions = NULL;
    db->n_sess = db->cap_sess = 0;
}

static int load_sessions_idx(art_db *db)
{
    free_sessions(db);
    char p[4200];
    if (!file_path(db, "sessions.idx", p, sizeof p))
        return 0;
    FILE *f = fopen(p, "rb");
    if (!f)
        return 1;
    uint32_t n = 0;
    if (fread(&n, sizeof n, 1, f) != 1) {
        fclose(f);
        return 1;
    }
    if (n > 0) {
        db->sessions = calloc(n, sizeof *db->sessions);
        if (!db->sessions) {
            fclose(f);
            return 0;
        }
        db->cap_sess = n;
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t hl = 0, il = 0, cl = 0, has_cwd = 0;
        int64_t fu = 0, lu = 0, tr = 0;
        if (fread(&hl, sizeof hl, 1, f) != 1 || fread(&il, sizeof il, 1, f) != 1 ||
            fread(&cl, sizeof cl, 1, f) != 1 || fread(&has_cwd, sizeof has_cwd, 1, f) != 1 ||
            fread(&fu, sizeof fu, 1, f) != 1 || fread(&lu, sizeof lu, 1, f) != 1 ||
            fread(&tr, sizeof tr, 1, f) != 1 || hl > 4096u || il > 4096u || cl > 65536u) {
            fclose(f);
            return 0;
        }
        char *h = malloc((size_t)hl + 1u);
        char *id = malloc((size_t)il + 1u);
        char *c = has_cwd ? malloc((size_t)cl + 1u) : NULL;
        if (!h || !id || (has_cwd && !c) || (hl && fread(h, 1, hl, f) != hl) ||
            (il && fread(id, 1, il, f) != il) || (has_cwd && cl && fread(c, 1, cl, f) != cl)) {
            free(h);
            free(id);
            free(c);
            fclose(f);
            return 0;
        }
        h[hl] = 0;
        id[il] = 0;
        if (c)
            c[cl] = 0;
        db->sessions[db->n_sess++] = (art_sess_entry){h, id, c, fu, lu, tr};
    }
    fclose(f);
    return 1;
}

static int save_sessions_idx(art_db *db)
{
    size_t sz = sizeof(uint32_t);
    for (size_t i = 0; i < db->n_sess; ++i) {
        sz += sizeof(uint32_t) * 4u + sizeof(int64_t) * 3u + strlen(db->sessions[i].harness) +
              strlen(db->sessions[i].id) + (db->sessions[i].cwd ? strlen(db->sessions[i].cwd) : 0u);
    }
    uint8_t *buf = malloc(sz);
    if (!buf)
        return 0;
    size_t off = 0;
    uint32_t n = (uint32_t)db->n_sess;
    memcpy(buf + off, &n, sizeof n);
    off += sizeof n;
    for (size_t i = 0; i < db->n_sess; ++i) {
        const art_sess_entry *s = &db->sessions[i];
        uint32_t hl = (uint32_t)strlen(s->harness);
        uint32_t il = (uint32_t)strlen(s->id);
        uint32_t has_cwd = s->cwd ? 1u : 0u;
        uint32_t cl = s->cwd ? (uint32_t)strlen(s->cwd) : 0u;
        memcpy(buf + off, &hl, sizeof hl); off += sizeof hl;
        memcpy(buf + off, &il, sizeof il); off += sizeof il;
        memcpy(buf + off, &cl, sizeof cl); off += sizeof cl;
        memcpy(buf + off, &has_cwd, sizeof has_cwd); off += sizeof has_cwd;
        memcpy(buf + off, &s->first_us, sizeof s->first_us); off += sizeof s->first_us;
        memcpy(buf + off, &s->last_us, sizeof s->last_us); off += sizeof s->last_us;
        memcpy(buf + off, &s->turns, sizeof s->turns); off += sizeof s->turns;
        if (hl) { memcpy(buf + off, s->harness, hl); off += hl; }
        if (il) { memcpy(buf + off, s->id, il); off += il; }
        if (has_cwd && cl) { memcpy(buf + off, s->cwd, cl); off += cl; }
    }
    char p[4200];
    int ok = file_path(db, "sessions.idx", p, sizeof p) && art__write_file_atomic(p, buf, off);
    free(buf);
    if (ok)
        db->sess_dirty = 0;
    return ok;
}

/* ---- dedup hash tables (lazy built, invalidated on refresh) ----------------------------- */

static void invalidate_dedup(art_db *db)
{
    free(db->mem_dedup);
    db->mem_dedup = NULL;
    db->mem_dedup_cap = 0;
    db->mem_dedup_built = 0;
    free(db->src_dedup);
    db->src_dedup = NULL;
    db->src_dedup_cap = 0;
    db->src_dedup_built = 0;
}

static uint64_t mem_dedup_hash(uint32_t ns_id, const uint8_t sha[32])
{
    uint64_t h = 1469598103934665603ull ^ (uint64_t)ns_id;
    h *= 1099511628211ull;
    uint64_t w0, w1;
    memcpy(&w0, sha, 8);
    memcpy(&w1, sha + 8, 8);
    h = (h ^ w0) * 1099511628211ull;
    h = (h ^ w1) * 1099511628211ull;
    return h | 1ull;
}

static int mem_dedup_insert_raw(art_dedup_slot *tab, size_t cap, uint32_t ns_id,
                                const uint8_t sha[32], int64_t mem_id)
{
    uint64_t h = mem_dedup_hash(ns_id, sha);
    size_t mask = cap - 1u;
    size_t idx = (size_t)h & mask;
    while (tab[idx].h != 0)
        idx = (idx + 1u) & mask;
    tab[idx].h = h;
    tab[idx].ns_id = ns_id;
    tab[idx].mem_id = mem_id;
    return 1;
}

static int ensure_mem_dedup(art_db *db)
{
    if (db->mem_dedup_built)
        return 1;
    size_t need = (size_t)db->sb.active_mem_count * 2u + 64u;
    size_t cap = 64u;
    while (cap < need)
        cap <<= 1;
    art_dedup_slot *tab = calloc(cap, sizeof *tab);
    if (!tab)
        return 0;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const art_mem_hashes *hh = (const art_mem_hashes *)db->hashes.ptr;
    if (mh && hh) {
        for (uint64_t s = 0; s < db->sb.mem_slot_count; ++s) {
            if (mh[s].id == 0)
                continue;
            mem_dedup_insert_raw(tab, cap, mh[s].ns_id, hh[s].sha256, mh[s].id);
        }
    }
    free(db->mem_dedup);
    db->mem_dedup = tab;
    db->mem_dedup_cap = cap;
    db->mem_dedup_built = 1;
    return 1;
}

static int mem_dedup_grow_if_needed(art_db *db)
{
    if (!db->mem_dedup_built)
        return ensure_mem_dedup(db);
    if ((size_t)(db->sb.mem_slot_count + 16ull) * 2u <= db->mem_dedup_cap)
        return 1;
    db->mem_dedup_built = 0;
    return ensure_mem_dedup(db);
}

static int64_t mem_dedup_find_locked(art_db *db, uint32_t ns_id, const uint8_t sha[32])
{
    if (!ensure_mem_dedup(db))
        return 0;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const art_mem_hashes *hh = (const art_mem_hashes *)db->hashes.ptr;
    if (!mh || !hh)
        return 0;
    uint64_t h = mem_dedup_hash(ns_id, sha);
    size_t mask = db->mem_dedup_cap - 1u;
    for (size_t idx = (size_t)h & mask; db->mem_dedup[idx].h != 0; idx = (idx + 1u) & mask) {
        if (db->mem_dedup[idx].h == h && db->mem_dedup[idx].ns_id == ns_id) {
            int64_t id = db->mem_dedup[idx].mem_id;
            uint64_t slot = (uint64_t)(id - 1);
            if (id > 0 && slot < db->sb.mem_slot_count && mh[slot].id == id &&
                memcmp(hh[slot].sha256, sha, 32) == 0)
                return id;
        }
    }
    return 0;
}

static uint64_t src_sha_hash(const uint8_t sha[32])
{
    uint64_t w0, w1;
    memcpy(&w0, sha, 8);
    memcpy(&w1, sha + 8, 8);
    return ((w0 ^ (w1 * 0x9E3779B97F4A7C15ull)) | 1ull);
}

static int ensure_src_dedup(art_db *db)
{
    if (db->src_dedup_built)
        return 1;
    size_t need = (size_t)db->sb.src_slot_count * 2u + 64u;
    size_t cap = 64u;
    while (cap < need)
        cap <<= 1;
    art_src_sha_slot *tab = calloc(cap, sizeof *tab);
    if (!tab)
        return 0;
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    if (sr) {
        size_t mask = cap - 1u;
        for (uint64_t s = 0; s < db->sb.src_slot_count; ++s) {
            if (sr[s].id == 0)
                continue;
            uint64_t h = src_sha_hash(sr[s].sha256);
            size_t idx = (size_t)h & mask;
            while (tab[idx].h != 0)
                idx = (idx + 1u) & mask;
            tab[idx].h = h;
            tab[idx].src_id = sr[s].id;
        }
    }
    free(db->src_dedup);
    db->src_dedup = tab;
    db->src_dedup_cap = cap;
    db->src_dedup_built = 1;
    return 1;
}

static int64_t src_dedup_find_locked(art_db *db, const uint8_t sha[32])
{
    if (!ensure_src_dedup(db))
        return 0;
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    if (!sr)
        return 0;
    uint64_t h = src_sha_hash(sha);
    size_t mask = db->src_dedup_cap - 1u;
    for (size_t idx = (size_t)h & mask; db->src_dedup[idx].h != 0; idx = (idx + 1u) & mask) {
        if (db->src_dedup[idx].h == h) {
            int64_t id = db->src_dedup[idx].src_id;
            uint64_t slot = (uint64_t)(id - 1);
            if (id > 0 && slot < db->sb.src_slot_count && sr[slot].id == id &&
                memcmp(sr[slot].sha256, sha, 32) == 0)
                return id;
        }
    }
    return 0;
}

/* ---- remap & cross-process refresh ------------------------------------------------------ */

static void free_ngram_ram_locked(art_db *db)
{
    free(db->ngram_ram_vecs);
    db->ngram_ram_vecs = NULL;
    db->ngram_ram_bytes = 0;
    db->ngram_ram_dim = 0;
    db->ngram_ram_stride = 0;
    db->ngram_ram_buckets = 0;
    db->ngram_ram_min_n = 0;
    db->ngram_ram_max_n = 0;
    db->ngram_ram_trained = 0;
    free(db->mgram_ram_vecs);
    db->mgram_ram_vecs = NULL;
    db->mgram_ram_bytes = 0;
}

static void sync_ngram_ram_locked(art_db *db)
{
    free_ngram_ram_locked(db);
    if (!db || !db->ngram_in_ram)
        return;
    if (db->ngrams.ptr && db->ngrams.map_len >= sizeof(art_ngram_hdr)) {
        const art_ngram_hdr *h = (const art_ngram_hdr *)db->ngrams.ptr;
        if (memcmp(h->magic, ART_NGRAM_MAGIC, 8) == 0 && h->version == 1u && h->dim > 0 &&
            h->stride_u16 >= h->dim && h->n_buckets > 0 &&
            (h->n_buckets & (h->n_buckets - 1u)) == 0 && h->min_n > 0 && h->max_n >= h->min_n) {
            uint64_t vec_bytes =
                (uint64_t)h->n_buckets * (uint64_t)h->stride_u16 * sizeof(uint16_t);
            if (vec_bytes > 0 && h->vecs_off + vec_bytes <= db->ngrams.map_len) {
                void *p = NULL;
                if (posix_memalign(&p, 64u, (size_t)vec_bytes) == 0 && p) {
                    memcpy(p, (const uint8_t *)db->ngrams.ptr + h->vecs_off, (size_t)vec_bytes);
                    db->ngram_ram_vecs = (uint16_t *)p;
                    db->ngram_ram_bytes = (size_t)vec_bytes;
                    db->ngram_ram_dim = h->dim;
                    db->ngram_ram_stride = h->stride_u16;
                    db->ngram_ram_buckets = h->n_buckets;
                    db->ngram_ram_min_n = h->min_n;
                    db->ngram_ram_max_n = h->max_n;
                    db->ngram_ram_trained = h->trained_words;
                }
            }
        }
    }
    if (db->mgrams.ptr && db->mgrams.map_len >= sizeof(art_mgram_hdr)) {
        const art_mgram_hdr *mh = (const art_mgram_hdr *)db->mgrams.ptr;
        if (memcmp(mh->magic, ART_MGRAM_MAGIC, 8) == 0 && mh->version == 1u && mh->dim > 0 &&
            mh->stride_u16 >= mh->dim && mh->n_entries > 0) {
            uint64_t mv_bytes =
                mh->n_entries * (uint64_t)mh->stride_u16 * sizeof(uint16_t);
            if (mv_bytes > 0 && mh->vecs_off + mv_bytes <= db->mgrams.map_len) {
                void *mp = NULL;
                if (posix_memalign(&mp, 64u, (size_t)mv_bytes) == 0 && mp) {
                    memcpy(mp, (const uint8_t *)db->mgrams.ptr + mh->vecs_off, (size_t)mv_bytes);
                    db->mgram_ram_vecs = (uint16_t *)mp;
                    db->mgram_ram_bytes = (size_t)mv_bytes;
                }
            }
        }
    }
}

static void open_telemetry_shm(art_db *db)
{
    if (!db)
        return;
    close_mmap(&db->telem);
    char p[4200];
    if (!file_path(db, "telemetry.bin", p, sizeof p))
        return;
    int wr = !db->read_only;
    int fd = open(p, wr ? (O_RDWR | O_CREAT | O_CLOEXEC) : (O_RDONLY | O_CLOEXEC), 0600);
    if (fd < 0)
        return;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return;
    }
    uint64_t need = sizeof(art_telem_shm);
    if ((uint64_t)st.st_size < need) {
        if (!wr || ftruncate(fd, (off_t)need) != 0) {
            close(fd);
            return;
        }
    }
    int prot = wr ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void *m = mmap(NULL, (size_t)need, prot, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        return;
    }
    db->telem.fd = fd;
    db->telem.ptr = m;
    db->telem.map_len = (size_t)need;
    db->telem.file_len = need;
    if (wr) {
        art_telem_shm *shm = (art_telem_shm *)m;
        if (memcmp(shm->hdr.magic, ART_TELEM_MAGIC, 8) != 0 ||
            shm->hdr.ring_cap != XKSM_HOOK_RING_CAP ||
            (shm->hdr.version != 1u && shm->hdr.version != 2u && shm->hdr.version != 3u &&
             shm->hdr.version != 4u)) {
            memset(shm, 0, sizeof *shm);
            memcpy(shm->hdr.magic, ART_TELEM_MAGIC, 8);
            shm->hdr.version = 4u;
            shm->hdr.ring_cap = XKSM_HOOK_RING_CAP;
        } else if (shm->hdr.version < 4u) {
            if (shm->hdr.version == 1u) {
                size_t off = offsetof(art_telem_hdr, bytes_read_total);
                memset((uint8_t *)&shm->hdr + off, 0, sizeof(art_telem_hdr) - off);
                atomic_store_explicit(&shm->hdr.recall_hist_pos, 0u, memory_order_relaxed);
            } else if (shm->hdr.version == 2u) {
                size_t off = offsetof(art_telem_hdr, pteca_tokens_ingested);
                memset((uint8_t *)&shm->hdr + off, 0, sizeof(art_telem_hdr) - off);
            }
            /* Clear hook ring on <v4 -> v4 upgrade so shifted v4 hook_event layout is clean */
            memset(shm->ring, 0, sizeof shm->ring);
            shm->hdr.version = 4u;
        }
    }
}

static void reload_optional_mmap(art_db *db, art_mmap *m, const char *name)
{
    close_mmap(m);
    char p[4200];
    if (!file_path(db, name, p, sizeof p))
        return;
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return;
    m->fd = fd;
    (void)art__remap(m, 0, 0);
}

static xksm_status reload_all_locked(art_db *db)
{
    art_superblock best;
    int found = 0;
    if (!super_read_best(db, &best, &found) || !found)
        return art__fail(db, XKSM_ECORRUPT, "artichoke: no valid SHA3-512 superblock in %s",
                         db->dir);
    if (best.schema > XKSM_SCHEMA_VERSION)
        return art__fail(db, XKSM_ESCHEMA, "store schema %u is newer than library schema %d",
                         best.schema, XKSM_SCHEMA_VERSION);
    db->sb = best;
    int wr = !db->read_only;
    if (!art__remap(&db->meta_hot, db->sb.mem_slot_count * sizeof(art_meta_hot), wr) ||
        !art__remap(&db->meta_ext, db->sb.mem_slot_count * sizeof(art_meta_ext), wr) ||
        !art__remap(&db->hashes, db->sb.mem_slot_count * sizeof(art_mem_hashes), wr) ||
        !art__remap(&db->text, db->sb.text_slab_len, wr) ||
        !art__remap(&db->sources, db->sb.src_slot_count * sizeof(art_source_rec), wr) ||
        !art__remap(&db->src_body, db->sb.src_body_slab_len, wr) ||
        !art__remap(&db->src_meta, db->sb.src_meta_slab_len, wr))
        return art__fail(db, XKSM_EIO, "artichoke: slab remap failed: %s", strerror(errno));
    reload_optional_mmap(db, &db->vocab, "vocab.f16");
    reload_optional_mmap(db, &db->ngrams, "ngrams.f16");
    reload_optional_mmap(db, &db->mgrams, "mgrams.f16");
    reload_optional_mmap(db, &db->infini, "infini.idx");
    if (db->ngrams.ptr && db->ngrams.map_len > 0)
        (void)posix_madvise(db->ngrams.ptr, db->ngrams.map_len, POSIX_MADV_RANDOM);
    if (db->mgrams.ptr && db->mgrams.map_len > 0)
        (void)posix_madvise(db->mgrams.ptr, db->mgrams.map_len, POSIX_MADV_RANDOM);
    if (db->infini.ptr && db->infini.map_len > 0)
        (void)posix_madvise(db->infini.ptr, db->infini.map_len, POSIX_MADV_RANDOM);
    sync_ngram_ram_locked(db);
    reload_optional_mmap(db, &db->lex, "lex.inv");
    /* Optional Phase 7 lineage.idx slab (writable on rw handles when present) */
    {
        char lp[4200];
        struct stat lst;
        if (file_path(db, "lineage.idx", lp, sizeof lp) && stat(lp, &lst) == 0 && lst.st_size > 0) {
            if (db->lineage.fd < 0)
                db->lineage.fd = open_slab_fd(db, "lineage.idx", db->read_only);
            if (db->lineage.fd >= 0) {
                uint64_t need = db->sb.mem_slot_count * sizeof(art_lineage_rec);
                if (need < (uint64_t)lst.st_size)
                    need = (uint64_t)lst.st_size;
                (void)art__remap(&db->lineage, need, wr);
            }
        }
    }
    if (!load_ns_tbl(db) || !load_models_tbl(db) || !load_kv_bin(db) || !load_sessions_idx(db))
        return art__fail(db, XKSM_EIO, "artichoke: failed to load metadata tables");
    invalidate_dedup(db);
    return XKSM_OK;
}

_Atomic uint64_t art__tid_seq = 0;

xksm_status art__ensure_fresh_locked(art_db *db)
{
    if (db->is_memory || art__owns_txn(db))
        return XKSM_OK;
    uint64_t disk_gen = super_peek_gen(db);
    if (disk_gen != db->sb.generation)
        return reload_all_locked(db);
    return XKSM_OK;
}

xksm_status art_refresh(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    if (db->is_memory || art__owns_txn(db))
        return XKSM_OK;
    pthread_rwlock_rdlock(&db->rwlock);
    int fresh = (super_peek_gen(db) == db->sb.generation);
    pthread_rwlock_unlock(&db->rwlock);
    if (fresh)
        return XKSM_OK;
    pthread_rwlock_wrlock(&db->rwlock);
    xksm_status rc = art__ensure_fresh_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

int64_t art_change_counter(art_db *db)
{
    if (!db)
        return -1;
    int need_lock = !art__owns_txn(db);
    if (need_lock)
        pthread_rwlock_rdlock(&db->rwlock);
    uint64_t g = db->is_memory ? db->sb.generation : super_peek_gen(db);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return (int64_t)(g & (uint64_t)INT64_MAX);
}

/* ---- open / close ----------------------------------------------------------------------- */

static void rm_rf_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (!d)
        return;
    struct dirent *de;
    char p[4200];
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
            continue;
        int n = snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if (n > 0 && (size_t)n < sizeof p)
            unlink(p);
    }
    closedir(d);
    rmdir(dir);
}

xksm_status art_open(const char *dir_path, int read_only, art_db **out)
{
    if (!dir_path || !*dir_path || !out)
        return XKSM_EINVAL;
    *out = NULL;

    art_db *db = calloc(1, sizeof *db);
    if (!db)
        return XKSM_ENOMEM;
    pthread_rwlock_init(&db->rwlock, NULL);
    pthread_mutex_init(&db->infini_tail_mu, NULL);
    db->read_only = read_only ? 1 : 0;
    db->lock_fd = -1;
    db->super_fd[0] = db->super_fd[1] = -1;
    db->meta_hot.fd = db->meta_ext.fd = db->hashes.fd = db->text.fd = -1;
    db->sources.fd = db->src_body.fd = db->src_meta.fd = -1;
    db->vocab.fd = db->ngrams.fd = db->mgrams.fd = db->infini.fd = db->lex.fd = db->lineage.fd =
        db->telem.fd = -1;
    db->events_fd = -1;
    db->l3_budget_bytes = XKSM_L3_BYTES_DEFAULT;
    db->ngram_in_ram = 0;
    for (uint32_t i = 0; i < ART_MAX_MODELS; ++i) {
        db->models[i].vecs.fd = -1;
        db->models[i].bits.fd = -1;
        db->models[i].q4.fd = -1;
        db->models[i].q4n.fd = -1;
        db->models[i].bin.fd = -1;
    }

    if (!strcmp(dir_path, ":memory:")) {
        db->is_memory = 1;
        db->read_only = 0;
        char tmpl[128];
        if (access("/dev/shm", W_OK | X_OK) == 0)
            snprintf(tmpl, sizeof tmpl, "/dev/shm/artichoke-mem-XXXXXX");
        else
            snprintf(tmpl, sizeof tmpl, "/tmp/artichoke-mem-XXXXXX");
        if (!mkdtemp(tmpl)) {
            art__fail(db, XKSM_EIO, "cannot create :memory: temp dir: %s", strerror(errno));
            *out = db;
            return XKSM_EIO;
        }
        snprintf(db->dir, sizeof db->dir, "%s", tmpl);
    } else {
        size_t dl = strlen(dir_path);
        if (dl >= sizeof db->dir) {
            art__fail(db, XKSM_EINVAL, "path too long");
            *out = db;
            return XKSM_EINVAL;
        }
        memcpy(db->dir, dir_path, dl + 1);
        while (dl > 1 && db->dir[dl - 1] == '/')
            db->dir[--dl] = 0;

        struct stat st;
        if (stat(db->dir, &st) == 0) {
            if (!S_ISDIR(st.st_mode)) {
                /* Detect legacy SQLite file or corrupt regular file */
                int fd = open(db->dir, O_RDONLY | O_CLOEXEC);
                uint8_t hdr[16] = {0};
                int got_hdr = (fd >= 0 && pread(fd, hdr, sizeof hdr, 0) == (ssize_t)sizeof hdr);
                if (fd >= 0)
                    close(fd);
                if (got_hdr && memcmp(hdr, "SQLite format 3", 15) == 0) {
                    art__fail(db, XKSM_ESCHEMA,
                              "legacy SQLite store at '%s'; run 'artichoke port %s <dest>' to migrate",
                              db->dir, db->dir);
                    *out = db;
                    return XKSM_ESCHEMA;
                }
                art__fail(db, XKSM_ECORRUPT, "not an Artichoke directory: %s", db->dir);
                *out = db;
                return XKSM_ECORRUPT;
            }
        } else {
            if (read_only) {
                art__fail(db, XKSM_ENOTFOUND, "store directory does not exist: %s", db->dir);
                *out = db;
                return XKSM_ENOTFOUND;
            }
            if (!art__mkdir_p(db->dir)) {
                art__fail(db, XKSM_EIO, "cannot create directory %s: %s", db->dir, strerror(errno));
                *out = db;
                return XKSM_EIO;
            }
        }
    }

    /* Open lock file */
    if (!db->read_only) {
        db->lock_fd = open_slab_fd(db, "lock", 0);
        if (db->lock_fd < 0) {
            art__fail(db, XKSM_EIO, "cannot open lock file: %s", strerror(errno));
            *out = db;
            return XKSM_EIO;
        }
        if (flock(db->lock_fd, LOCK_EX) != 0) {
            art__fail(db, XKSM_EIO, "flock failed: %s", strerror(errno));
            *out = db;
            return XKSM_EIO;
        }
    }

    /* Open super.0 and super.1 */
    const char *snames[2] = {"super.0", "super.1"};
    for (int i = 0; i < 2; ++i) {
        db->super_fd[i] = open_slab_fd(db, snames[i], db->read_only);
        if (db->super_fd[i] < 0) {
            if (db->lock_fd >= 0)
                flock(db->lock_fd, LOCK_UN);
            art__fail(db, db->read_only ? XKSM_ENOTFOUND : XKSM_EIO,
                      "cannot open %s/%s: %s", db->dir, snames[i], strerror(errno));
            *out = db;
            return db->read_only ? XKSM_ENOTFOUND : XKSM_EIO;
        }
    }

    /* Check if superblocks already exist and are valid */
    art_superblock best;
    int found_valid = 0;
    int has_any_bytes = 0;
    for (int i = 0; i < 2; ++i) {
        struct stat sst;
        if (fstat(db->super_fd[i], &sst) == 0 && sst.st_size > 0)
            has_any_bytes = 1;
    }

    if (!super_read_best(db, &best, &found_valid)) {
        if (has_any_bytes || db->read_only) {
            if (db->lock_fd >= 0)
                flock(db->lock_fd, LOCK_UN);
            art__fail(db, XKSM_ECORRUPT, "corrupt or missing SHA3-512 superblocks in %s", db->dir);
            *out = db;
            return XKSM_ECORRUPT;
        }
        /* Initialize brand new Artichoke store */
        memset(&best, 0, sizeof best);
        best.generation = 1;
        best.next_mem_id = 1;
        best.next_src_id = 1;
        best.ns_count = 1;
        best.model_count = 1;
        super_seal(&best);
        for (int i = 0; i < 2; ++i) {
            if (!art__pwrite_all(db->super_fd[i], &best, sizeof best, 0)) {
                if (db->lock_fd >= 0)
                    flock(db->lock_fd, LOCK_UN);
                art__fail(db, XKSM_EIO, "cannot write initial superblock: %s", strerror(errno));
                *out = db;
                return XKSM_EIO;
            }
        }
    }
    if (best.schema > XKSM_SCHEMA_VERSION) {
        if (db->lock_fd >= 0)
            flock(db->lock_fd, LOCK_UN);
        art__fail(db, XKSM_ESCHEMA, "store schema %u is newer than library schema %d",
                  best.schema, XKSM_SCHEMA_VERSION);
        *out = db;
        return XKSM_ESCHEMA;
    }
    db->sb = best;

    /* Map both 4 KiB superblocks for 0-syscall cross-process generation monitoring */
    for (int i = 0; i < 2; ++i) {
        struct stat sst;
        if (fstat(db->super_fd[i], &sst) == 0 && sst.st_size >= (off_t)ART_SUPER_BYTES) {
            void *p = mmap(NULL, ART_SUPER_BYTES, PROT_READ, MAP_SHARED, db->super_fd[i], 0);
            if (p != MAP_FAILED)
                db->super_map[i] = (art_superblock *)p;
        }
    }

    /* Open core slabs */
    db->meta_hot.fd = open_slab_fd(db, "meta_hot.idx", db->read_only);
    db->meta_ext.fd = open_slab_fd(db, "meta_ext.idx", db->read_only);
    db->hashes.fd = open_slab_fd(db, "hashes.idx", db->read_only);
    db->text.fd = open_slab_fd(db, "text.slab", db->read_only);
    db->sources.fd = open_slab_fd(db, "sources.idx", db->read_only);
    db->src_body.fd = open_slab_fd(db, "sources.slab", db->read_only);
    db->src_meta.fd = open_slab_fd(db, "source_meta.slab", db->read_only);
    db->events_fd = open_slab_fd(db, "events.log", db->read_only);

    if (db->meta_hot.fd < 0 || db->meta_ext.fd < 0 || db->hashes.fd < 0 || db->text.fd < 0 ||
        db->sources.fd < 0 || db->src_body.fd < 0 || db->src_meta.fd < 0 || db->events_fd < 0) {
        if (db->lock_fd >= 0)
            flock(db->lock_fd, LOCK_UN);
        art__fail(db, XKSM_EIO, "cannot open core slab files in %s: %s", db->dir, strerror(errno));
        *out = db;
        return XKSM_EIO;
    }

    /* Load slabs and metadata tables */
    xksm_status rc = reload_all_locked(db);
    if (rc == XKSM_OK)
        open_telemetry_shm(db);
    if (rc == XKSM_OK && !db->read_only && !found_valid) {
        /* Persist initial ns.tbl & models.tbl for brand-new DB */
        if (!save_ns_tbl(db) || !save_models_tbl(db))
            rc = art__fail(db, XKSM_EIO, "cannot write initial metadata tables");
    }
    if (db->lock_fd >= 0)
        flock(db->lock_fd, LOCK_UN);

    *out = db;
    return rc;
}

void art_close(art_db *db)
{
    if (!db)
        return;
    if (db->flock_held && db->lock_fd >= 0)
        flock(db->lock_fd, LOCK_UN);
    for (int i = 0; i < 2; ++i) {
        if (db->super_map[i])
            munmap(db->super_map[i], ART_SUPER_BYTES);
        if (db->super_fd[i] >= 0)
            close(db->super_fd[i]);
    }
    close_mmap(&db->meta_hot);
    close_mmap(&db->meta_ext);
    close_mmap(&db->hashes);
    close_mmap(&db->text);
    close_mmap(&db->sources);
    close_mmap(&db->src_body);
    close_mmap(&db->src_meta);
    close_mmap(&db->vocab);
    free_ngram_ram_locked(db);
    close_mmap(&db->ngrams);
    close_mmap(&db->mgrams);
    close_mmap(&db->infini);
    art_infini_tail_free(db);
    pthread_mutex_destroy(&db->infini_tail_mu);
    close_mmap(&db->lex);
    close_mmap(&db->lineage);
    close_mmap(&db->telem);
    if (db->events_fd >= 0)
        close(db->events_fd);
    if (db->lock_fd >= 0)
        close(db->lock_fd);
    close_all_models(db);
    free_ns(db);
    free_kvs(db);
    free_sessions(db);
    invalidate_dedup(db);
    if (db->is_memory && db->dir[0])
        rm_rf_dir(db->dir);
    pthread_rwlock_destroy(&db->rwlock);
    free(db);
}

/* ---- transaction management (nested safe) ----------------------------------------------- */

static xksm_status flush_commit_locked(art_db *db)
{
    int need_data_sync = !db->is_memory;
    if (need_data_sync) {
        int mem_changed = db->sb.mem_slot_count != db->txn_saved_sb.mem_slot_count ||
                          db->sb.active_mem_count != db->txn_saved_sb.active_mem_count ||
                          db->sb.text_slab_len != db->txn_saved_sb.text_slab_len ||
                          db->sb.vec_epoch != db->txn_saved_sb.vec_epoch ||
                          (!db->kv_dirty && !db->sess_dirty && !db->ns_dirty);
        if (mem_changed) {
            if (!art__fdatasync(db->meta_hot.fd) || !art__fdatasync(db->meta_ext.fd) ||
                !art__fdatasync(db->hashes.fd))
                return art__fail(db, XKSM_EIO, "cannot fsync memory index slabs");
        }
        if (db->sb.text_slab_len != db->txn_saved_sb.text_slab_len &&
            !art__fdatasync(db->text.fd))
            return art__fail(db, XKSM_EIO, "cannot fsync text.slab");
        if (db->sb.src_slot_count != db->txn_saved_sb.src_slot_count &&
            !art__fdatasync(db->sources.fd))
            return art__fail(db, XKSM_EIO, "cannot fsync sources.idx");
        if (db->sb.src_body_slab_len != db->txn_saved_sb.src_body_slab_len &&
            !art__fdatasync(db->src_body.fd))
            return art__fail(db, XKSM_EIO, "cannot fsync sources.slab");
        if (db->sb.src_meta_slab_len != db->txn_saved_sb.src_meta_slab_len &&
            !art__fdatasync(db->src_meta.fd))
            return art__fail(db, XKSM_EIO, "cannot fsync source_meta.slab");
        if (db->sb.event_count != db->txn_saved_sb.event_count &&
            !art__fdatasync(db->events_fd))
            return art__fail(db, XKSM_EIO, "cannot fsync events.log");
        if (db->lineage_dirty && db->lineage.fd >= 0) {
            if (!art__fdatasync(db->lineage.fd))
                return art__fail(db, XKSM_EIO, "cannot fsync lineage.idx");
            db->lineage_dirty = 0;
        }
        if (db->models_dirty || db->sb.vec_epoch != db->txn_saved_sb.vec_epoch) {
            for (uint32_t i = 0; i < db->n_models; ++i) {
                if (!art__fdatasync(db->models[i].vecs.fd) ||
                    !art__fdatasync(db->models[i].bits.fd) ||
                    !art__fdatasync(db->models[i].q4.fd) ||
                    !art__fdatasync(db->models[i].q4n.fd) ||
                    !art__fdatasync(db->models[i].bin.fd))
                    return art__fail(db, XKSM_EIO, "cannot fsync vector slab %u", i);
            }
        }
    }

    if (db->ns_dirty && !save_ns_tbl(db))
        return art__fail(db, XKSM_EIO, "cannot save ns.tbl");
    if (db->models_dirty && !save_models_tbl(db))
        return art__fail(db, XKSM_EIO, "cannot save models.tbl");
    if (db->kv_dirty && !save_kv_bin(db))
        return art__fail(db, XKSM_EIO, "cannot save kv.bin");
    if (db->sess_dirty && !save_sessions_idx(db))
        return art__fail(db, XKSM_EIO, "cannot save sessions.idx");

    db->sb.ns_count = db->n_ns;
    db->sb.model_count = db->n_models;
    db->sb.session_count = (uint32_t)db->n_sess;
    db->sb.kv_count = (uint32_t)db->n_kv;
    db->sb.generation++;
    super_seal(&db->sb);

    int slot = (int)(db->sb.generation & 1ull);
    if (!art__pwrite_all(db->super_fd[slot], &db->sb, sizeof db->sb, 0))
        return art__fail(db, XKSM_EIO, "cannot write superblock %d: %s", slot, strerror(errno));
    if (need_data_sync && !art__fdatasync(db->super_fd[slot]))
        return art__fail(db, XKSM_EIO, "cannot fsync superblock %d: %s", slot, strerror(errno));
    if (!db->super_map[slot]) {
        void *p = mmap(NULL, ART_SUPER_BYTES, PROT_READ, MAP_SHARED, db->super_fd[slot], 0);
        if (p != MAP_FAILED)
            db->super_map[slot] = (art_superblock *)p;
    }
    db->txn_dirty = 0;
    return XKSM_OK;
}

static xksm_status write_enter(art_db *db, int *auto_txn)
{
    *auto_txn = 0;
    if (!db)
        return XKSM_EINVAL;
    if (db->read_only)
        return art__fail(db, XKSM_EIO, "store opened read-only");
    if (art__owns_txn(db))
        return XKSM_OK;
    pthread_rwlock_wrlock(&db->rwlock);
    if (db->lock_fd >= 0 && flock(db->lock_fd, LOCK_EX) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return art__fail(db, XKSM_EIO, "flock failed: %s", strerror(errno));
    }
    db->flock_held = (db->lock_fd >= 0);
    xksm_status rc = art__ensure_fresh_locked(db);
    if (rc != XKSM_OK) {
        if (db->flock_held) {
            flock(db->lock_fd, LOCK_UN);
            db->flock_held = 0;
        }
        pthread_rwlock_unlock(&db->rwlock);
        return rc;
    }
    db->txn_saved_sb = db->sb;
    db->txn_depth = 1;
    db->txn_dirty = 0;
    atomic_store_explicit(&db->txn_owner, art__self_tid(), memory_order_release);
    *auto_txn = 1;
    return XKSM_OK;
}

static xksm_status write_leave(art_db *db, int auto_txn, xksm_status rc)
{
    if (!auto_txn)
        return rc;
    if (rc == XKSM_OK && db->txn_dirty)
        rc = flush_commit_locked(db);
    else if (rc != XKSM_OK && db->txn_dirty) {
        db->sb = db->txn_saved_sb;
        db->txn_dirty = 0;
        (void)reload_all_locked(db);
    }
    db->txn_depth = 0;
    atomic_store_explicit(&db->txn_owner, 0u, memory_order_release);
    if (db->flock_held) {
        flock(db->lock_fd, LOCK_UN);
        db->flock_held = 0;
    }
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

xksm_status art_begin(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    if (db->read_only)
        return art__fail(db, XKSM_EIO, "store opened read-only");
    if (art__owns_txn(db)) {
        db->txn_depth++;
        return XKSM_OK;
    }
    pthread_rwlock_wrlock(&db->rwlock);
    if (db->lock_fd >= 0 && flock(db->lock_fd, LOCK_EX) != 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return art__fail(db, XKSM_EIO, "flock failed: %s", strerror(errno));
    }
    db->flock_held = (db->lock_fd >= 0);
    xksm_status rc = art__ensure_fresh_locked(db);
    if (rc != XKSM_OK) {
        if (db->flock_held) {
            flock(db->lock_fd, LOCK_UN);
            db->flock_held = 0;
        }
        pthread_rwlock_unlock(&db->rwlock);
        return rc;
    }
    db->txn_saved_sb = db->sb;
    db->txn_depth = 1;
    db->txn_dirty = 0;
    atomic_store_explicit(&db->txn_owner, art__self_tid(), memory_order_release);
    return XKSM_OK;
}

xksm_status art_commit(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    if (!art__owns_txn(db) || db->txn_depth <= 0)
        return XKSM_OK;
    if (db->txn_depth > 1) {
        db->txn_depth--;
        return XKSM_OK;
    }
    xksm_status rc = db->txn_dirty ? flush_commit_locked(db) : XKSM_OK;
    db->txn_depth = 0;
    atomic_store_explicit(&db->txn_owner, 0u, memory_order_release);
    if (db->flock_held) {
        flock(db->lock_fd, LOCK_UN);
        db->flock_held = 0;
    }
    pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

void art_rollback(art_db *db)
{
    if (!db || !art__owns_txn(db) || db->txn_depth <= 0)
        return;
    if (db->txn_depth > 1) {
        db->txn_depth--;
        return;
    }
    if (db->txn_dirty) {
        db->sb = db->txn_saved_sb;
        db->txn_dirty = 0;
        (void)reload_all_locked(db);
    }
    db->txn_depth = 0;
    atomic_store_explicit(&db->txn_owner, 0u, memory_order_release);
    if (db->flock_held) {
        flock(db->lock_fd, LOCK_UN);
        db->flock_held = 0;
    }
    pthread_rwlock_unlock(&db->rwlock);
}

/* ---- namespaces ------------------------------------------------------------------------- */

uint32_t art_ns_find(const art_db *db, const char *ns)
{
    if (!db || !ns)
        return UINT32_MAX;
    for (uint32_t i = 0; i < db->n_ns; ++i)
        if (!strcmp(db->ns_names[i], ns))
            return i;
    return UINT32_MAX;
}

uint32_t art_ns_intern(art_db *db, const char *ns)
{
    if (!db)
        return UINT32_MAX;
    const char *s = (ns && *ns) ? ns : "default";
    uint32_t id = art_ns_find(db, s);
    if (id != UINT32_MAX)
        return id;
    if (!ns_push_internal(db, s, strlen(s)))
        return UINT32_MAX;
    db->ns_dirty = 1;
    db->txn_dirty = 1;
    return db->n_ns - 1u;
}

const char *art_ns_name(const art_db *db, uint32_t ns_id)
{
    if (!db || ns_id >= db->n_ns)
        return "default";
    return db->ns_names[ns_id];
}

static int ns_count_cmp(const void *a, const void *b)
{
    const xksm_ns_count *x = a, *y = b;
    return strcmp(x->ns, y->ns);
}

static int model_find_locked(const art_db *db, const char *model)
{
    const char *m = (model && *model) ? model : XKSM_SEMANTIC_MODEL;
    for (uint32_t i = 0; i < db->n_models; ++i)
        if (!strcmp(db->models[i].name, m))
            return (int)i;
    return -1;
}

static int slot_has_vec_model(const art_db *db, int midx, uint64_t slot)
{
    if (midx < 0 || (uint32_t)midx >= db->n_models)
        return 0;
    if (midx == 0) {
        const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
        return mh && slot < db->sb.mem_slot_count && mh[slot].has_vec != 0;
    }
    const art_model_slab *ms = &db->models[midx];
    if (!ms->bits.ptr || (slot >> 3) >= ms->bits.map_len)
        return 0;
    const uint8_t *b = (const uint8_t *)ms->bits.ptr;
    return (((unsigned)b[slot >> 3] >> (slot & 7u)) & 1u) != 0;
}

xksm_status art_ns_counts(art_db *db, const char *model, xksm_ns_count **out, size_t *count)
{
    if (!db || !out || !count)
        return XKSM_EINVAL;
    *out = NULL;
    *count = 0;
    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;
    pthread_rwlock_rdlock(&db->rwlock);
    uint32_t nns = db->n_ns;
    int64_t *mem_c = calloc(nns ? nns : 1u, sizeof *mem_c);
    int64_t *emb_c = calloc(nns ? nns : 1u, sizeof *emb_c);
    if (!mem_c || !emb_c) {
        free(mem_c);
        free(emb_c);
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    int midx = model_find_locked(db, model);
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    for (uint64_t s = 0; mh && s < db->sb.mem_slot_count; ++s) {
        if (mh[s].id == 0 || mh[s].state != XKSM_STATE_ACTIVE)
            continue;
        if (mh[s].ns_id < nns) {
            mem_c[mh[s].ns_id]++;
            if (midx >= 0 && slot_has_vec_model(db, midx, s))
                emb_c[mh[s].ns_id]++;
        }
    }
    size_t n = 0;
    for (uint32_t i = 0; i < nns; ++i)
        if (mem_c[i] > 0)
            ++n;
    xksm_ns_count *res = n ? calloc(n, sizeof *res) : NULL;
    if (n && !res) {
        free(mem_c);
        free(emb_c);
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    size_t k = 0;
    for (uint32_t i = 0; i < nns; ++i) {
        if (mem_c[i] <= 0)
            continue;
        size_t l = strlen(db->ns_names[i]);
        res[k].ns = malloc(l + 1);
        if (!res[k].ns) {
            xksm_ns_counts_free(res, k);
            free(mem_c);
            free(emb_c);
            pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
        memcpy(res[k].ns, db->ns_names[i], l + 1);
        res[k].memories = mem_c[i];
        res[k].embedded = emb_c[i];
        ++k;
    }
    pthread_rwlock_unlock(&db->rwlock);
    free(mem_c);
    free(emb_c);
    if (k > 1)
        qsort(res, k, sizeof *res, ns_count_cmp);
    *out = res;
    *count = k;
    return XKSM_OK;
}

/* ---- memories --------------------------------------------------------------------------- */

xksm_status art_memory_find_dedup(art_db *db, const char *ns, const uint8_t sha256[32],
                                  int64_t *id_out)
{
    if (!db || !sha256 || !id_out)
        return XKSM_EINVAL;
    *id_out = 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_wrlock(&db->rwlock);
    }
    uint32_t nid = art_ns_find(db, (ns && *ns) ? ns : "default");
    int64_t id = (nid != UINT32_MAX) ? mem_dedup_find_locked(db, nid, sha256) : 0;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    *id_out = id;
    return id > 0 ? XKSM_EXISTS : XKSM_ENOTFOUND;
}

xksm_status art_memory_add_ex(art_db *db, int64_t explicit_id, const char *ns,
                              xksm_category category, xksm_state state, const char *text,
                              size_t text_len, int64_t created_us, int64_t modified_us,
                              int64_t event_us, double importance, int pinned, int64_t source_id,
                              int64_t source_off, int64_t source_len, int64_t *id_out)
{
    if (!db || !text)
        return XKSM_EINVAL;
    if (id_out)
        *id_out = 0;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint8_t sha[32], sha3[64];
    xksm__sha256(text, text_len, sha);
    xksm__sha3_512(text, text_len, sha3);

    const char *ns_s = (ns && *ns) ? ns : "default";
    uint32_t ns_id = art_ns_intern(db, ns_s);
    if (ns_id == UINT32_MAX)
        return write_leave(db, auto_txn, XKSM_ENOMEM);

    /* Deduplicate on (namespace, sha256) unless porting with explicit_id > 0 */
    if (explicit_id <= 0) {
        int64_t dup = mem_dedup_find_locked(db, ns_id, sha);
        if (dup > 0) {
            if (id_out)
                *id_out = dup;
            return write_leave(db, auto_txn, XKSM_EXISTS);
        }
    }

    int64_t id = explicit_id > 0 ? explicit_id : (int64_t)db->sb.next_mem_id;
    uint64_t slot = (uint64_t)(id - 1);
    uint64_t new_slots = (slot + 1ull > db->sb.mem_slot_count) ? (slot + 1ull) : db->sb.mem_slot_count;

    /* Grow meta_hot, meta_ext, hashes, and text.slab */
    uint64_t text_off = db->sb.text_slab_len;
    uint64_t new_text_len = text_off + text_len + 1ull;

    if (!art__remap(&db->meta_hot, new_slots * sizeof(art_meta_hot), 1) ||
        !art__remap(&db->meta_ext, new_slots * sizeof(art_meta_ext), 1) ||
        !art__remap(&db->hashes, new_slots * sizeof(art_mem_hashes), 1) ||
        !art__remap(&db->text, new_text_len, 1))
        return write_leave(db, auto_txn,
                           art__fail(db, XKSM_EIO, "memory add remap failed: %s", strerror(errno)));

    /* Write NUL-terminated text to text.slab */
    uint8_t *tptr = (uint8_t *)db->text.ptr;
    if (text_len > 0)
        memcpy(tptr + text_off, text, text_len);
    tptr[text_off + text_len] = 0;

    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    art_meta_ext *me = (art_meta_ext *)db->meta_ext.ptr;
    art_mem_hashes *hh = (art_mem_hashes *)db->hashes.ptr;

    int was_active = (slot < db->sb.mem_slot_count && mh[slot].id != 0 &&
                      mh[slot].state == XKSM_STATE_ACTIVE);

    mh[slot] = (art_meta_hot){
        .id = id,
        .ns_id = ns_id,
        .category = (uint8_t)category,
        .state = (uint8_t)state,
        .pinned = pinned ? 1u : 0u,
        .has_vec = 0u,
        .text_off = text_off,
        .text_len = (uint32_t)text_len,
        .importance = (float)importance,
        .created_us = created_us,
        .modified_us = modified_us,
        .event_us = event_us,
        .source_id = source_id,
    };
    me[slot] = (art_meta_ext){.source_off = source_off, .source_len = source_len};
    memcpy(hh[slot].sha256, sha, 32);
    memcpy(hh[slot].sha3_512, sha3, 64);

    db->sb.mem_slot_count = new_slots;
    if ((uint64_t)id >= db->sb.next_mem_id)
        db->sb.next_mem_id = (uint64_t)id + 1ull;
    db->sb.text_slab_len = new_text_len;
    if (state == XKSM_STATE_ACTIVE && !was_active)
        db->sb.active_mem_count++;
    else if (state != XKSM_STATE_ACTIVE && was_active && db->sb.active_mem_count > 0)
        db->sb.active_mem_count--;

    if (db->mem_dedup_built) {
        if (mem_dedup_grow_if_needed(db))
            mem_dedup_insert_raw(db->mem_dedup, db->mem_dedup_cap, ns_id, sha, id);
    }

    db->txn_dirty = 1;
    if (id_out)
        *id_out = id;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_memory_get(art_db *db, int64_t id, xksm_memory *out)
{
    if (!db || id <= 0 || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t slot = (uint64_t)(id - 1);
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const art_mem_hashes *hh = (const art_mem_hashes *)db->hashes.ptr;
    if (!mh || !hh || slot >= db->sb.mem_slot_count || mh[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    const art_meta_hot *m = &mh[slot];
    if (m->text_off + m->text_len > db->sb.text_slab_len ||
        m->text_off + m->text_len > db->text.map_len) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ECORRUPT;
    }
    const char *ns = art_ns_name(db, m->ns_id);
    size_t nsl = strlen(ns);
    out->ns = malloc(nsl + 1);
    out->text = malloc((size_t)m->text_len + 1);
    if (!out->ns || !out->text) {
        xksm_memory_free(out);
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    memcpy(out->ns, ns, nsl + 1);
    if (m->text_len > 0)
        memcpy(out->text, (const uint8_t *)db->text.ptr + m->text_off, m->text_len);
    out->text[m->text_len] = 0;
    out->id = m->id;
    out->category = (xksm_category)m->category;
    out->state = (xksm_state)m->state;
    out->text_len = m->text_len;
    out->created_us = m->created_us;
    out->modified_us = m->modified_us;
    out->event_us = m->event_us;
    out->importance = (double)m->importance;
    out->pinned = (int)m->pinned;
    out->source_id = m->source_id;
    memcpy(out->checksum, hh[slot].sha256, 32);
    memcpy(out->sha3_512, hh[slot].sha3_512, 64);

    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_memory_delete(art_db *db, int64_t id)
{
    if (!db || id <= 0)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint64_t slot = (uint64_t)(id - 1);
    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    art_meta_ext *me = (art_meta_ext *)db->meta_ext.ptr;
    art_mem_hashes *hh = (art_mem_hashes *)db->hashes.ptr;
    if (!mh || slot >= db->sb.mem_slot_count || mh[slot].id != id)
        return write_leave(db, auto_txn, XKSM_ENOTFOUND);

    /* True physical secure-delete: wipe text bytes in text.slab, hashes, vectors, meta */
    if (db->text.ptr && mh[slot].text_len > 0 &&
        mh[slot].text_off + mh[slot].text_len <= db->text.map_len)
        memset((uint8_t *)db->text.ptr + mh[slot].text_off, 0, mh[slot].text_len);

    /* Scrub vectors across every registered model */
    for (uint32_t mi = 0; mi < db->n_models; ++mi) {
        art_model_slab *ms = &db->models[mi];
        int had = (mi == 0) ? (mh[slot].has_vec != 0) : slot_has_vec_model(db, (int)mi, slot);
        if (!had)
            continue;
        if (ms->vecs.ptr && ms->stride_u16 > 0) {
            uint64_t row_off = slot * (uint64_t)ms->stride_u16 * 2ull;
            uint64_t row_sz = (uint64_t)ms->stride_u16 * 2ull;
            if (row_off + row_sz <= ms->vecs.map_len)
                memset((uint8_t *)ms->vecs.ptr + row_off, 0, (size_t)row_sz);
        }
        if (mi == 0) {
            if (ms->q4.ptr && (slot + 1ull) * 64ull <= ms->q4.map_len)
                memset((uint8_t *)ms->q4.ptr + slot * 64ull, 0, 64u);
            if (ms->q4n.ptr && (slot + 1ull) * 4ull <= ms->q4n.map_len)
                ((float *)ms->q4n.ptr)[slot] = 0.0f;
            if (ms->bin.ptr && (slot + 1ull) * 16ull <= ms->bin.map_len)
                memset((uint8_t *)ms->bin.ptr + slot * 16ull, 0, 16u);
        }
        if (mi > 0 && ms->bits.ptr && (slot >> 3) < ms->bits.map_len)
            ((uint8_t *)ms->bits.ptr)[slot >> 3] &= (uint8_t)~(1u << (slot & 7u));
        if (ms->count > 0)
            ms->count--;
        db->models_dirty = 1;
        db->sb.vec_epoch++;
    }

    if (mh[slot].state == XKSM_STATE_ACTIVE && db->sb.active_mem_count > 0)
        db->sb.active_mem_count--;
    memset(&mh[slot], 0, sizeof mh[slot]);
    if (me)
        memset(&me[slot], 0, sizeof me[slot]);
    if (hh)
        memset(&hh[slot], 0, sizeof hh[slot]);
    if (db->lineage.ptr && (slot + 1ull) * sizeof(art_lineage_rec) <= db->lineage.map_len) {
        memset((art_lineage_rec *)db->lineage.ptr + slot, 0, sizeof(art_lineage_rec));
        db->lineage_dirty = 1;
    }

    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

static int ensure_lineage_writable(art_db *db, uint64_t slots)
{
    if (db->read_only)
        return 0;
    if (db->lineage.fd < 0)
        db->lineage.fd = open_slab_fd(db, "lineage.idx", 0);
    if (db->lineage.fd < 0)
        return 0;
    uint64_t need = (slots ? slots : 1ull) * sizeof(art_lineage_rec);
    return art__remap(&db->lineage, need, 1);
}

static int64_t art_wall_now_us(void)
{
    struct timespec ts;
    if (timespec_get(&ts, TIME_UTC) != TIME_UTC)
        return 0;
    return (int64_t)ts.tv_sec * 1000000 + (int64_t)(ts.tv_nsec / 1000);
}

xksm_status art_memory_set_state(art_db *db, int64_t id, xksm_state new_state,
                                 int64_t valid_until_us)
{
    if (!db || id <= 0 || (unsigned)new_state > XKSM_STATE_EXPIRED)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint64_t slot = (uint64_t)(id - 1);
    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    if (!mh || slot >= db->sb.mem_slot_count || mh[slot].id != id)
        return write_leave(db, auto_txn, XKSM_ENOTFOUND);

    xksm_state old_state = (xksm_state)mh[slot].state;
    if (old_state == XKSM_STATE_ACTIVE && new_state != XKSM_STATE_ACTIVE &&
        db->sb.active_mem_count > 0)
        db->sb.active_mem_count--;
    else if (old_state != XKSM_STATE_ACTIVE && new_state == XKSM_STATE_ACTIVE)
        db->sb.active_mem_count++;

    mh[slot].state = (uint8_t)new_state;
    mh[slot].modified_us = art_wall_now_us();

    if (valid_until_us > 0 || (new_state == XKSM_STATE_ACTIVE && db->lineage.ptr)) {
        if (!ensure_lineage_writable(db, db->sb.mem_slot_count))
            return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot extend lineage.idx"));
        art_lineage_rec *lin = (art_lineage_rec *)db->lineage.ptr;
        if (valid_until_us > 0)
            lin[slot].valid_until_us = valid_until_us;
        else if (new_state == XKSM_STATE_ACTIVE)
            lin[slot].valid_until_us = 0;
        db->lineage_dirty = 1;
    }

    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_lineage_set(art_db *db, int64_t id, const art_lineage_rec *rec)
{
    if (!db || id <= 0 || !rec)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint64_t slot = (uint64_t)(id - 1);
    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    if (!mh || slot >= db->sb.mem_slot_count || mh[slot].id != id)
        return write_leave(db, auto_txn, XKSM_ENOTFOUND);
    if (!ensure_lineage_writable(db, db->sb.mem_slot_count))
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot extend lineage.idx"));

    art_lineage_rec *lin = (art_lineage_rec *)db->lineage.ptr;
    lin[slot] = *rec;
    db->lineage_dirty = 1;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_lineage_get(art_db *db, int64_t id, xksm_memory_lineage *out)
{
    if (!db || id <= 0 || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t slot = (uint64_t)(id - 1);
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    if (!mh || slot >= db->sb.mem_slot_count || mh[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    out->id = mh[slot].id;
    out->state = (xksm_state)mh[slot].state;
    out->valid_from_us = (mh[slot].event_us != XKSM_TIME_NONE) ? mh[slot].event_us
                                                               : mh[slot].created_us;
    uint64_t lslots = db->lineage.ptr ? (db->lineage.map_len / sizeof(art_lineage_rec)) : 0ull;
    if (db->lineage.ptr && slot < lslots) {
        const art_lineage_rec *lr = &((const art_lineage_rec *)db->lineage.ptr)[slot];
        if (lr->valid_from_us > 0)
            out->valid_from_us = lr->valid_from_us;
        out->valid_until_us = lr->valid_until_us;
        out->superseded_by = lr->superseded_by;
        out->consolidated_to = lr->consolidated_to;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_lineage_chain(art_db *db, int64_t id, xksm_id **ids_out, size_t *count_out)
{
    if (!db || id <= 0 || !ids_out || !count_out)
        return XKSM_EINVAL;
    *ids_out = NULL;
    *count_out = 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t n_slots = db->sb.mem_slot_count;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    uint64_t slot = (uint64_t)(id - 1);
    if (!mh || slot >= n_slots || mh[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    const art_lineage_rec *lin = (const art_lineage_rec *)db->lineage.ptr;
    uint64_t lslots = lin ? (db->lineage.map_len / sizeof(art_lineage_rec)) : 0ull;

    /* Walk backward to oldest ancestor (bounded to avoid cycles) */
    int64_t cur = id;
    for (size_t hops = 0; lin && hops < 256u; ++hops) {
        int64_t prev = 0;
        uint64_t scan = n_slots < lslots ? n_slots : lslots;
        for (uint64_t s = 0; s < scan; ++s) {
            if (mh[s].id > 0 && lin[s].superseded_by == cur) {
                prev = mh[s].id;
                break;
            }
        }
        if (!prev || prev == cur)
            break;
        cur = prev;
    }

    size_t cap = 16u, n = 0;
    xksm_id *arr = malloc(cap * sizeof *arr);
    if (!arr) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    for (size_t hops = 0; cur > 0 && hops < 256u; ++hops) {
        int dup = 0;
        for (size_t i = 0; i < n; ++i)
            if (arr[i] == cur) {
                dup = 1;
                break;
            }
        if (dup)
            break;
        if (n == cap) {
            cap *= 2u;
            xksm_id *na = realloc(arr, cap * sizeof *na);
            if (!na) {
                free(arr);
                if (need_lock)
                    pthread_rwlock_unlock(&db->rwlock);
                return XKSM_ENOMEM;
            }
            arr = na;
        }
        arr[n++] = cur;
        uint64_t cs = (uint64_t)(cur - 1);
        if (!lin || cs >= lslots)
            break;
        cur = lin[cs].superseded_by;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    *ids_out = arr;
    *count_out = n;
    return XKSM_OK;
}

int64_t art_memory_count(art_db *db, const char *ns)
{
    if (!db)
        return -1;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        if (art_refresh(db) != XKSM_OK)
            return -1;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int64_t c = 0;
    if (!ns) {
        c = (int64_t)db->sb.active_mem_count;
    } else {
        uint32_t target = art_ns_find(db, ns);
        if (target != UINT32_MAX) {
            const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
            for (uint64_t s = 0; mh && s < db->sb.mem_slot_count; ++s)
                if (mh[s].id != 0 && mh[s].state == XKSM_STATE_ACTIVE && mh[s].ns_id == target)
                    ++c;
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return c;
}

uint64_t art_memory_slot_count(const art_db *db)
{
    return db ? db->sb.mem_slot_count : 0;
}

int art_memory_slot_view(const art_db *db, uint64_t slot, int active_only,
                         art_meta_hot *meta_out, const char **text_out, size_t *len_out)
{
    if (!db || slot >= db->sb.mem_slot_count || !db->meta_hot.ptr)
        return 0;
    const art_meta_hot *m = &((const art_meta_hot *)db->meta_hot.ptr)[slot];
    if (m->id == 0)
        return 0;
    if (active_only && m->state != XKSM_STATE_ACTIVE)
        return 0;
    if (m->text_off + m->text_len > db->sb.text_slab_len ||
        m->text_off + m->text_len > db->text.map_len)
        return 0;
    if (meta_out)
        *meta_out = *m;
    if (text_out)
        *text_out = m->text_len ? ((const char *)db->text.ptr + m->text_off) : "";
    if (len_out)
        *len_out = m->text_len;
    return 1;
}

typedef struct id_time_pair {
    int64_t t;
    int64_t id;
} id_time_pair;

static int cmp_id_time_desc(const void *a, const void *b)
{
    const id_time_pair *x = a, *y = b;
    if (x->t != y->t)
        return (x->t < y->t) ? 1 : -1;
    return (x->id < y->id) ? 1 : (x->id > y->id ? -1 : 0);
}

static int cmp_id_time_asc(const void *a, const void *b)
{
    const id_time_pair *x = a, *y = b;
    if (x->t != y->t)
        return (x->t > y->t) ? 1 : -1;
    return (x->id > y->id) ? 1 : (x->id < y->id ? -1 : 0);
}

xksm_status art_memory_ids(art_db *db, const char *ns, size_t offset, size_t limit,
                           xksm_id **ids_out, size_t *count_out)
{
    if (!db || !ids_out || !count_out)
        return XKSM_EINVAL;
    *ids_out = NULL;
    *count_out = 0;
    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;
    pthread_rwlock_rdlock(&db->rwlock);
    uint32_t target = ns ? art_ns_find(db, ns) : UINT32_MAX;
    if (ns && target == UINT32_MAX) {
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_OK;
    }
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    size_t cap = (size_t)db->sb.active_mem_count;
    id_time_pair *arr = cap ? malloc(cap * sizeof *arr) : NULL;
    if (cap && !arr) {
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    size_t n = 0;
    for (uint64_t s = 0; mh && s < db->sb.mem_slot_count; ++s) {
        if (mh[s].id == 0 || mh[s].state != XKSM_STATE_ACTIVE)
            continue;
        if (ns && mh[s].ns_id != target)
            continue;
        if (n == cap) {
            size_t nc = cap ? cap * 2u : 256u;
            id_time_pair *na = realloc(arr, nc * sizeof *na);
            if (!na) {
                free(arr);
                pthread_rwlock_unlock(&db->rwlock);
                return XKSM_ENOMEM;
            }
            arr = na;
            cap = nc;
        }
        int64_t eff = (mh[s].event_us != XKSM_TIME_NONE) ? mh[s].event_us : mh[s].created_us;
        arr[n++] = (id_time_pair){eff, mh[s].id};
    }
    pthread_rwlock_unlock(&db->rwlock);

    if (n > 1)
        qsort(arr, n, sizeof *arr, cmp_id_time_desc);
    if (offset >= n) {
        free(arr);
        return XKSM_OK;
    }
    size_t take = n - offset;
    if (limit > 0 && take > limit)
        take = limit;
    xksm_id *res = malloc(take * sizeof *res);
    if (!res) {
        free(arr);
        return XKSM_ENOMEM;
    }
    for (size_t i = 0; i < take; ++i)
        res[i] = arr[offset + i].id;
    free(arr);
    *ids_out = res;
    *count_out = take;
    return XKSM_OK;
}

/* ---- sources ---------------------------------------------------------------------------- */

xksm_status art_source_find_sha256(art_db *db, const uint8_t sha256[32], int64_t *id_out)
{
    if (!db || !sha256 || !id_out)
        return XKSM_EINVAL;
    *id_out = 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_wrlock(&db->rwlock);
    }
    int64_t id = src_dedup_find_locked(db, sha256);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    *id_out = id;
    return id > 0 ? XKSM_EXISTS : XKSM_ENOTFOUND;
}

xksm_status art_source_put_ex(art_db *db, int64_t explicit_id, const char *kind, const char *uri,
                              const void *body, size_t body_len, int has_body,
                              const uint8_t sha256_in[32], int64_t imported_us, int64_t *id_out)
{
    if (!db || !kind || !uri)
        return XKSM_EINVAL;
    if (id_out)
        *id_out = 0;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint8_t sha[32], sha3[64];
    if (sha256_in)
        memcpy(sha, sha256_in, 32);
    else
        xksm__sha256(body ? body : "", has_body ? body_len : 0u, sha);
    if (has_body)
        xksm__sha3_512(body ? body : "", body_len, sha3);
    else
        memset(sha3, 0, sizeof sha3);

    if (explicit_id <= 0) {
        int64_t dup = src_dedup_find_locked(db, sha);
        if (dup > 0) {
            if (id_out)
                *id_out = dup;
            return write_leave(db, auto_txn, XKSM_EXISTS);
        }
    }

    int64_t id = explicit_id > 0 ? explicit_id : (int64_t)db->sb.next_src_id;
    uint64_t slot = (uint64_t)(id - 1);
    uint64_t new_slots = (slot + 1ull > db->sb.src_slot_count) ? (slot + 1ull) : db->sb.src_slot_count;

    size_t klen = strlen(kind);
    size_t ulen = strlen(uri);
    uint64_t m_off = db->sb.src_meta_slab_len;
    uint64_t new_m_len = m_off + klen + 1ull + ulen + 1ull;
    uint64_t b_off = UINT64_MAX;
    uint64_t new_b_len = db->sb.src_body_slab_len;
    if (has_body) {
        b_off = new_b_len;
        new_b_len = b_off + body_len;
    }

    if (!art__remap(&db->sources, new_slots * sizeof(art_source_rec), 1) ||
        !art__remap(&db->src_meta, new_m_len, 1) ||
        (has_body && body_len > 0 && !art__remap(&db->src_body, new_b_len, 1)))
        return write_leave(db, auto_txn,
                           art__fail(db, XKSM_EIO, "source put remap failed: %s", strerror(errno)));

    uint8_t *mp = (uint8_t *)db->src_meta.ptr;
    memcpy(mp + m_off, kind, klen + 1u);
    uint64_t u_off = m_off + klen + 1ull;
    memcpy(mp + u_off, uri, ulen + 1u);

    if (has_body && body_len > 0 && body)
        memcpy((uint8_t *)db->src_body.ptr + b_off, body, body_len);

    art_source_rec *sr = (art_source_rec *)db->sources.ptr;
    sr[slot] = (art_source_rec){
        .id = id,
        .body_off = b_off,
        .body_len = (uint64_t)body_len,
        .imported_us = imported_us,
        .uri_off = (uint32_t)u_off,
        .uri_len = (uint32_t)ulen,
        .kind_off = (uint32_t)m_off,
        .kind_len = (uint32_t)klen,
        .flags = has_body ? 1u : 0u,
        .pad = 0u,
    };
    memcpy(sr[slot].sha256, sha, 32);
    memcpy(sr[slot].sha3_512, sha3, 64);

    db->sb.src_slot_count = new_slots;
    if ((uint64_t)id >= db->sb.next_src_id)
        db->sb.next_src_id = (uint64_t)id + 1ull;
    db->sb.src_meta_slab_len = new_m_len;
    db->sb.src_body_slab_len = new_b_len;

    if (db->src_dedup_built) {
        if ((size_t)(db->sb.src_slot_count + 16ull) * 2u > db->src_dedup_cap) {
            db->src_dedup_built = 0;
        } else {
            uint64_t h = src_sha_hash(sha);
            size_t mask = db->src_dedup_cap - 1u;
            size_t idx = (size_t)h & mask;
            while (db->src_dedup[idx].h != 0)
                idx = (idx + 1u) & mask;
            db->src_dedup[idx].h = h;
            db->src_dedup[idx].src_id = id;
        }
    }

    db->txn_dirty = 1;
    if (id_out)
        *id_out = id;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_source_info(art_db *db, int64_t id, char *uri, size_t cap, int64_t *imported_us)
{
    if (!db || id <= 0)
        return XKSM_EINVAL;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t slot = (uint64_t)(id - 1);
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    if (!sr || slot >= db->sb.src_slot_count || sr[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    if (uri && cap > 0) {
        size_t ul = sr[slot].uri_len;
        if ((uint64_t)sr[slot].uri_off + ul <= db->src_meta.map_len) {
            size_t cp = ul < cap - 1 ? ul : cap - 1;
            memcpy(uri, (const char *)db->src_meta.ptr + sr[slot].uri_off, cp);
            uri[cp] = 0;
        } else {
            uri[0] = 0;
        }
    }
    if (imported_us)
        *imported_us = sr[slot].imported_us;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_source_sha256(art_db *db, int64_t id, uint8_t sha256_out[32], int64_t *bytes_out)
{
    if (!db || id <= 0 || !sha256_out)
        return XKSM_EINVAL;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t slot = (uint64_t)(id - 1);
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    if (!sr || slot >= db->sb.src_slot_count || sr[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    memcpy(sha256_out, sr[slot].sha256, 32);
    if (bytes_out)
        *bytes_out = (int64_t)sr[slot].body_len;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_source_body(art_db *db, int64_t id, void **body_out, size_t *len_out,
                            int *has_body_out, uint8_t sha256_out[32])
{
    if (!db || id <= 0)
        return XKSM_EINVAL;
    if (body_out)
        *body_out = NULL;
    if (len_out)
        *len_out = 0;
    if (has_body_out)
        *has_body_out = 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    uint64_t slot = (uint64_t)(id - 1);
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    if (!sr || slot >= db->sb.src_slot_count || sr[slot].id != id) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    int hb = (sr[slot].flags & 1u) != 0 && sr[slot].body_off != UINT64_MAX;
    if (has_body_out)
        *has_body_out = hb;
    if (sha256_out)
        memcpy(sha256_out, sr[slot].sha256, 32);
    if (len_out)
        *len_out = (size_t)sr[slot].body_len;
    if (body_out && hb) {
        size_t bl = (size_t)sr[slot].body_len;
        if (bl > 0 && sr[slot].body_off + bl > db->src_body.map_len) {
            if (need_lock)
                pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ECORRUPT;
        }
        uint8_t *cp = malloc(bl + 1u);
        if (!cp) {
            if (need_lock)
                pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
        if (bl > 0)
            memcpy(cp, (const uint8_t *)db->src_body.ptr + sr[slot].body_off, bl);
        cp[bl] = 0;
        *body_out = cp;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_source_delete(art_db *db, int64_t id)
{
    if (!db || id <= 0)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    uint64_t slot = (uint64_t)(id - 1);
    art_source_rec *sr = (art_source_rec *)db->sources.ptr;
    if (!sr || slot >= db->sb.src_slot_count || sr[slot].id != id)
        return write_leave(db, auto_txn, XKSM_ENOTFOUND);
    if ((sr[slot].flags & 1u) && sr[slot].body_off != UINT64_MAX && sr[slot].body_len > 0 &&
        db->src_body.ptr && sr[slot].body_off + sr[slot].body_len <= db->src_body.map_len)
        memset((uint8_t *)db->src_body.ptr + sr[slot].body_off, 0, (size_t)sr[slot].body_len);
    memset(&sr[slot], 0, sizeof sr[slot]);
    /* ON DELETE SET NULL on memories referencing this source */
    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    for (uint64_t m = 0; mh && m < db->sb.mem_slot_count; ++m)
        if (mh[m].id != 0 && mh[m].source_id == id)
            mh[m].source_id = 0;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

int art_source_has_active_memory(art_db *db, int64_t source_id)
{
    if (!db || source_id <= 0)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        if (art_refresh(db) != XKSM_OK)
            return 0;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int found = 0;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    for (uint64_t s = 0; mh && s < db->sb.mem_slot_count; ++s) {
        if (mh[s].id != 0 && mh[s].state == XKSM_STATE_ACTIVE && mh[s].source_id == source_id) {
            found = 1;
            break;
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return found;
}

xksm_status art_source_ids_with_prefix(art_db *db, const char *uri_prefix, int active_only,
                                       xksm_id **ids_out, size_t *count_out)
{
    if (!db || !uri_prefix || !ids_out || !count_out)
        return XKSM_EINVAL;
    *ids_out = NULL;
    *count_out = 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    size_t plen = strlen(uri_prefix);
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    const char *mp = (const char *)db->src_meta.ptr;

    /* Optional bitmap of sources with active memories */
    uint8_t *has_act = NULL;
    if (active_only && db->sb.src_slot_count > 0) {
        has_act = calloc((size_t)((db->sb.src_slot_count + 7ull) / 8ull), 1);
        if (!has_act) {
            if (need_lock)
                pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
        const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
        for (uint64_t m = 0; mh && m < db->sb.mem_slot_count; ++m) {
            if (mh[m].id != 0 && mh[m].state == XKSM_STATE_ACTIVE && mh[m].source_id > 0) {
                uint64_t ss = (uint64_t)(mh[m].source_id - 1);
                if (ss < db->sb.src_slot_count)
                    has_act[ss >> 3] |= (uint8_t)(1u << (ss & 7u));
            }
        }
    }

    xksm_id *res = NULL;
    size_t n = 0, cap = 0;
    for (uint64_t s = 0; sr && mp && s < db->sb.src_slot_count; ++s) {
        if (sr[s].id == 0)
            continue;
        if (active_only && (!has_act || !(((unsigned)has_act[s >> 3] >> (s & 7u)) & 1u)))
            continue;
        if (sr[s].uri_len < plen || (uint64_t)sr[s].uri_off + plen > db->src_meta.map_len)
            continue;
        if (memcmp(mp + sr[s].uri_off, uri_prefix, plen) != 0)
            continue;
        if (n == cap) {
            size_t nc = cap ? cap * 2u : 256u;
            xksm_id *nr = realloc(res, nc * sizeof *nr);
            if (!nr) {
                free(res);
                free(has_act);
                if (need_lock)
                    pthread_rwlock_unlock(&db->rwlock);
                return XKSM_ENOMEM;
            }
            res = nr;
            cap = nc;
        }
        res[n++] = sr[s].id;
    }
    free(has_act);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    *ids_out = res;
    *count_out = n;
    return XKSM_OK;
}

/* ---- dense F16 vector slabs & parallel AVX2+FMA3+F16C scan ------------------------------ */

static int vec_finite_nonzero(const float *v, size_t dim)
{
    double n2 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!isfinite(v[i]))
            return 0;
        n2 += (double)v[i] * (double)v[i];
    }
    return n2 > 0.0;
}

static int model_ensure_locked(art_db *db, const char *model, size_t dim)
{
    const char *m = (model && *model) ? model : XKSM_SEMANTIC_MODEL;
    int idx = model_find_locked(db, m);
    if (idx < 0) {
        if (db->n_models >= ART_MAX_MODELS)
            return -1;
        idx = (int)db->n_models++;
        art_model_slab *ms = &db->models[idx];
        memset(ms, 0, sizeof *ms);
        ms->vecs.fd = -1;
        ms->bits.fd = -1;
        ms->q4.fd = -1;
        ms->q4n.fd = -1;
        ms->bin.fd = -1;
        snprintf(ms->name, sizeof ms->name, "%s", m);
        ms->model_id = (uint32_t)idx;
        ms->dim = (uint32_t)dim;
        ms->stride_u16 = stride_for_dim(dim);
        ms->count = 0;
        db->models_dirty = 1;
        if (!open_model_slabs(db, (uint32_t)idx))
            return -1;
    } else {
        art_model_slab *ms = &db->models[idx];
        if (ms->dim == 0) {
            ms->dim = (uint32_t)dim;
            ms->stride_u16 = stride_for_dim(dim);
            db->models_dirty = 1;
        } else if (ms->dim != dim) {
            return -2; /* dimension mismatch */
        }
    }
    return idx;
}

xksm_status art_vec_clear_model(art_db *db, const char *model)
{
    if (!db)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    int idx = model_find_locked(db, model);
    if (idx >= 0) {
        art_model_slab *ms = &db->models[idx];
        if (idx == 0) {
            art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
            for (uint64_t s = 0; mh && s < db->sb.mem_slot_count; ++s)
                mh[s].has_vec = 0;
        } else if (ms->bits.ptr && ms->bits.map_len > 0) {
            memset(ms->bits.ptr, 0, ms->bits.map_len);
        }
        if (ms->vecs.ptr && ms->vecs.map_len > 0)
            memset(ms->vecs.ptr, 0, ms->vecs.map_len);
        if (idx == 0) {
            if (ms->q4.ptr && ms->q4.map_len > 0)
                memset(ms->q4.ptr, 0, ms->q4.map_len);
            if (ms->q4n.ptr && ms->q4n.map_len > 0)
                memset(ms->q4n.ptr, 0, ms->q4n.map_len);
            if (ms->bin.ptr && ms->bin.map_len > 0)
                memset(ms->bin.ptr, 0, ms->bin.map_len);
        }
        ms->dim = 0;
        ms->stride_u16 = 0;
        ms->count = 0;
        db->models_dirty = 1;
        db->sb.vec_epoch++;
        db->txn_dirty = 1;
    }
    return write_leave(db, auto_txn, XKSM_OK);
}

size_t art_vec_dim_model(art_db *db, const char *model)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int idx = model_find_locked(db, model);
    size_t d = (idx >= 0) ? (size_t)db->models[idx].dim : 0u;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return d;
}

size_t art_vec_count_model(art_db *db, const char *model)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int idx = model_find_locked(db, model);
    size_t c = (idx >= 0) ? (size_t)db->models[idx].count : 0u;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return c;
}

int art_vec_has(const art_db *db, const char *model, int64_t mem_id)
{
    if (!db || mem_id <= 0)
        return 0;
    int idx = model_find_locked(db, model);
    return idx >= 0 && slot_has_vec_model(db, idx, (uint64_t)(mem_id - 1));
}

size_t art_vec_dim(art_db *db) { return art_vec_dim_model(db, NULL); }
size_t art_vec_count(art_db *db) { return art_vec_count_model(db, NULL); }
uint64_t art_vec_epoch(const art_db *db) { return db ? db->sb.vec_epoch : 0; }

xksm_status art_vec_put_f32_model(art_db *db, const char *model, int64_t mem_id, const float *vec,
                                  size_t dim)
{
    if (!db || mem_id <= 0 || !vec || dim == 0 || dim > 65536u)
        return XKSM_EINVAL;
    if (!vec_finite_nonzero(vec, dim))
        return art__fail(db, XKSM_EINVAL, "vector must be finite and non-zero");

    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint64_t slot = (uint64_t)(mem_id - 1);
    art_meta_hot *mh = (art_meta_hot *)db->meta_hot.ptr;
    if (!mh || slot >= db->sb.mem_slot_count || mh[slot].id != mem_id)
        return write_leave(db, auto_txn, XKSM_ENOTFOUND);

    int midx = model_ensure_locked(db, model, dim);
    if (midx == -2)
        return write_leave(db, auto_txn,
                           art__fail(db, XKSM_EINVAL, "vector dim %zu mismatches existing model dim",
                                     dim));
    if (midx < 0)
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot open model slab"));

    art_model_slab *ms = &db->models[midx];
    uint64_t need_vec = (slot + 1ull) * (uint64_t)ms->stride_u16 * 2ull;
    if (!art__remap(&ms->vecs, need_vec, 1))
        return write_leave(db, auto_txn,
                           art__fail(db, XKSM_EIO, "vector slab remap failed: %s", strerror(errno)));
    if (midx > 0) {
        uint64_t need_bits = (slot + 8ull) / 8ull;
        if (!art__remap(&ms->bits, need_bits, 1))
            return write_leave(db, auto_txn,
                               art__fail(db, XKSM_EIO, "vector bits remap failed"));
    }

    uint16_t *dst = (uint16_t *)ms->vecs.ptr + slot * (uint64_t)ms->stride_u16;
    art_f32_to_f16_vec(vec, dst, dim, 1);
    for (size_t i = dim; i < ms->stride_u16; ++i)
        dst[i] = 0;

    if (midx == 0 && dim == 128u) {
        if (ms->q4.fd < 0 && ms->count == 0)
            (void)open_quant_slabs_writable(db, ms, slot + 1ull);
        if (ms->q4.fd >= 0 && ms->q4n.fd >= 0 && ms->bin.fd >= 0 &&
            art__remap(&ms->q4, (slot + 1ull) * 64ull, 1) &&
            art__remap(&ms->q4n, (slot + 1ull) * 4ull, 1) &&
            art__remap(&ms->bin, (slot + 1ull) * 16ull, 1)) {
            float v_unit[128];
            art_f16_to_f32_vec(dst, v_unit, 128u);
            art_quant_encode_128(v_unit, (uint64_t *)ms->bin.ptr + slot * 2ull,
                                 (uint8_t *)ms->q4.ptr + slot * 64ull,
                                 (float *)ms->q4n.ptr + slot);
        }
    }

    int already = slot_has_vec_model(db, midx, slot);
    if (midx == 0) {
        mh[slot].has_vec = 1;
    } else {
        ((uint8_t *)ms->bits.ptr)[slot >> 3] |= (uint8_t)(1u << (slot & 7u));
    }
    if (!already) {
        ms->count++;
        db->models_dirty = 1;
    } else {
        db->sb.vec_epoch++;
    }
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_vec_put_f32(art_db *db, int64_t mem_id, const float *vec, size_t dim)
{
    return art_vec_put_f32_model(db, NULL, mem_id, vec, dim);
}

xksm_status art_vec_get_f32_model(art_db *db, const char *model, int64_t mem_id, float *out,
                                  size_t dim)
{
    if (!db || mem_id <= 0 || !out || dim == 0)
        return XKSM_EINVAL;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int midx = model_find_locked(db, model);
    uint64_t slot = (uint64_t)(mem_id - 1);
    if (midx < 0 || !slot_has_vec_model(db, midx, slot)) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOTFOUND;
    }
    const art_model_slab *ms = &db->models[midx];
    if (ms->dim != dim || !ms->vecs.ptr ||
        (slot + 1ull) * (uint64_t)ms->stride_u16 * 2ull > ms->vecs.map_len) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return XKSM_EINVAL;
    }
    const uint16_t *row = (const uint16_t *)ms->vecs.ptr + slot * (uint64_t)ms->stride_u16;
    art_f16_to_f32_vec(row, out, dim);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

xksm_status art_vec_get_f32(art_db *db, int64_t mem_id, float *out, size_t dim)
{
    return art_vec_get_f32_model(db, NULL, mem_id, out, dim);
}

int art_vec_has_quant(art_db *db)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    int ok = 0;
    if (db->n_models > 0) {
        const art_model_slab *ms = &db->models[0];
        uint64_t n = db->sb.mem_slot_count;
        ok = (ms->dim == 128u && ms->q4.ptr && ms->q4n.ptr && ms->bin.ptr &&
              ms->q4.map_len >= n * 64ull && ms->q4n.map_len >= n * 4ull &&
              ms->bin.map_len >= n * 16ull);
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return ok;
}

xksm_status art_vec_rebuild_quant(art_db *db)
{
    if (!db)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    if (db->n_models == 0 || db->models[0].dim != 128u || !db->models[0].vecs.ptr ||
        !db->meta_hot.ptr) {
        return write_leave(db, auto_txn, XKSM_OK);
    }
    art_model_slab *ms = &db->models[0];
    uint64_t max_rows = (ms->stride_u16 > 0)
                            ? (ms->vecs.map_len / ((uint64_t)ms->stride_u16 * 2ull))
                            : 0ull;
    uint64_t n_slots = db->sb.mem_slot_count;
    if (n_slots > max_rows)
        n_slots = max_rows;
    if (n_slots == 0)
        return write_leave(db, auto_txn, XKSM_OK);
    if (!open_quant_slabs_writable(db, ms, n_slots))
        return write_leave(db, auto_txn,
                           art__fail(db, XKSM_EIO, "cannot open/remap Q4+Binary slabs"));

    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const uint16_t *vecs = (const uint16_t *)ms->vecs.ptr;
    uint8_t *q4 = (uint8_t *)ms->q4.ptr;
    float *q4n = (float *)ms->q4n.ptr;
    uint64_t *bin = (uint64_t *)ms->bin.ptr;
    size_t stride = ms->stride_u16;

    for (uint64_t s = 0; s < n_slots; ++s) {
        if (mh[s].id > 0 && mh[s].has_vec) {
            float v_unit[128];
            art_f16_to_f32_vec(vecs + s * stride, v_unit, 128u);
            art_quant_encode_128(v_unit, bin + s * 2ull, q4 + s * 64ull, q4n + s);
        } else {
            memset(q4 + s * 64ull, 0, 64u);
            q4n[s] = 0.0f;
            bin[s * 2ull] = 0;
            bin[s * 2ull + 1ull] = 0;
        }
    }
    db->sb.vec_epoch++;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

/* Min-heap of size <= K for top-K (higher score better; ties broken by smaller id) */
typedef struct topk_item {
    float score;
    int64_t id;
} topk_item;

/* Return 1 if a is strictly WORSE than b (so a sits higher in min-heap to be evicted first) */
static inline int worse_than(topk_item a, topk_item b)
{
    return (a.score < b.score) || (a.score == b.score && a.id > b.id);
}

static inline void topk_push(topk_item *h, size_t *n, size_t cap, float score, int64_t id)
{
    topk_item it = {score, id};
    size_t sz = *n;
    if (sz < cap) {
        size_t i = sz++;
        while (i > 0) {
            size_t p = (i - 1u) >> 1;
            if (!worse_than(it, h[p]))
                break;
            h[i] = h[p];
            i = p;
        }
        h[i] = it;
        *n = sz;
        return;
    }
    if (!worse_than(h[0], it))
        return;
    size_t i = 0;
    for (;;) {
        size_t l = (i << 1) + 1u;
        if (l >= cap)
            break;
        size_t r = l + 1u;
        size_t c = (r < cap && worse_than(h[r], h[l])) ? r : l;
        if (!worse_than(h[c], it))
            break;
        h[i] = h[c];
        i = c;
    }
    h[i] = it;
}

typedef struct vec_scan_job {
    const art_meta_hot *mh;
    const art_lineage_rec *lin;
    uint64_t lin_slots;
    const uint16_t *vecs;
    const uint8_t *bits; /* NULL for model 0 */
    const uint8_t *q4;   /* 64 B/slot rotated Q4 (model 0, D=128) */
    const float *q4n;    /* 4 B/slot 1/||c|| */
    const uint64_t *bin; /* 16 B/slot 1-bit sign code */
    uint64_t n_slots;
    size_t dim;
    size_t stride_u16;
    const float *q_unit;
    uint64_t q_bin[2];
    int8_t qe[64];
    int8_t qo[64];
    int32_t q_bias;
    size_t q4_cand_k;
    size_t bin_cand_k;
    uint64_t l3_hot_start; /* slots >= l3_hot_start stay strictly inside l3_budget_bytes (8 MiB) */
    uint32_t target_ns;
    int filter_ns;
    uint32_t categories;
    int64_t after_us;
    int64_t before_us;
    int64_t as_of_us;
    int64_t now_us;
    size_t limit;
    topk_item *heaps; /* nworkers * limit */
    size_t *counts;   /* nworkers */
} vec_scan_job;

static inline int row_matches(const art_meta_hot *m, const art_lineage_rec *lin,
                              uint64_t lin_slots, const uint8_t *bits, uint64_t s,
                              int filter_ns, uint32_t target_ns, uint32_t cats,
                              int64_t after_us, int64_t before_us, int64_t as_of_us,
                              int64_t now_us)
{
    if (!art__slot_valid_at(m, lin, lin_slots, s, as_of_us, now_us))
        return 0;
    if (bits) {
        if (!(((unsigned)bits[s >> 3] >> (s & 7u)) & 1u))
            return 0;
    } else {
        if (!m->has_vec)
            return 0;
    }
    if (filter_ns && m->ns_id != target_ns)
        return 0;
    if (cats && !((cats >> m->category) & 1u))
        return 0;
    if (after_us != 0 || before_us != 0) {
        int64_t t = (m->event_us != XKSM_TIME_NONE) ? m->event_us : m->created_us;
        if (after_us != 0 && t < after_us)
            return 0;
        if (before_us != 0 && t > before_us)
            return 0;
    }
    return 1;
}

static void vec_scan_worker(void *arg, unsigned w, unsigned nw)
{
    vec_scan_job *j = (vec_scan_job *)arg;
    uint64_t start = (j->n_slots * (uint64_t)w) / (uint64_t)nw;
    uint64_t end = (j->n_slots * (uint64_t)(w + 1u)) / (uint64_t)nw;
    topk_item *heap = j->heaps + (size_t)w * j->limit;
    size_t count = 0;

    const art_meta_hot *mh = j->mh;
    const art_lineage_rec *lin = j->lin;
    const uint64_t lin_slots = j->lin_slots;
    const uint16_t *vecs = j->vecs;
    const uint8_t *bits = j->bits;
    const size_t stride = j->stride_u16;
    const size_t dim = j->dim;
    const float *q = j->q_unit;

    uint64_t s = start;
    /* Fast 4-row batched AVX2+FMA3+F16C path whenever 4 consecutive slots match */
    while (s + 4ull <= end) {
        int m0 = row_matches(&mh[s], lin, lin_slots, bits, s, j->filter_ns, j->target_ns,
                             j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us);
        int m1 = row_matches(&mh[s + 1], lin, lin_slots, bits, s + 1, j->filter_ns, j->target_ns,
                             j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us);
        int m2 = row_matches(&mh[s + 2], lin, lin_slots, bits, s + 2, j->filter_ns, j->target_ns,
                             j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us);
        int m3 = row_matches(&mh[s + 3], lin, lin_slots, bits, s + 3, j->filter_ns, j->target_ns,
                             j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us);
        if (m0 & m1 & m2 & m3) {
            float sc[4];
            art_dot4_f16_f32(vecs + s * stride, stride, q, dim, sc);
            topk_push(heap, &count, j->limit, sc[0], mh[s].id);
            topk_push(heap, &count, j->limit, sc[1], mh[s + 1].id);
            topk_push(heap, &count, j->limit, sc[2], mh[s + 2].id);
            topk_push(heap, &count, j->limit, sc[3], mh[s + 3].id);
        } else {
            if (m0)
                topk_push(heap, &count, j->limit, art_dot_f16_f32(vecs + s * stride, q, dim),
                          mh[s].id);
            if (m1)
                topk_push(heap, &count, j->limit, art_dot_f16_f32(vecs + (s + 1) * stride, q, dim),
                          mh[s + 1].id);
            if (m2)
                topk_push(heap, &count, j->limit, art_dot_f16_f32(vecs + (s + 2) * stride, q, dim),
                          mh[s + 2].id);
            if (m3)
                topk_push(heap, &count, j->limit, art_dot_f16_f32(vecs + (s + 3) * stride, q, dim),
                          mh[s + 3].id);
        }
        s += 4ull;
    }
    for (; s < end; ++s) {
        if (row_matches(&mh[s], lin, lin_slots, bits, s, j->filter_ns, j->target_ns,
                        j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us)) {
            float sc = art_dot_f16_f32(vecs + s * stride, q, dim);
            topk_push(heap, &count, j->limit, sc, mh[s].id);
        }
    }
    j->counts[w] = count;
}

/* Stage 1: Orthogonal-Rotated Q4 (64 B/vec = 1 cache line, AVX2 vpmaddubsw) ->
 * Stage 2: Exact F16 rescore of top-cand_k candidates (0.000000 cosine error). */
static void vec_scan_q4_worker(void *arg, unsigned w, unsigned nw)
{
    vec_scan_job *j = (vec_scan_job *)arg;
    uint64_t start = (j->n_slots * (uint64_t)w) / (uint64_t)nw;
    uint64_t end = (j->n_slots * (uint64_t)(w + 1u)) / (uint64_t)nw;
    topk_item *heap = j->heaps + (size_t)w * j->limit;
    size_t count = 0;

    const art_meta_hot *mh = j->mh;
    const art_lineage_rec *lin = j->lin;
    const uint64_t lin_slots = j->lin_slots;
    const uint16_t *vecs = j->vecs;
    const uint8_t *q4 = j->q4;
    const float *q4n = j->q4n;
    const size_t stride = j->stride_u16;
    const float *q = j->q_unit;

    size_t cand_k = j->q4_cand_k;
    if (cand_k > 1024u)
        cand_k = 1024u;
    topk_item cand[1024];
    size_t ncand = 0;

    const uint64_t hot_start = j->l3_hot_start;
    for (uint64_t s = start; s < end; ++s) {
        if (!row_matches(&mh[s], lin, lin_slots, NULL, s, j->filter_ns, j->target_ns,
                         j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us))
            continue;
        if (s + 4ull < end) {
            /* Strict 8 MiB L3 buffer enforcement: cold historical slots stream with NTA
             * (locality 0) so they never evict the <=8 MiB hot working set (locality 3). */
            if (s >= hot_start)
                __builtin_prefetch(q4 + ((s + 4ull) << 6), 0, 3);
            else
                __builtin_prefetch(q4 + ((s + 4ull) << 6), 0, 0);
        }
        float invn = q4n[s];
        if (__builtin_expect(invn > 0.0f, 1)) {
            int32_t raw = art_dot_q4_128_raw(q4 + (s << 6), j->qe, j->qo, j->q_bias);
            topk_push(cand, &ncand, cand_k, (float)raw * invn, (int64_t)s);
        } else {
            float exact = art_dot_f16_f32(vecs + s * stride, q, 128u);
            topk_push(heap, &count, j->limit, exact, mh[s].id);
        }
    }

    for (size_t i = 0; i < ncand; ++i) {
        uint64_t s = (uint64_t)cand[i].id;
        float exact = art_dot_f16_f32(vecs + s * stride, q, 128u);
        topk_push(heap, &count, j->limit, exact, mh[s].id);
    }
    j->counts[w] = count;
}

/* 3-Stage Ultra-Scale Cascade (>500k slots where Q4 exceeds 32 MiB L3):
 * Stage 1: 1-bit Binary Hamming (16 B/vec, popcntll) -> top bin_cand_k
 * Stage 2: Rotated Q4 (64 B/vec, vpmaddubsw)         -> top q4_cand_k
 * Stage 3: Exact F16 rescore                         -> top limit */
static void vec_scan_bin_q4_worker(void *arg, unsigned w, unsigned nw)
{
    vec_scan_job *j = (vec_scan_job *)arg;
    size_t bin_k = j->bin_cand_k;
    if (bin_k > 4096u)
        bin_k = 4096u;
    topk_item *bcand = malloc(bin_k * sizeof *bcand);
    if (!bcand) {
        vec_scan_q4_worker(arg, w, nw);
        return;
    }

    uint64_t start = (j->n_slots * (uint64_t)w) / (uint64_t)nw;
    uint64_t end = (j->n_slots * (uint64_t)(w + 1u)) / (uint64_t)nw;
    topk_item *heap = j->heaps + (size_t)w * j->limit;
    size_t count = 0;

    const art_meta_hot *mh = j->mh;
    const art_lineage_rec *lin = j->lin;
    const uint64_t lin_slots = j->lin_slots;
    const uint16_t *vecs = j->vecs;
    const uint8_t *q4 = j->q4;
    const float *q4n = j->q4n;
    const uint64_t *bin = j->bin;
    const size_t stride = j->stride_u16;
    const float *q = j->q_unit;

    size_t nbcand = 0;
    for (uint64_t s = start; s < end; ++s) {
        if (!row_matches(&mh[s], lin, lin_slots, NULL, s, j->filter_ns, j->target_ns,
                         j->categories, j->after_us, j->before_us, j->as_of_us, j->now_us))
            continue;
        if (__builtin_expect(q4n[s] <= 0.0f, 0)) {
            float exact = art_dot_f16_f32(vecs + s * stride, q, 128u);
            topk_push(heap, &count, j->limit, exact, mh[s].id);
            continue;
        }
        int hd = art_hamming_128(j->q_bin, bin + s * 2ull);
        topk_push(bcand, &nbcand, bin_k, (float)(128 - 2 * hd), (int64_t)s);
    }

    size_t cand_k = j->q4_cand_k;
    if (cand_k > 1024u)
        cand_k = 1024u;
    topk_item qcand[1024];
    size_t nqcand = 0;
    for (size_t i = 0; i < nbcand; ++i) {
        uint64_t s = (uint64_t)bcand[i].id;
        int32_t raw = art_dot_q4_128_raw(q4 + (s << 6), j->qe, j->qo, j->q_bias);
        topk_push(qcand, &nqcand, cand_k, (float)raw * q4n[s], (int64_t)s);
    }
    free(bcand);

    for (size_t i = 0; i < nqcand; ++i) {
        uint64_t s = (uint64_t)qcand[i].id;
        float exact = art_dot_f16_f32(vecs + s * stride, q, 128u);
        topk_push(heap, &count, j->limit, exact, mh[s].id);
    }
    j->counts[w] = count;
}

static int topk_cmp_desc(const void *a, const void *b)
{
    const topk_item *x = a, *y = b;
    if (x->score != y->score)
        return (x->score < y->score) ? 1 : -1;
    return (x->id > y->id) ? 1 : (x->id < y->id ? -1 : 0);
}

xksm_status art_vec_scan_f16(art_db *db, const float *q_f32, size_t dim, const art_vec_filter *flt,
                             xksm_search_result *out)
{
    if (!db || !q_f32 || dim == 0 || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    if (!vec_finite_nonzero(q_f32, dim))
        return art__fail(db, XKSM_EINVAL, "query vector must be finite and non-zero");

    art_vec_filter f = {0};
    if (flt)
        f = *flt;
    size_t limit = f.limit ? f.limit : 10u;
    if (limit > 10000u)
        limit = 10000u;

    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;

    /* Unit-normalize query vector once */
    float *q_unit = malloc(dim * sizeof *q_unit);
    if (!q_unit)
        return XKSM_ENOMEM;
    double n2 = 0.0;
    for (size_t i = 0; i < dim; ++i)
        n2 += (double)q_f32[i] * (double)q_f32[i];
    float inv = (float)(1.0 / sqrt(n2));
    for (size_t i = 0; i < dim; ++i)
        q_unit[i] = q_f32[i] * inv;

    pthread_rwlock_rdlock(&db->rwlock);
    int midx = model_find_locked(db, f.model);
    if (midx < 0 || db->models[midx].count == 0 || db->models[midx].dim == 0 ||
        !db->models[midx].vecs.ptr || !db->meta_hot.ptr) {
        pthread_rwlock_unlock(&db->rwlock);
        free(q_unit);
        return XKSM_OK;
    }
    const art_model_slab *ms = &db->models[midx];
    if (ms->dim != dim) {
        pthread_rwlock_unlock(&db->rwlock);
        free(q_unit);
        return art__fail(db, XKSM_EINVAL, "query dim %zu != model dim %u", dim, ms->dim);
    }
    uint32_t target_ns = 0;
    int filter_ns = 0;
    if (f.ns) {
        target_ns = art_ns_find(db, f.ns);
        if (target_ns == UINT32_MAX) {
            pthread_rwlock_unlock(&db->rwlock);
            free(q_unit);
            return XKSM_OK;
        }
        filter_ns = 1;
    }

    uint64_t max_rows = (ms->stride_u16 > 0) ? (ms->vecs.map_len / ((uint64_t)ms->stride_u16 * 2ull)) : 0ull;
    uint64_t n_slots = db->sb.mem_slot_count;
    if (n_slots > max_rows)
        n_slots = max_rows;
    if (midx > 0 && ms->bits.ptr) {
        uint64_t max_bits = ms->bits.map_len * 8ull;
        if (n_slots > max_bits)
            n_slots = max_bits;
    }

    uint64_t crossover = f.serial_crossover_slots ? f.serial_crossover_slots : 2048ull;
    unsigned nw = (f.pool && n_slots >= crossover) ? xksm__pool_size(f.pool) : 1u;
    if (nw == 0)
        nw = 1u;
    if (f.used_parallel_out)
        *f.used_parallel_out = (nw > 1u && f.pool != NULL) ? 1 : 0;
    if (f.scanned_slots_out)
        *f.scanned_slots_out = n_slots;

    topk_item *heaps = malloc((size_t)nw * limit * sizeof *heaps);
    size_t *counts = calloc(nw, sizeof *counts);
    if (!heaps || !counts) {
        free(heaps);
        free(counts);
        pthread_rwlock_unlock(&db->rwlock);
        free(q_unit);
        return XKSM_ENOMEM;
    }

    uint64_t lin_slots = db->lineage.ptr ? (db->lineage.map_len / sizeof(art_lineage_rec)) : 0ull;
    int force_f16 = getenv("XKSM_FORCE_F16") != NULL;
    int force_q4 = getenv("XKSM_FORCE_Q4") != NULL;
    int force_bin = getenv("XKSM_FORCE_BIN") != NULL;
    int have_q4 = (midx == 0 && dim == 128u && ms->q4.ptr && ms->q4n.ptr &&
                   ms->q4.map_len >= n_slots * 64ull && ms->q4n.map_len >= n_slots * 4ull);
    int have_bin = (have_q4 && ms->bin.ptr && ms->bin.map_len >= n_slots * 16ull);
    int has_avx2 = (art_simd_detect() == ART_SIMD_AVX2_FMA_F16C);
    /* Q4-first memory recall: whenever Q4 slabs and AVX2 are present (unless XKSM_FORCE_F16),
     * scan all memory vectors in Q4 (or Binary -> Q4 above 500k) so host RAM/L3 stays free
     * for strictly IEEE-754 F16 n-grams (uni/bi/tri/quad/infini). */
    int scan_mode = 0; /* 0 = F16 direct, 1 = Q4 -> F16, 2 = Binary -> Q4 -> F16 */
    if (!force_f16 && have_q4 && has_avx2 && limit <= 512u) {
        if (force_bin && have_bin)
            scan_mode = 2;
        else if (force_q4)
            scan_mode = 1;
        else if (n_slots > 500000ull && have_bin)
            scan_mode = 2;
        else
            scan_mode = 1;
    }

    size_t q4_cand_k = limit * 4u;
    size_t min_q4_w = (512u + (size_t)nw - 1u) / (size_t)nw;
    if (min_q4_w < 128u)
        min_q4_w = 128u;
    if (q4_cand_k < min_q4_w)
        q4_cand_k = min_q4_w;
    if (q4_cand_k > 1024u)
        q4_cand_k = 1024u;
    size_t bin_cand_k = limit * 32u;
    size_t min_bin_w = (2048u + (size_t)nw - 1u) / (size_t)nw;
    if (min_bin_w < 1024u)
        min_bin_w = 1024u;
    if (bin_cand_k < min_bin_w)
        bin_cand_k = min_bin_w;
    if (bin_cand_k > 4096u)
        bin_cand_k = 4096u;

    uint64_t l3_bytes = db->l3_budget_bytes ? db->l3_budget_bytes : XKSM_L3_BYTES_DEFAULT;
    uint64_t l3_hot_slots = l3_bytes / 68ull; /* 64 B Q4 + 4 B Q4n = 68 B/slot */
    uint64_t l3_hot_start = (n_slots > l3_hot_slots) ? (n_slots - l3_hot_slots) : 0ull;

    vec_scan_job job = {
        .mh = (const art_meta_hot *)db->meta_hot.ptr,
        .lin = (const art_lineage_rec *)db->lineage.ptr,
        .lin_slots = lin_slots,
        .vecs = (const uint16_t *)ms->vecs.ptr,
        .bits = (midx > 0) ? (const uint8_t *)ms->bits.ptr : NULL,
        .q4 = have_q4 ? (const uint8_t *)ms->q4.ptr : NULL,
        .q4n = have_q4 ? (const float *)ms->q4n.ptr : NULL,
        .bin = have_bin ? (const uint64_t *)ms->bin.ptr : NULL,
        .n_slots = n_slots,
        .dim = dim,
        .stride_u16 = ms->stride_u16,
        .q_unit = q_unit,
        .q4_cand_k = q4_cand_k,
        .bin_cand_k = bin_cand_k,
        .l3_hot_start = l3_hot_start,
        .target_ns = target_ns,
        .filter_ns = filter_ns,
        .categories = f.categories,
        .after_us = f.after_us,
        .before_us = f.before_us,
        .as_of_us = f.as_of_us,
        .now_us = art_wall_now_us(),
        .limit = limit,
        .heaps = heaps,
        .counts = counts,
    };
    if (scan_mode > 0)
        art_quant_prep_query_128(q_unit, job.q_bin, job.qe, job.qo, &job.q_bias);

    double t_scan0 = now_s();
    void (*worker)(void *, unsigned, unsigned) =
        (scan_mode == 2) ? vec_scan_bin_q4_worker
                         : ((scan_mode == 1) ? vec_scan_q4_worker : vec_scan_worker);
    if (nw > 1u && f.pool)
        xksm__pool_run(f.pool, worker, &job);
    else
        worker(&job, 0, 1);
    uint64_t scan_us = (uint64_t)((now_s() - t_scan0) * 1e6);
    uint64_t rescores = (scan_mode > 0) ? ((uint64_t)nw * (uint64_t)q4_cand_k) : 0ull;
    if (rescores > n_slots)
        rescores = n_slots;
    uint64_t bytes_scanned =
        (scan_mode == 1) ? ((uint64_t)n_slots * 68ull + rescores * (uint64_t)dim * 2ull)
        : (scan_mode == 2) ? ((uint64_t)n_slots * 16ull + rescores * (uint64_t)dim * 2ull)
                           : ((uint64_t)n_slots * (uint64_t)dim * 2ull);
    art_telem_record_scan(db, (uint32_t)scan_mode, (uint64_t)n_slots, rescores, bytes_scanned,
                          scan_us);

    pthread_rwlock_unlock(&db->rwlock);
    free(q_unit);

    /* Merge worker top-K heaps */
    size_t total = 0;
    for (unsigned w = 0; w < nw; ++w)
        total += counts[w];

    if (total == 0) {
        free(heaps);
        free(counts);
        return XKSM_OK;
    }

    topk_item *merged = malloc(total * sizeof *merged);
    if (!merged) {
        free(heaps);
        free(counts);
        return XKSM_ENOMEM;
    }
    size_t k = 0;
    for (unsigned w = 0; w < nw; ++w) {
        if (counts[w] > 0) {
            memcpy(merged + k, heaps + (size_t)w * limit, counts[w] * sizeof *merged);
            k += counts[w];
        }
    }
    free(heaps);
    free(counts);

    qsort(merged, k, sizeof *merged, topk_cmp_desc);
    if (k > limit)
        k = limit;

    out->hits = calloc(k, sizeof *out->hits);
    if (!out->hits) {
        free(merged);
        return XKSM_ENOMEM;
    }
    for (size_t i = 0; i < k; ++i) {
        out->hits[i].id = merged[i].id;
        out->hits[i].score = (double)merged[i].score;
        out->hits[i].snippet = NULL;
    }
    out->count = k;
    free(merged);
    return XKSM_OK;
}

/* ---- zero-copy mmap F16 vocabulary (vocab.f16) ------------------------------------------ */

xksm_status art_vocab_write(art_db *db, const art_vocab_meta *meta, const float *pc,
                            const char *const *words, const uint64_t *counts, const float *vecs)
{
    if (!db || !meta || !pc || meta->dim == 0 || meta->nwords == 0 || !words || !counts || !vecs)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint64_t n = meta->nwords;
    uint32_t dim = meta->dim;
    uint32_t stride = stride_for_dim(dim);
    uint64_t hash_cap = 1024ull;
    while (hash_cap < n * 2ull)
        hash_cap <<= 1;

    uint64_t words_bytes = 0;
    for (uint64_t i = 0; i < n; ++i)
        words_bytes += strlen(words[i]) + 1ull;

    uint64_t pc_off = sizeof(art_vocab_hdr);
    uint64_t words_off = align_up_64(pc_off + (uint64_t)dim * sizeof(float));
    uint64_t entries_off = align_up_64(words_off + words_bytes);
    uint64_t vecs_off = align_up_64(entries_off + n * sizeof(art_vocab_entry));
    uint64_t hash_off = align_up_64(vecs_off + n * (uint64_t)stride * sizeof(uint16_t));
    uint64_t total_sz = hash_off + hash_cap * sizeof(uint32_t);

    uint8_t *buf = calloc(1, (size_t)total_sz);
    if (!buf)
        return write_leave(db, auto_txn, XKSM_ENOMEM);

    art_vocab_hdr *hdr = (art_vocab_hdr *)buf;
    memcpy(hdr->magic, ART_VOCAB_MAGIC, 8);
    hdr->version = 1;
    hdr->dim = dim;
    hdr->stride_u16 = stride;
    hdr->nwords = n;
    hdr->hash_cap = hash_cap;
    hdr->built_memories = meta->built_memories;
    hdr->total_count = meta->total_count;
    hdr->sif_a = meta->sif_a;
    memcpy(hdr->params, meta->params, sizeof hdr->params);
    hdr->pc_off = pc_off;
    hdr->words_off = words_off;
    hdr->entries_off = entries_off;
    hdr->vecs_off = vecs_off;
    hdr->hash_off = hash_off;

    memcpy(buf + pc_off, pc, (size_t)dim * sizeof(float));

    char *wptr = (char *)(buf + words_off);
    art_vocab_entry *ent = (art_vocab_entry *)(buf + entries_off);
    uint16_t *vptr = (uint16_t *)(buf + vecs_off);
    uint32_t *ht = (uint32_t *)(buf + hash_off);
    uint64_t mask = hash_cap - 1ull;

    uint64_t wcur = 0;
    for (uint64_t i = 0; i < n; ++i) {
        size_t l = strlen(words[i]);
        memcpy(wptr + wcur, words[i], l + 1u);
        ent[i].word_off = wcur;
        ent[i].word_len = (uint32_t)l;
        ent[i].pad = 0;
        ent[i].count = counts[i];
        wcur += l + 1ull;

        uint16_t *dst_v = vptr + i * (uint64_t)stride;
        art_f32_to_f16_vec(vecs + i * (size_t)dim, dst_v, dim, 0);

        uint64_t h = fnv64(words[i], l) & mask;
        while (ht[h] != 0)
            h = (h + 1ull) & mask;
        ht[h] = (uint32_t)(i + 1ull);
    }

    xksm__sha3_512(hdr, offsetof(art_vocab_hdr, sha3_512), hdr->sha3_512);

    char p[4200];
    int ok = file_path(db, "vocab.f16", p, sizeof p) && art__write_file_atomic(p, buf, (size_t)total_sz);
    free(buf);
    if (!ok)
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot write vocab.f16"));

    reload_optional_mmap(db, &db->vocab, "vocab.f16");
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

static const art_vocab_hdr *vocab_hdr_locked(const art_db *db)
{
    if (!db || !db->vocab.ptr || db->vocab.map_len < sizeof(art_vocab_hdr))
        return NULL;
    const art_vocab_hdr *h = (const art_vocab_hdr *)db->vocab.ptr;
    if (memcmp(h->magic, ART_VOCAB_MAGIC, 8) != 0 || h->version != 1 || h->dim == 0 ||
        h->nwords == 0 || h->hash_cap == 0 || (h->hash_cap & (h->hash_cap - 1ull)) != 0)
        return NULL;
    if (h->hash_off + h->hash_cap * sizeof(uint32_t) > db->vocab.map_len)
        return NULL;
    return h;
}

int art_vocab_get_meta(art_db *db, art_vocab_meta *meta_out, float *pc_out, size_t pc_cap)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_vocab_hdr *h = vocab_hdr_locked(db);
    if (!h) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }
    if (meta_out) {
        meta_out->nwords = h->nwords;
        meta_out->built_memories = h->built_memories;
        meta_out->total_count = h->total_count;
        meta_out->dim = h->dim;
        meta_out->sif_a = h->sif_a;
        memcpy(meta_out->params, h->params, sizeof h->params);
    }
    if (pc_out && pc_cap >= h->dim)
        memcpy(pc_out, (const uint8_t *)db->vocab.ptr + h->pc_off, (size_t)h->dim * sizeof(float));
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return 1;
}

int art_vocab_lookup(art_db *db, const char *word, uint32_t *id_out, uint64_t *count_out,
                     float *vec_out, size_t dim)
{
    if (!db || !word)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_vocab_hdr *h = vocab_hdr_locked(db);
    if (!h) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }
    const uint8_t *base = (const uint8_t *)db->vocab.ptr;
    const char *warena = (const char *)(base + h->words_off);
    const art_vocab_entry *ent = (const art_vocab_entry *)(base + h->entries_off);
    const uint32_t *ht = (const uint32_t *)(base + h->hash_off);
    size_t wl = strlen(word);
    uint64_t mask = h->hash_cap - 1ull;
    uint64_t idx = fnv64(word, wl) & mask;
    int found = 0;
    for (; ht[idx] != 0; idx = (idx + 1ull) & mask) {
        uint32_t id = ht[idx] - 1u;
        if (id < h->nwords && ent[id].word_len == wl &&
            memcmp(warena + ent[id].word_off, word, wl) == 0) {
            if (id_out)
                *id_out = id;
            if (count_out)
                *count_out = ent[id].count;
            if (vec_out && dim == h->dim) {
                const uint16_t *v = (const uint16_t *)(base + h->vecs_off) +
                                    (uint64_t)id * (uint64_t)h->stride_u16;
                art_f16_to_f32_vec(v, vec_out, dim);
            }
            found = 1;
            break;
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return found;
}

/* Copy a word's stored F16 vector (dim halves, no F32 round trip) under the read lock, so a
 * concurrent remap by another process's rebuild cannot leave the caller a dangling pointer.
 * Returns 1 if the word is in vocab.f16 and dim matches. */
int art_vocab_lookup_f16(art_db *db, const char *word, size_t wl, uint16_t *vec_out, size_t dim)
{
    if (!db || !word || !vec_out)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_vocab_hdr *h = vocab_hdr_locked(db);
    int found = 0;
    if (h && dim == h->dim) {
        const uint8_t *base = (const uint8_t *)db->vocab.ptr;
        const char *warena = (const char *)(base + h->words_off);
        const art_vocab_entry *ent = (const art_vocab_entry *)(base + h->entries_off);
        const uint32_t *ht = (const uint32_t *)(base + h->hash_off);
        uint64_t mask = h->hash_cap - 1ull;
        for (uint64_t idx = fnv64(word, wl) & mask; ht[idx] != 0; idx = (idx + 1ull) & mask) {
            uint32_t id = ht[idx] - 1u;
            if (id < h->nwords && ent[id].word_len == wl &&
                memcmp(warena + ent[id].word_off, word, wl) == 0) {
                memcpy(vec_out,
                       (const uint16_t *)(base + h->vecs_off) +
                           (uint64_t)id * (uint64_t)h->stride_u16,
                       dim * sizeof(uint16_t));
                found = 1;
                break;
            }
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return found;
}

int art_vocab_get_by_id(art_db *db, uint32_t id, const char **word_out, uint64_t *count_out,
                        float *vec_out, size_t dim)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_vocab_hdr *h = vocab_hdr_locked(db);
    if (!h || id >= h->nwords) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }
    const uint8_t *base = (const uint8_t *)db->vocab.ptr;
    const char *warena = (const char *)(base + h->words_off);
    const art_vocab_entry *ent = (const art_vocab_entry *)(base + h->entries_off);
    if (word_out)
        *word_out = warena + ent[id].word_off;
    if (count_out)
        *count_out = ent[id].count;
    if (vec_out && dim == h->dim) {
        const uint16_t *v = (const uint16_t *)(base + h->vecs_off) +
                            (uint64_t)id * (uint64_t)h->stride_u16;
        art_f16_to_f32_vec(v, vec_out, dim);
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return 1;
}

size_t art_vocab_size(art_db *db)
{
    art_vocab_meta m;
    return art_vocab_get_meta(db, &m, NULL, 0) ? (size_t)m.nwords : 0u;
}

size_t art_vocab_built_memories(art_db *db)
{
    art_vocab_meta m;
    return art_vocab_get_meta(db, &m, NULL, 0) ? (size_t)m.built_memories : 0u;
}

size_t art_vocab_dim(art_db *db)
{
    art_vocab_meta m;
    return art_vocab_get_meta(db, &m, NULL, 0) ? (size_t)m.dim : 0u;
}

/* ---- zero-copy mmap F16 character subword n-gram table (ngrams.f16) --------------------- */

uint32_t art_ngram_bucket(const char *s, size_t len, uint32_t mask)
{
    uint64_t h = fnv64(s, len);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return (uint32_t)h & mask;
}

static const art_ngram_hdr *ngram_hdr_locked(const art_db *db)
{
    if (!db || !db->ngrams.ptr || db->ngrams.map_len < sizeof(art_ngram_hdr))
        return NULL;
    const art_ngram_hdr *h = (const art_ngram_hdr *)db->ngrams.ptr;
    if (memcmp(h->magic, ART_NGRAM_MAGIC, 8) != 0 || h->version != 1u || h->dim == 0 ||
        h->stride_u16 < h->dim || h->n_buckets == 0 || (h->n_buckets & (h->n_buckets - 1u)) != 0 ||
        h->min_n == 0 || h->max_n < h->min_n)
        return NULL;
    uint64_t need = h->vecs_off + (uint64_t)h->n_buckets * (uint64_t)h->stride_u16 * 2ull;
    if (need > db->ngrams.map_len)
        return NULL;
    return h;
}

xksm_status art_ngrams_write(art_db *db, uint32_t dim, uint32_t nbuckets, uint32_t min_n,
                             uint32_t max_n, uint64_t trained_words, uint64_t active_buckets,
                             uint64_t total_ngram_tokens, const float *vecs)
{
    if (!db || dim == 0 || nbuckets == 0 || (nbuckets & (nbuckets - 1u)) != 0 || min_n == 0 ||
        max_n < min_n || !vecs)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint32_t stride = stride_for_dim(dim);
    uint64_t vecs_off = align_up_64(sizeof(art_ngram_hdr));
    uint64_t total_sz = vecs_off + (uint64_t)nbuckets * (uint64_t)stride * sizeof(uint16_t);
    uint8_t *buf = calloc(1, (size_t)total_sz);
    if (!buf)
        return write_leave(db, auto_txn, XKSM_ENOMEM);

    art_ngram_hdr *hdr = (art_ngram_hdr *)buf;
    memcpy(hdr->magic, ART_NGRAM_MAGIC, 8);
    hdr->version = 1u;
    hdr->dim = dim;
    hdr->stride_u16 = stride;
    hdr->n_buckets = nbuckets;
    hdr->min_n = min_n;
    hdr->max_n = max_n;
    hdr->vecs_off = vecs_off;
    hdr->trained_words = trained_words;
    hdr->active_buckets = active_buckets;
    hdr->total_ngram_tokens = total_ngram_tokens;

    uint16_t *vptr = (uint16_t *)(buf + vecs_off);
    for (uint32_t b = 0; b < nbuckets; ++b) {
        art_f32_to_f16_vec(vecs + (size_t)b * (size_t)dim,
                           vptr + (uint64_t)b * (uint64_t)stride, dim, 0);
    }

    char p[4200];
    int ok = file_path(db, "ngrams.f16", p, sizeof p) &&
             art__write_file_atomic(p, buf, (size_t)total_sz);
    free(buf);
    if (!ok)
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot write ngrams.f16"));

    reload_optional_mmap(db, &db->ngrams, "ngrams.f16");
    sync_ngram_ram_locked(db);
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

int art_ngrams_has(art_db *db, uint32_t *dim_out, uint32_t *nbuckets_out, uint32_t *min_n_out,
                   uint32_t *max_n_out)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_ngram_hdr *h = ngram_hdr_locked(db);
    int ok = h != NULL;
    if (ok) {
        if (dim_out)
            *dim_out = h->dim;
        if (nbuckets_out)
            *nbuckets_out = h->n_buckets;
        if (min_n_out)
            *min_n_out = h->min_n;
        if (max_n_out)
            *max_n_out = h->max_n;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return ok;
}

int art_ngrams_embed_word(art_db *db, const char *word, size_t wlen, float *out, size_t dim)
{
    if (!db || !word || wlen == 0 || !out || dim == 0)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const uint16_t *vbase = NULL;
    uint32_t mask = 0, min_n = 0, max_n = 0;
    size_t stride = 0;
    if (db->ngram_in_ram && db->ngram_ram_vecs && db->ngram_ram_dim == dim) {
        vbase = db->ngram_ram_vecs;
        mask = db->ngram_ram_buckets - 1u;
        stride = db->ngram_ram_stride;
        min_n = db->ngram_ram_min_n;
        max_n = db->ngram_ram_max_n;
    } else {
        const art_ngram_hdr *h = ngram_hdr_locked(db);
        if (!h || h->dim != dim) {
            if (need_lock)
                pthread_rwlock_unlock(&db->rwlock);
            return 0;
        }
        vbase = (const uint16_t *)((const uint8_t *)db->ngrams.ptr + h->vecs_off);
        mask = h->n_buckets - 1u;
        stride = h->stride_u16;
        min_n = h->min_n;
        max_n = h->max_n;
    }

    char buf[160];
    size_t clen = wlen > 156u ? 156u : wlen;
    buf[0] = '<';
    memcpy(buf + 1, word, clen);
    buf[clen + 1u] = '>';
    size_t blen = clen + 2u;

    memset(out, 0, dim * sizeof(float));
    float tmp_stack[512];
    float *tmp = (dim <= 512u) ? tmp_stack : malloc(dim * sizeof(float));
    if (!tmp) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }

    uint32_t total_ng = 0, active_hits = 0;

    for (uint32_t n = min_n; n <= max_n && n <= blen; ++n) {
        for (size_t i = 0; i + n <= blen; ++i) {
            total_ng++;
            uint32_t b = art_ngram_bucket(buf + i, n, mask);
            art_f16_to_f32_vec(vbase + (uint64_t)b * stride, tmp, dim);
            double rn2 = 0.0;
            for (size_t d = 0; d < dim; ++d)
                rn2 += (double)tmp[d] * (double)tmp[d];
            if (rn2 > 1e-8) {
                for (size_t d = 0; d < dim; ++d)
                    out[d] += tmp[d];
                active_hits++;
            }
        }
    }
    if (tmp != tmp_stack)
        free(tmp);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);

    /* Require genuine subword overlap (>=2 trained n-grams and >=25% coverage) so random
     * hash collisions on unrelated strings cannot fabricate bogus OOV vectors. */
    if (active_hits < 2u || active_hits * 4u < total_ng)
        return 0;
    float inv = 1.0f / (float)active_hits;
    double n2 = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        out[d] *= inv;
        n2 += (double)out[d] * (double)out[d];
    }
    return isfinite(n2) && n2 > 1e-12;
}

xksm_status art_ngrams_set_ram(art_db *db, int in_ram)
{
    if (!db)
        return XKSM_EINVAL;
    pthread_rwlock_wrlock(&db->rwlock);
    db->ngram_in_ram = in_ram ? 1 : 0;
    sync_ngram_ram_locked(db);
    pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

int art_ngrams_in_ram(const art_db *db)
{
    return db ? db->ngram_in_ram : 0;
}

size_t art_ngrams_ram_bytes(const art_db *db)
{
    return db ? (db->ngram_ram_bytes + db->mgram_ram_bytes) : 0u;
}

/* ---- zero-copy mmap F16 multi-order word n-grams (mgrams.f16: bi/tri/quad) -------------- */

static inline uint64_t splitmix64_step(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void art_mgram_hash_tokens(uint8_t order, const char *const *toks, const size_t *lens,
                           uint64_t *h1_out, uint64_t *h2_out)
{
    uint64_t h1 = 14695981039346656037ull ^ ((uint64_t)order * 0x9e3779b97f4a7c15ull);
    uint64_t h2 = 0x6a09e667f3bcc908ull ^ ((uint64_t)order * 0xbb67ae8584caa73bull);
    for (uint8_t k = 0; k < order; ++k) {
        const uint8_t *p = (const uint8_t *)toks[k];
        size_t n = lens[k];
        for (size_t i = 0; i < n; ++i) {
            uint8_t c = p[i];
            if (c >= 'A' && c <= 'Z')
                c = (uint8_t)(c + ('a' - 'A'));
            h1 ^= c;
            h1 *= 1099511628211ull;
            h2 = (h2 * 1315423911ull) ^ ((uint64_t)c + 0x9e3779b9ull + (h2 << 6) + (h2 >> 2));
        }
        h1 ^= 0x1fu;
        h1 *= 1099511628211ull;
        h2 = splitmix64_step(h2 ^ ((uint64_t)n << 8) ^ (uint64_t)k);
    }
    h1 = splitmix64_step(h1);
    h2 = splitmix64_step(h2 ^ 0xa54ff53a5f1d36f1ull);
    if (h1 == 0)
        h1 = 1ull;
    if (h2 == 0)
        h2 = 1ull;
    if (h1_out)
        *h1_out = h1;
    if (h2_out)
        *h2_out = h2;
}

static const art_mgram_hdr *mgram_hdr_locked(const art_db *db)
{
    if (!db || !db->mgrams.ptr || db->mgrams.map_len < sizeof(art_mgram_hdr))
        return NULL;
    const art_mgram_hdr *h = (const art_mgram_hdr *)db->mgrams.ptr;
    if (memcmp(h->magic, ART_MGRAM_MAGIC, 8) != 0 || h->version != 1u || h->dim == 0 ||
        h->stride_u16 < h->dim || h->hash_cap == 0 || (h->hash_cap & (h->hash_cap - 1u)) != 0)
        return NULL;
    uint64_t end_e = h->entries_off + h->n_entries * sizeof(art_mgram_item);
    uint64_t end_v = h->vecs_off + h->n_entries * (uint64_t)h->stride_u16 * sizeof(uint16_t);
    uint64_t end_h = h->hash_off + h->hash_cap * sizeof(uint32_t);
    if (end_e > db->mgrams.map_len || end_v > db->mgrams.map_len || end_h > db->mgrams.map_len)
        return NULL;
    return h;
}

xksm_status art_mgrams_write(art_db *db, uint32_t dim, const art_mgram_item *items, size_t n_items,
                             const float *vecs)
{
    if (!db || dim == 0 || (n_items > 0 && (!items || !vecs)))
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    uint32_t stride = stride_for_dim(dim);
    uint64_t hash_cap = 16ull;
    while (hash_cap < (uint64_t)n_items * 2ull + 8ull)
        hash_cap <<= 1;

    uint64_t entries_off = align_up_64(sizeof(art_mgram_hdr));
    uint64_t vecs_off = align_up_64(entries_off + (uint64_t)n_items * sizeof(art_mgram_item));
    uint64_t hash_off =
        align_up_64(vecs_off + (uint64_t)n_items * (uint64_t)stride * sizeof(uint16_t));
    uint64_t total_sz = hash_off + hash_cap * sizeof(uint32_t);

    uint8_t *buf = calloc(1, (size_t)total_sz);
    if (!buf)
        return write_leave(db, auto_txn, XKSM_ENOMEM);

    art_mgram_hdr *hdr = (art_mgram_hdr *)buf;
    memcpy(hdr->magic, ART_MGRAM_MAGIC, 8);
    hdr->version = 1u;
    hdr->dim = dim;
    hdr->stride_u16 = stride;
    hdr->n_entries = (uint64_t)n_items;
    hdr->hash_cap = hash_cap;
    hdr->entries_off = entries_off;
    hdr->vecs_off = vecs_off;
    hdr->hash_off = hash_off;

    art_mgram_item *ep = (art_mgram_item *)(buf + entries_off);
    uint16_t *vp = (uint16_t *)(buf + vecs_off);
    uint32_t *hp = (uint32_t *)(buf + hash_off);
    uint64_t mask = hash_cap - 1ull;

    for (size_t i = 0; i < n_items; ++i) {
        ep[i] = items[i];
        if (items[i].order == 2u) {
            hdr->bigram_count++;
            hdr->bigram_tokens += items[i].count;
        } else if (items[i].order == 3u) {
            hdr->trigram_count++;
            hdr->trigram_tokens += items[i].count;
        } else if (items[i].order == 4u) {
            hdr->quadgram_count++;
            hdr->quadgram_tokens += items[i].count;
        }
        art_f32_to_f16_vec(vecs + i * dim, vp + (uint64_t)i * (uint64_t)stride, dim, 0);
        uint64_t slot = items[i].key_hash & mask;
        while (hp[slot] != 0u)
            slot = (slot + 1ull) & mask;
        hp[slot] = (uint32_t)(i + 1u);
    }

    char p[4200];
    int ok = file_path(db, "mgrams.f16", p, sizeof p) &&
             art__write_file_atomic(p, buf, (size_t)total_sz);
    free(buf);
    if (!ok)
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "cannot write mgrams.f16"));

    reload_optional_mmap(db, &db->mgrams, "mgrams.f16");
    sync_ngram_ram_locked(db);
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

int art_mgrams_has(art_db *db, uint32_t *dim_out, uint64_t *bi_out, uint64_t *tri_out,
                   uint64_t *quad_out)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_mgram_hdr *h = mgram_hdr_locked(db);
    int ok = h != NULL && h->n_entries > 0;
    if (ok) {
        if (dim_out)
            *dim_out = h->dim;
        if (bi_out)
            *bi_out = h->bigram_count;
        if (tri_out)
            *tri_out = h->trigram_count;
        if (quad_out)
            *quad_out = h->quadgram_count;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return ok;
}

int art_mgrams_lookup(art_db *db, uint8_t order, const char *const *toks, const size_t *lens,
                      uint32_t *count_out, float *vec_out, size_t dim)
{
    if (!db || order < 2u || order > 4u || !toks || !lens)
        return 0;
    uint64_t h1 = 0, h2 = 0;
    art_mgram_hash_tokens(order, toks, lens, &h1, &h2);
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    const art_mgram_hdr *h = mgram_hdr_locked(db);
    if (!h || h->n_entries == 0 || (vec_out && dim != h->dim)) {
        if (need_lock)
            pthread_rwlock_unlock(&db->rwlock);
        return 0;
    }
    const uint8_t *base = (const uint8_t *)db->mgrams.ptr;
    const art_mgram_item *ep = (const art_mgram_item *)(base + h->entries_off);
    const uint32_t *hp = (const uint32_t *)(base + h->hash_off);
    const uint16_t *vp = (db->ngram_in_ram && db->mgram_ram_vecs &&
                          db->mgram_ram_bytes >= h->n_entries * h->stride_u16 * sizeof(uint16_t))
                             ? db->mgram_ram_vecs
                             : (const uint16_t *)(base + h->vecs_off);
    uint64_t mask = h->hash_cap - 1ull;
    uint64_t slot = h1 & mask;
    int found = 0;
    for (;;) {
        uint32_t idx1 = hp[slot];
        if (idx1 == 0u)
            break;
        uint32_t idx = idx1 - 1u;
        if (idx < h->n_entries && ep[idx].order == order && ep[idx].key_hash == h1 &&
            ep[idx].key_sig == h2) {
            if (count_out)
                *count_out = ep[idx].count;
            if (vec_out)
                art_f16_to_f32_vec(vp + (uint64_t)idx * (uint64_t)h->stride_u16, vec_out, dim);
            found = 1;
            break;
        }
        slot = (slot + 1ull) & mask;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return found;
}

size_t art_set_l3_budget(art_db *db, size_t bytes)
{
    if (!db)
        return XKSM_L3_BYTES_DEFAULT;
    size_t lo = (size_t)XKSM_L3_MB_MIN << 20;
    size_t hi = (size_t)XKSM_L3_MB_MAX << 20;
    if (bytes < lo)
        bytes = lo;
    if (bytes > hi)
        bytes = hi;
    pthread_rwlock_wrlock(&db->rwlock);
    db->l3_budget_bytes = (uint64_t)bytes;
    /* Advise kernel to keep only the <=8 MiB hot tail of vectors.q4 resident */
    if (db->n_models > 0 && db->models[0].q4.ptr && db->sb.mem_slot_count > 0) {
        uint64_t n = db->sb.mem_slot_count;
        uint64_t hot_slots = db->l3_budget_bytes / 68ull;
        uint64_t hot_start = (n > hot_slots) ? (n - hot_slots) : 0ull;
        uint64_t hot_off = (hot_start * 64ull) & ~4095ull;
        uint64_t end_off = n * 64ull;
        if (end_off > db->models[0].q4.map_len)
            end_off = db->models[0].q4.map_len;
        if (hot_off > 0 && hot_off <= end_off)
            (void)posix_madvise(db->models[0].q4.ptr, (size_t)hot_off, POSIX_MADV_SEQUENTIAL);
        if (end_off > hot_off)
            (void)posix_madvise((uint8_t *)db->models[0].q4.ptr + hot_off,
                                (size_t)(end_off - hot_off), POSIX_MADV_WILLNEED);
    }
    pthread_rwlock_unlock(&db->rwlock);
    return bytes;
}

size_t art_get_l3_budget(const art_db *db)
{
    return db && db->l3_budget_bytes ? (size_t)db->l3_budget_bytes : XKSM_L3_BYTES_DEFAULT;
}

/* ---- Lock-free cross-process telemetry & hook injection ring (telemetry.bin) ------------ */

static art_telem_shm *telem_shm(art_db *db)
{
    if (!db || !db->telem.ptr || db->telem.map_len < sizeof(art_telem_shm))
        return NULL;
    art_telem_shm *shm = (art_telem_shm *)db->telem.ptr;
    if (memcmp(shm->hdr.magic, ART_TELEM_MAGIC, 8) != 0 ||
        (shm->hdr.version != 1u && shm->hdr.version != 2u && shm->hdr.version != 3u &&
         shm->hdr.version != 4u) ||
        shm->hdr.ring_cap != XKSM_HOOK_RING_CAP)
        return NULL;
    return shm;
}

void art_telem_record_embed(art_db *db, uint64_t word_hits, uint64_t oov_hits,
                            uint64_t bigram_hits, uint64_t tokens, uint64_t embed_us)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    atomic_fetch_add_explicit(&shm->hdr.ngram_embed_calls, 1ull, memory_order_relaxed);
    if (word_hits)
        atomic_fetch_add_explicit(&shm->hdr.ngram_word_hits, word_hits, memory_order_relaxed);
    if (oov_hits)
        atomic_fetch_add_explicit(&shm->hdr.ngram_oov_hits, oov_hits, memory_order_relaxed);
    if (bigram_hits)
        atomic_fetch_add_explicit(&shm->hdr.ngram_bigram_hits, bigram_hits, memory_order_relaxed);
    if (word_hits || oov_hits || bigram_hits)
        atomic_fetch_add_explicit(&shm->hdr.ngram_queries_enhanced, 1ull, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.last_embed_us, embed_us, memory_order_relaxed);
    if (tokens)
        atomic_fetch_add_explicit(&shm->hdr.tokens_embedded_total, tokens, memory_order_relaxed);
    if (embed_us)
        atomic_fetch_add_explicit(&shm->hdr.embed_us_total, embed_us, memory_order_relaxed);
}

void art_telem_record_scan(art_db *db, uint32_t scan_mode, uint64_t slots_scanned,
                           uint64_t rescores, uint64_t bytes_scanned, uint64_t scan_us)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    if (scan_mode == 1u)
        atomic_fetch_add_explicit(&shm->hdr.scans_q4, 1ull, memory_order_relaxed);
    else if (scan_mode == 2u)
        atomic_fetch_add_explicit(&shm->hdr.scans_bin, 1ull, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&shm->hdr.scans_f16, 1ull, memory_order_relaxed);
    if (rescores)
        atomic_fetch_add_explicit(&shm->hdr.q4_rescores, rescores, memory_order_relaxed);
    if (slots_scanned) {
        atomic_fetch_add_explicit(&shm->hdr.vec_slots_scanned_total, slots_scanned,
                                  memory_order_relaxed);
        atomic_store_explicit(&shm->hdr.last_scan_slots, slots_scanned, memory_order_relaxed);
    }
    if (bytes_scanned)
        atomic_fetch_add_explicit(&shm->hdr.bytes_read_total, bytes_scanned, memory_order_relaxed);
    if (scan_us)
        atomic_fetch_add_explicit(&shm->hdr.vec_scan_us_total, scan_us, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.last_scan_us, scan_us, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.last_scan_mode, scan_mode, memory_order_relaxed);
    uint32_t pos = atomic_fetch_add_explicit(&shm->hdr.scan_hist_pos, 1u, memory_order_relaxed) &
                   (XKSM_TELEMETRY_HIST - 1u);
    uint32_t v = scan_us > UINT32_MAX ? UINT32_MAX : (uint32_t)scan_us;
    atomic_store_explicit(&shm->hdr.recent_scan_us[pos], v, memory_order_relaxed);
}

void art_telem_record_io(art_db *db, uint64_t bytes_read, uint64_t bytes_written)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    if (bytes_read)
        atomic_fetch_add_explicit(&shm->hdr.bytes_read_total, bytes_read, memory_order_relaxed);
    if (bytes_written)
        atomic_fetch_add_explicit(&shm->hdr.bytes_written_total, bytes_written,
                                  memory_order_relaxed);
}

void art_telem_record_recall(art_db *db, uint64_t recall_us, uint64_t verbal_hits,
                             uint64_t code_hits, uint64_t mmr_drops, uint64_t gate_drops,
                             uint64_t chars_injected)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    atomic_fetch_add_explicit(&shm->hdr.recalls_total, 1ull, memory_order_relaxed);
    if (verbal_hits + code_hits > 0)
        atomic_fetch_add_explicit(&shm->hdr.recalls_injected, 1ull, memory_order_relaxed);
    if (verbal_hits)
        atomic_fetch_add_explicit(&shm->hdr.recall_hits_verbal, verbal_hits, memory_order_relaxed);
    if (code_hits)
        atomic_fetch_add_explicit(&shm->hdr.recall_hits_code, code_hits, memory_order_relaxed);
    if (mmr_drops)
        atomic_fetch_add_explicit(&shm->hdr.recall_mmr_drops, mmr_drops, memory_order_relaxed);
    if (gate_drops)
        atomic_fetch_add_explicit(&shm->hdr.recall_gate_drops, gate_drops, memory_order_relaxed);
    if (chars_injected)
        atomic_fetch_add_explicit(&shm->hdr.recall_chars_total, chars_injected,
                                  memory_order_relaxed);
    if (recall_us)
        atomic_fetch_add_explicit(&shm->hdr.recall_us_total, recall_us, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.last_recall_us, recall_us, memory_order_relaxed);
    uint32_t rpos = atomic_fetch_add_explicit(&shm->hdr.recall_hist_pos, 1u, memory_order_relaxed) &
                    (XKSM_TELEMETRY_HIST - 1u);
    uint32_t v = recall_us > UINT32_MAX ? UINT32_MAX : (uint32_t)recall_us;
    atomic_store_explicit(&shm->hdr.recent_recall_us[rpos], v, memory_order_relaxed);
}

void art_telem_record_pteca(art_db *db, uint64_t tok_ingested, uint64_t tok_generated,
                            uint64_t embeds_injected, uint64_t embeds_recalled,
                            uint64_t bi_hits, uint64_t tri_hits, uint64_t quad_hits,
                            uint64_t infini_hits, uint64_t infini_queries,
                            uint64_t infini_max_len)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (tok_ingested)
        atomic_fetch_add_explicit(&shm->hdr.pteca_tokens_ingested, tok_ingested,
                                  memory_order_relaxed);
    if (tok_generated)
        atomic_fetch_add_explicit(&shm->hdr.pteca_tokens_generated, tok_generated,
                                  memory_order_relaxed);
    if (embeds_injected)
        atomic_fetch_add_explicit(&shm->hdr.pteca_per_tok_embeds_injected, embeds_injected,
                                  memory_order_relaxed);
    if (embeds_recalled)
        atomic_fetch_add_explicit(&shm->hdr.pteca_per_tok_embeds_recalled, embeds_recalled,
                                  memory_order_relaxed);
    if (bi_hits)
        atomic_fetch_add_explicit(&shm->hdr.pteca_bi_hits, bi_hits, memory_order_relaxed);
    if (tri_hits)
        atomic_fetch_add_explicit(&shm->hdr.pteca_tri_hits, tri_hits, memory_order_relaxed);
    if (quad_hits)
        atomic_fetch_add_explicit(&shm->hdr.pteca_quad_hits, quad_hits, memory_order_relaxed);
    if (infini_hits)
        atomic_fetch_add_explicit(&shm->hdr.pteca_infini_hits, infini_hits, memory_order_relaxed);
    if (infini_queries)
        atomic_fetch_add_explicit(&shm->hdr.infini_queries_total, infini_queries,
                                  memory_order_relaxed);
    if (infini_max_len) {
        uint64_t cur = atomic_load_explicit(&shm->hdr.infini_max_match_len, memory_order_relaxed);
        while (infini_max_len > cur &&
               !atomic_compare_exchange_weak_explicit(&shm->hdr.infini_max_match_len, &cur,
                                                      infini_max_len, memory_order_relaxed,
                                                      memory_order_relaxed)) {
        }
    }
}

void art_telem_record_kv_cache(art_db *db, uint64_t prefix_preserved, uint64_t delta_skips)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (prefix_preserved)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_prefix_preserved, prefix_preserved,
                                  memory_order_relaxed);
    if (delta_skips)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_delta_skips, delta_skips,
                                  memory_order_relaxed);
}

/* Last tail-tier build (docs, tokens, microseconds) and the number of builds */
void art_telem_record_infini_tail(art_db *db, uint64_t docs, uint64_t tokens, uint64_t build_us)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    atomic_store_explicit(&shm->hdr.infini_tail_docs, docs, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.infini_tail_tokens, tokens, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.infini_tail_build_us, build_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&shm->hdr.infini_tail_builds, 1ull, memory_order_relaxed);
}

void art_telem_add_infini_tail_hits(art_db *db, uint64_t hits)
{
    if (!db || db->read_only || !hits)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    atomic_fetch_add_explicit(&shm->hdr.infini_tail_hits, hits, memory_order_relaxed);
}

void art_telem_record_kv_ledger(art_db *db, uint64_t prefix_ok, uint64_t prefix_breaks,
                                uint64_t reused, uint64_t fresh, uint64_t bytes)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (prefix_ok)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_prefix_preserved, prefix_ok,
                                  memory_order_relaxed);
    if (prefix_breaks)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_prefix_breaks, prefix_breaks,
                                  memory_order_relaxed);
    if (reused)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_ledger_reused, reused, memory_order_relaxed);
    if (fresh)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_ledger_new, fresh, memory_order_relaxed);
    if (bytes)
        atomic_fetch_add_explicit(&shm->hdr.pteca_kv_ledger_bytes, bytes, memory_order_relaxed);
}

void art_telem_record_opt_compress(art_db *db, uint64_t orig_tokens, uint64_t kept_tokens,
                                   uint64_t protected_tokens)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    atomic_fetch_add_explicit(&shm->hdr.opt_compress_calls, 1ull, memory_order_relaxed);
    if (orig_tokens)
        atomic_fetch_add_explicit(&shm->hdr.opt_compress_orig_tokens, orig_tokens,
                                  memory_order_relaxed);
    if (kept_tokens)
        atomic_fetch_add_explicit(&shm->hdr.opt_compress_kept_tokens, kept_tokens,
                                  memory_order_relaxed);
    if (protected_tokens)
        atomic_fetch_add_explicit(&shm->hdr.opt_compress_protected_tokens, protected_tokens,
                                  memory_order_relaxed);
}

void art_telem_record_opt_obs(art_db *db, uint64_t orig_bytes, uint64_t condensed_bytes)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    atomic_fetch_add_explicit(&shm->hdr.opt_obs_calls, 1ull, memory_order_relaxed);
    if (orig_bytes)
        atomic_fetch_add_explicit(&shm->hdr.opt_obs_orig_bytes, orig_bytes, memory_order_relaxed);
    if (condensed_bytes)
        atomic_fetch_add_explicit(&shm->hdr.opt_obs_condensed_bytes, condensed_bytes,
                                  memory_order_relaxed);
}

void art_telem_record_opt_prefetch(art_db *db, uint64_t staged, uint64_t promoted,
                                   uint64_t discarded)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (staged)
        atomic_fetch_add_explicit(&shm->hdr.opt_prefetch_staged, staged, memory_order_relaxed);
    if (promoted)
        atomic_fetch_add_explicit(&shm->hdr.opt_prefetch_promoted, promoted, memory_order_relaxed);
    if (discarded)
        atomic_fetch_add_explicit(&shm->hdr.opt_prefetch_discarded, discarded,
                                  memory_order_relaxed);
}

void art_telem_record_opt_budget(art_db *db, uint32_t tier, uint64_t reuse_hit)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (tier == 0u)
        atomic_fetch_add_explicit(&shm->hdr.opt_budget_low, 1ull, memory_order_relaxed);
    else if (tier == 1u)
        atomic_fetch_add_explicit(&shm->hdr.opt_budget_med, 1ull, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&shm->hdr.opt_budget_high, 1ull, memory_order_relaxed);
    if (reuse_hit)
        atomic_fetch_add_explicit(&shm->hdr.opt_budget_reuse_hits, reuse_hit, memory_order_relaxed);
}

void art_telem_record_opt_recurrence(art_db *db, uint32_t verdict, uint64_t longest_repeat,
                                     uint64_t tool_loops, uint64_t disproven_hits)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 3u)
        return;
    if (verdict == 0u)
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_continue, 1ull, memory_order_relaxed);
    else if (verdict == 1u)
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_warn, 1ull, memory_order_relaxed);
    else if (verdict == 2u)
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_reassess, 1ull, memory_order_relaxed);
    else
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_intervene, 1ull, memory_order_relaxed);
    uint64_t cur = atomic_load_explicit(&shm->hdr.opt_rec_longest_repeat, memory_order_relaxed);
    while (longest_repeat > cur &&
           !atomic_compare_exchange_weak_explicit(&shm->hdr.opt_rec_longest_repeat, &cur,
                                                  longest_repeat, memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
    if (tool_loops)
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_tool_loops, tool_loops, memory_order_relaxed);
    if (disproven_hits)
        atomic_fetch_add_explicit(&shm->hdr.opt_rec_disproven_hits, disproven_hits,
                                  memory_order_relaxed);
}

void art_telem_update_md_sync(art_db *db, uint64_t md_files, uint64_t md_bytes,
                              uint64_t md_synced, uint64_t md_dirty, int64_t sync_us)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    atomic_store_explicit(&shm->hdr.md_files_total, md_files, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.md_bytes_total, md_bytes, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.md_synced_total, md_synced, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.md_dirty_count, md_dirty, memory_order_relaxed);
    if (sync_us > 0)
        atomic_store_explicit(&shm->hdr.md_last_sync_us, sync_us, memory_order_relaxed);
}

void art_telem_update_build(art_db *db, uint32_t state, uint32_t phase, uint32_t trigger,
                            uint64_t done, uint64_t total, int64_t started_us,
                            uint64_t last_ms, uint64_t rate_ops_s, uint64_t rate_kib_s)
{
    if (!db || db->read_only)
        return;
    art_telem_shm *shm = telem_shm(db);
    if (!shm)
        return;
    atomic_store_explicit(&shm->hdr.build_phase, phase, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_trigger, trigger, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_done, done, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_total, total, memory_order_relaxed);
    if (started_us > 0)
        atomic_store_explicit(&shm->hdr.build_started_us, started_us, memory_order_relaxed);
    if (last_ms > 0)
        atomic_store_explicit(&shm->hdr.build_last_ms, last_ms, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_rate_ops_s, rate_ops_s, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_rate_kib_s, rate_kib_s, memory_order_relaxed);
    atomic_store_explicit(&shm->hdr.build_state, state, memory_order_release);
}

xksm_status art_telem_record_hook(art_db *db, const xksm_hook_event *ev)
{
    if (!db || !ev)
        return XKSM_EINVAL;
    if (db->read_only)
        return XKSM_OK;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 4u)
        return XKSM_OK;
    uint64_t seq = atomic_fetch_add_explicit(&shm->hdr.hook_seq, 1ull, memory_order_acq_rel) + 1ull;
    uint32_t idx = (uint32_t)((seq - 1ull) % XKSM_HOOK_RING_CAP);
    xksm_hook_event rec = *ev;
    rec.seq = seq;
    rec.harness[sizeof rec.harness - 1] = 0;
    rec.event[sizeof rec.event - 1] = 0;
    rec.session[sizeof rec.session - 1] = 0;
    rec.query[sizeof rec.query - 1] = 0;
    rec.payload[sizeof rec.payload - 1] = 0;
    if (rec.payload_len >= sizeof rec.payload)
        rec.payload_len = (uint32_t)(sizeof rec.payload - 1u);
    shm->ring[idx] = rec;
    uint32_t hpos = atomic_fetch_add_explicit(&shm->hdr.hook_hist_pos, 1u, memory_order_relaxed) &
                    (XKSM_TELEMETRY_HIST - 1u);
    atomic_store_explicit(&shm->hdr.recent_hook_us[hpos], rec.latency_us, memory_order_relaxed);
    return XKSM_OK;
}

static int hook_ev_cmp_desc(const void *a, const void *b)
{
    const xksm_hook_event *x = (const xksm_hook_event *)a;
    const xksm_hook_event *y = (const xksm_hook_event *)b;
    if (x->seq != y->seq)
        return x->seq < y->seq ? 1 : -1;
    return 0;
}

xksm_status art_telem_read_hooks(art_db *db, xksm_hook_event *out, size_t cap, size_t *count_out)
{
    if (!db || !count_out)
        return XKSM_EINVAL;
    *count_out = 0;
    art_telem_shm *shm = telem_shm(db);
    if (!shm || shm->hdr.version < 4u)
        return XKSM_OK;
    xksm_hook_event tmp[XKSM_HOOK_RING_CAP];
    size_t n = 0;
    for (uint32_t i = 0; i < XKSM_HOOK_RING_CAP; ++i) {
        xksm_hook_event r = shm->ring[i];
        if (r.seq > 0) {
            r.harness[sizeof r.harness - 1] = 0;
            r.event[sizeof r.event - 1] = 0;
            r.session[sizeof r.session - 1] = 0;
            r.query[sizeof r.query - 1] = 0;
            r.payload[sizeof r.payload - 1] = 0;
            tmp[n++] = r;
        }
    }
    if (n > 1u)
        qsort(tmp, n, sizeof tmp[0], hook_ev_cmp_desc);
    if (out && cap > 0) {
        size_t cp = n < cap ? n : cap;
        memcpy(out, tmp, cp * sizeof tmp[0]);
        *count_out = cp;
    } else {
        *count_out = n;
    }
    return XKSM_OK;
}

void art_telem_snapshot(art_db *db, uint64_t ram_limit_bytes, uint64_t ram_cache_bytes,
                        xksm_telemetry *out)
{
    if (!db || !out)
        return;
    memset(out, 0, sizeof *out);
    art_engine_stats es;
    art_get_stats(db, &es);

    pthread_rwlock_rdlock(&db->rwlock);
    uint64_t l3_budget = db->l3_budget_bytes ? db->l3_budget_bytes : XKSM_L3_BYTES_DEFAULT;
    uint64_t n_slots = db->sb.mem_slot_count;
    uint64_t live_q4_bytes = 0, q4_file = 0, q4n_file = 0, bin_file = 0;
    int qready = 0;
    if (db->n_models > 0) {
        const art_model_slab *ms = &db->models[0];
        q4_file = ms->q4.file_len;
        q4n_file = ms->q4n.file_len;
        bin_file = ms->bin.file_len;
        qready = (ms->dim == 128u && ms->q4.ptr && ms->q4n.ptr && ms->bin.ptr &&
                  ms->q4.map_len >= n_slots * 64ull && ms->q4n.map_len >= n_slots * 4ull &&
                  ms->bin.map_len >= n_slots * 16ull);
        if (qready)
            live_q4_bytes = n_slots * 68ull;
    }
    uint64_t hot_bytes = live_q4_bytes <= l3_budget ? live_q4_bytes : l3_budget;
    uint64_t hot_slots = hot_bytes / 68ull;
    uint64_t cold_bytes = live_q4_bytes > l3_budget ? (live_q4_bytes - l3_budget) : 0ull;

    out->l3_budget_bytes = l3_budget;
    out->l3_hot_q4_bytes = hot_bytes;
    out->l3_hot_slots = hot_slots;
    out->cold_stream_q4_bytes = cold_bytes;
    out->ram_limit_bytes = ram_limit_bytes;
    out->ram_cache_bytes = ram_cache_bytes;
    out->ram_ngram_bytes = db->ngram_ram_bytes + db->mgram_ram_bytes;
    out->disk_total_bytes = es.total_disk_bytes;

    out->vec_f16_bytes = es.vec_slab_bytes;
    out->vec_q4_bytes = q4_file;
    out->vec_q4n_bytes = q4n_file;
    out->vec_bin_bytes = bin_file;
    out->quant_ready = (uint32_t)qready;

    /* Count unigrams vs word bigrams + exact token counts in vocab.f16 & lex.inv */
    out->db_tokens_total = db->sb.lex_total_tokens;
    out->vocab_bytes = es.vocab_bytes;
    const art_vocab_hdr *vh = vocab_hdr_locked(db);
    if (vh) {
        const uint8_t *base = (const uint8_t *)db->vocab.ptr;
        const char *warena = (const char *)(base + vh->words_off);
        const art_vocab_entry *ent = (const art_vocab_entry *)(base + vh->entries_off);
        uint64_t bg = 0, bg_toks = 0;
        for (uint64_t i = 0; i < vh->nwords; ++i) {
            if (memchr(warena + ent[i].word_off, '\x1f', ent[i].word_len) != NULL) {
                bg++;
                bg_toks += ent[i].count;
            }
        }
        out->vocab_bigrams = bg;
        out->vocab_unigrams = vh->nwords - bg;
        out->vocab_tokens_total = vh->total_count;
        out->bigram_tokens_total = bg_toks;
        if (out->db_tokens_total == 0)
            out->db_tokens_total = vh->total_count;
    }
    const art_ngram_hdr *nh = ngram_hdr_locked(db);
    if (nh) {
        out->ngram_buckets = nh->n_buckets;
        out->ngram_bytes = db->ngrams.file_len;
        out->ngram_trained_words = nh->trained_words;
        out->ngram_active_buckets = nh->active_buckets;
        out->ngram_tokens_total = nh->total_ngram_tokens;
    }
    out->ngram_base_bytes = (64ull << 20); /* 64 MiB base, dynamically growing 2x as memories grow */
    out->ngram_in_ram = (uint32_t)(db->ngram_in_ram && db->ngram_ram_vecs != NULL);
    out->ngram_precision_bits = 16u; /* ALWAYS IEEE-754 F16, never Q4 */
    const art_mgram_hdr *mh = mgram_hdr_locked(db);
    if (mh) {
        out->mgram_bigrams = mh->bigram_count;
        out->mgram_trigrams = mh->trigram_count;
        out->mgram_quadgrams = mh->quadgram_count;
        out->mgram_bytes = db->mgrams.file_len;
        out->trigram_tokens_total = mh->trigram_tokens;
        out->quadgram_tokens_total = mh->quadgram_tokens;
        if (mh->bigram_tokens > out->bigram_tokens_total)
            out->bigram_tokens_total = mh->bigram_tokens;
    }
    if (db->infini.ptr && db->infini.map_len >= sizeof(art_infini_hdr)) {
        const art_infini_hdr *ih = (const art_infini_hdr *)db->infini.ptr;
        if (memcmp(ih->magic, ART_INFINI_MAGIC, 8) == 0 && ih->version == 2u) {
            out->infini_tokens_indexed = ih->n_tokens;
            out->infini_docs_indexed = ih->n_docs;
            out->infini_bytes = db->infini.file_len;
        }
    }
    pthread_rwlock_unlock(&db->rwlock);

    out->hook_ring_cap = XKSM_HOOK_RING_CAP;
    art_telem_shm *shm = telem_shm(db);
    if (shm) {
        out->scans_f16 = atomic_load_explicit(&shm->hdr.scans_f16, memory_order_relaxed);
        out->scans_q4 = atomic_load_explicit(&shm->hdr.scans_q4, memory_order_relaxed);
        out->scans_bin = atomic_load_explicit(&shm->hdr.scans_bin, memory_order_relaxed);
        out->q4_rescores = atomic_load_explicit(&shm->hdr.q4_rescores, memory_order_relaxed);
        out->last_scan_us = atomic_load_explicit(&shm->hdr.last_scan_us, memory_order_relaxed);
        out->last_scan_mode = atomic_load_explicit(&shm->hdr.last_scan_mode, memory_order_relaxed);
        out->ngram_embed_calls = atomic_load_explicit(&shm->hdr.ngram_embed_calls, memory_order_relaxed);
        out->ngram_word_hits = atomic_load_explicit(&shm->hdr.ngram_word_hits, memory_order_relaxed);
        out->ngram_oov_hits = atomic_load_explicit(&shm->hdr.ngram_oov_hits, memory_order_relaxed);
        out->ngram_bigram_hits = atomic_load_explicit(&shm->hdr.ngram_bigram_hits, memory_order_relaxed);
        out->ngram_queries_enhanced =
            atomic_load_explicit(&shm->hdr.ngram_queries_enhanced, memory_order_relaxed);
        out->last_embed_us = atomic_load_explicit(&shm->hdr.last_embed_us, memory_order_relaxed);
        uint64_t hseq = atomic_load_explicit(&shm->hdr.hook_seq, memory_order_acquire);
        out->hook_inject_total = hseq;
        out->hook_ring_count =
            hseq < XKSM_HOOK_RING_CAP ? (uint32_t)hseq : (uint32_t)XKSM_HOOK_RING_CAP;
        uint32_t sp = atomic_load_explicit(&shm->hdr.scan_hist_pos, memory_order_relaxed);
        uint32_t hp = atomic_load_explicit(&shm->hdr.hook_hist_pos, memory_order_relaxed);
        uint32_t rp = atomic_load_explicit(&shm->hdr.recall_hist_pos, memory_order_relaxed);
        for (uint32_t i = 0; i < XKSM_TELEMETRY_HIST; ++i) {
            out->recent_scan_us[i] = atomic_load_explicit(
                &shm->hdr.recent_scan_us[(sp + i) & (XKSM_TELEMETRY_HIST - 1u)],
                memory_order_relaxed);
            out->recent_hook_us[i] = atomic_load_explicit(
                &shm->hdr.recent_hook_us[(hp + i) & (XKSM_TELEMETRY_HIST - 1u)],
                memory_order_relaxed);
            out->recent_recall_us[i] = atomic_load_explicit(
                &shm->hdr.recent_recall_us[(rp + i) & (XKSM_TELEMETRY_HIST - 1u)],
                memory_order_relaxed);
        }
        out->bytes_read_total =
            atomic_load_explicit(&shm->hdr.bytes_read_total, memory_order_relaxed);
        out->bytes_written_total =
            atomic_load_explicit(&shm->hdr.bytes_written_total, memory_order_relaxed);
        out->vec_slots_scanned_total =
            atomic_load_explicit(&shm->hdr.vec_slots_scanned_total, memory_order_relaxed);
        out->vec_scan_us_total =
            atomic_load_explicit(&shm->hdr.vec_scan_us_total, memory_order_relaxed);
        out->last_scan_slots =
            atomic_load_explicit(&shm->hdr.last_scan_slots, memory_order_relaxed);
        out->tokens_embedded_total =
            atomic_load_explicit(&shm->hdr.tokens_embedded_total, memory_order_relaxed);
        out->embed_us_total = atomic_load_explicit(&shm->hdr.embed_us_total, memory_order_relaxed);
        out->recalls_total = atomic_load_explicit(&shm->hdr.recalls_total, memory_order_relaxed);
        out->recalls_injected =
            atomic_load_explicit(&shm->hdr.recalls_injected, memory_order_relaxed);
        out->recall_hits_verbal =
            atomic_load_explicit(&shm->hdr.recall_hits_verbal, memory_order_relaxed);
        out->recall_hits_code =
            atomic_load_explicit(&shm->hdr.recall_hits_code, memory_order_relaxed);
        out->recall_mmr_drops =
            atomic_load_explicit(&shm->hdr.recall_mmr_drops, memory_order_relaxed);
        out->recall_gate_drops =
            atomic_load_explicit(&shm->hdr.recall_gate_drops, memory_order_relaxed);
        out->recall_chars_total =
            atomic_load_explicit(&shm->hdr.recall_chars_total, memory_order_relaxed);
        out->recall_us_total = atomic_load_explicit(&shm->hdr.recall_us_total, memory_order_relaxed);
        out->last_recall_us = atomic_load_explicit(&shm->hdr.last_recall_us, memory_order_relaxed);
        out->md_files_total = atomic_load_explicit(&shm->hdr.md_files_total, memory_order_relaxed);
        out->md_bytes_total = atomic_load_explicit(&shm->hdr.md_bytes_total, memory_order_relaxed);
        out->md_synced_total = atomic_load_explicit(&shm->hdr.md_synced_total, memory_order_relaxed);
        out->md_dirty_count = atomic_load_explicit(&shm->hdr.md_dirty_count, memory_order_relaxed);
        out->md_last_sync_us = atomic_load_explicit(&shm->hdr.md_last_sync_us, memory_order_relaxed);
        out->build_state = atomic_load_explicit(&shm->hdr.build_state, memory_order_acquire);
        out->build_phase = atomic_load_explicit(&shm->hdr.build_phase, memory_order_relaxed);
        out->build_trigger = atomic_load_explicit(&shm->hdr.build_trigger, memory_order_relaxed);
        out->build_done = atomic_load_explicit(&shm->hdr.build_done, memory_order_relaxed);
        out->build_total = atomic_load_explicit(&shm->hdr.build_total, memory_order_relaxed);
        out->build_started_us =
            atomic_load_explicit(&shm->hdr.build_started_us, memory_order_relaxed);
        out->build_last_ms = atomic_load_explicit(&shm->hdr.build_last_ms, memory_order_relaxed);
        out->build_rate_ops_s =
            atomic_load_explicit(&shm->hdr.build_rate_ops_s, memory_order_relaxed);
        out->build_rate_kib_s =
            atomic_load_explicit(&shm->hdr.build_rate_kib_s, memory_order_relaxed);
        if (shm->hdr.version >= 3u) {
            out->pteca_tokens_ingested =
                atomic_load_explicit(&shm->hdr.pteca_tokens_ingested, memory_order_relaxed);
            out->pteca_tokens_generated =
                atomic_load_explicit(&shm->hdr.pteca_tokens_generated, memory_order_relaxed);
            out->pteca_per_tok_embeds_injected = atomic_load_explicit(
                &shm->hdr.pteca_per_tok_embeds_injected, memory_order_relaxed);
            out->pteca_per_tok_embeds_recalled = atomic_load_explicit(
                &shm->hdr.pteca_per_tok_embeds_recalled, memory_order_relaxed);
            out->pteca_bi_hits =
                atomic_load_explicit(&shm->hdr.pteca_bi_hits, memory_order_relaxed);
            out->pteca_tri_hits =
                atomic_load_explicit(&shm->hdr.pteca_tri_hits, memory_order_relaxed);
            out->pteca_quad_hits =
                atomic_load_explicit(&shm->hdr.pteca_quad_hits, memory_order_relaxed);
            out->pteca_infini_hits =
                atomic_load_explicit(&shm->hdr.pteca_infini_hits, memory_order_relaxed);
            out->infini_queries_total =
                atomic_load_explicit(&shm->hdr.infini_queries_total, memory_order_relaxed);
            out->infini_max_match_len =
                atomic_load_explicit(&shm->hdr.infini_max_match_len, memory_order_relaxed);
            out->pteca_kv_prefix_preserved =
                atomic_load_explicit(&shm->hdr.pteca_kv_prefix_preserved, memory_order_relaxed);
            out->pteca_kv_delta_skips =
                atomic_load_explicit(&shm->hdr.pteca_kv_delta_skips, memory_order_relaxed);
            out->infini_tail_docs =
                atomic_load_explicit(&shm->hdr.infini_tail_docs, memory_order_relaxed);
            out->infini_tail_tokens =
                atomic_load_explicit(&shm->hdr.infini_tail_tokens, memory_order_relaxed);
            out->infini_tail_builds =
                atomic_load_explicit(&shm->hdr.infini_tail_builds, memory_order_relaxed);
            out->infini_tail_build_us =
                atomic_load_explicit(&shm->hdr.infini_tail_build_us, memory_order_relaxed);
            out->infini_tail_hits =
                atomic_load_explicit(&shm->hdr.infini_tail_hits, memory_order_relaxed);
            out->pteca_kv_prefix_breaks =
                atomic_load_explicit(&shm->hdr.pteca_kv_prefix_breaks, memory_order_relaxed);
            out->pteca_kv_ledger_reused =
                atomic_load_explicit(&shm->hdr.pteca_kv_ledger_reused, memory_order_relaxed);
            out->pteca_kv_ledger_new =
                atomic_load_explicit(&shm->hdr.pteca_kv_ledger_new, memory_order_relaxed);
            out->pteca_kv_ledger_bytes =
                atomic_load_explicit(&shm->hdr.pteca_kv_ledger_bytes, memory_order_relaxed);
            out->opt_compress_calls =
                atomic_load_explicit(&shm->hdr.opt_compress_calls, memory_order_relaxed);
            out->opt_compress_orig_tokens =
                atomic_load_explicit(&shm->hdr.opt_compress_orig_tokens, memory_order_relaxed);
            out->opt_compress_kept_tokens =
                atomic_load_explicit(&shm->hdr.opt_compress_kept_tokens, memory_order_relaxed);
            out->opt_compress_protected_tokens =
                atomic_load_explicit(&shm->hdr.opt_compress_protected_tokens, memory_order_relaxed);
            out->opt_obs_calls =
                atomic_load_explicit(&shm->hdr.opt_obs_calls, memory_order_relaxed);
            out->opt_obs_orig_bytes =
                atomic_load_explicit(&shm->hdr.opt_obs_orig_bytes, memory_order_relaxed);
            out->opt_obs_condensed_bytes =
                atomic_load_explicit(&shm->hdr.opt_obs_condensed_bytes, memory_order_relaxed);
            out->opt_prefetch_staged =
                atomic_load_explicit(&shm->hdr.opt_prefetch_staged, memory_order_relaxed);
            out->opt_prefetch_promoted =
                atomic_load_explicit(&shm->hdr.opt_prefetch_promoted, memory_order_relaxed);
            out->opt_prefetch_discarded =
                atomic_load_explicit(&shm->hdr.opt_prefetch_discarded, memory_order_relaxed);
            out->opt_budget_low =
                atomic_load_explicit(&shm->hdr.opt_budget_low, memory_order_relaxed);
            out->opt_budget_med =
                atomic_load_explicit(&shm->hdr.opt_budget_med, memory_order_relaxed);
            out->opt_budget_high =
                atomic_load_explicit(&shm->hdr.opt_budget_high, memory_order_relaxed);
            out->opt_budget_reuse_hits =
                atomic_load_explicit(&shm->hdr.opt_budget_reuse_hits, memory_order_relaxed);
            out->opt_rec_continue =
                atomic_load_explicit(&shm->hdr.opt_rec_continue, memory_order_relaxed);
            out->opt_rec_warn =
                atomic_load_explicit(&shm->hdr.opt_rec_warn, memory_order_relaxed);
            out->opt_rec_reassess =
                atomic_load_explicit(&shm->hdr.opt_rec_reassess, memory_order_relaxed);
            out->opt_rec_intervene =
                atomic_load_explicit(&shm->hdr.opt_rec_intervene, memory_order_relaxed);
            out->opt_rec_longest_repeat =
                atomic_load_explicit(&shm->hdr.opt_rec_longest_repeat, memory_order_relaxed);
            out->opt_rec_tool_loops =
                atomic_load_explicit(&shm->hdr.opt_rec_tool_loops, memory_order_relaxed);
            out->opt_rec_disproven_hits =
                atomic_load_explicit(&shm->hdr.opt_rec_disproven_hits, memory_order_relaxed);
        }
    }
}

/* ---- sessions --------------------------------------------------------------------------- */

static char *dup_str(const char *s)
{
    if (!s)
        return NULL;
    size_t l = strlen(s);
    char *d = malloc(l + 1);
    if (d)
        memcpy(d, s, l + 1);
    return d;
}

xksm_status art_session_put(art_db *db, const char *harness, const char *id, const char *cwd,
                            int64_t first_us, int64_t last_us, int64_t turns)
{
    if (!db || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    for (size_t i = 0; i < db->n_sess; ++i) {
        if (!strcmp(db->sessions[i].harness, harness) && !strcmp(db->sessions[i].id, id)) {
            if (first_us < db->sessions[i].first_us)
                db->sessions[i].first_us = first_us;
            if (last_us > db->sessions[i].last_us)
                db->sessions[i].last_us = last_us;
            if (turns > db->sessions[i].turns)
                db->sessions[i].turns = turns;
            if (!db->sessions[i].cwd && cwd && *cwd)
                db->sessions[i].cwd = dup_str(cwd);
            db->sess_dirty = 1;
            db->txn_dirty = 1;
            return write_leave(db, auto_txn, XKSM_OK);
        }
    }
    if (db->n_sess == db->cap_sess) {
        size_t nc = db->cap_sess ? db->cap_sess * 2u : 32u;
        art_sess_entry *ns = realloc(db->sessions, nc * sizeof *ns);
        if (!ns)
            return write_leave(db, auto_txn, XKSM_ENOMEM);
        db->sessions = ns;
        db->cap_sess = nc;
    }
    char *hc = dup_str(harness);
    char *ic = dup_str(id);
    char *cc = (cwd && *cwd) ? dup_str(cwd) : NULL;
    if (!hc || !ic || (cwd && *cwd && !cc)) {
        free(hc);
        free(ic);
        free(cc);
        return write_leave(db, auto_txn, XKSM_ENOMEM);
    }
    db->sessions[db->n_sess++] = (art_sess_entry){hc, ic, cc, first_us, last_us, turns};
    db->sess_dirty = 1;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_session_touch(art_db *db, const char *harness, const char *id, const char *cwd,
                              int64_t event_us)
{
    if (!db || !harness || !*harness || !id || !*id)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;

    for (size_t i = 0; i < db->n_sess; ++i) {
        if (!strcmp(db->sessions[i].harness, harness) && !strcmp(db->sessions[i].id, id)) {
            if (event_us < db->sessions[i].first_us)
                db->sessions[i].first_us = event_us;
            if (event_us > db->sessions[i].last_us)
                db->sessions[i].last_us = event_us;
            db->sessions[i].turns++;
            if (cwd && *cwd) {
                char *nc = dup_str(cwd);
                if (!nc)
                    return write_leave(db, auto_txn, XKSM_ENOMEM);
                free(db->sessions[i].cwd);
                db->sessions[i].cwd = nc;
            }
            db->sess_dirty = 1;
            db->txn_dirty = 1;
            return write_leave(db, auto_txn, XKSM_OK);
        }
    }
    if (db->n_sess == db->cap_sess) {
        size_t nc = db->cap_sess ? db->cap_sess * 2u : 32u;
        art_sess_entry *ns = realloc(db->sessions, nc * sizeof *ns);
        if (!ns)
            return write_leave(db, auto_txn, XKSM_ENOMEM);
        db->sessions = ns;
        db->cap_sess = nc;
    }
    char *hc = dup_str(harness);
    char *ic = dup_str(id);
    char *cc = (cwd && *cwd) ? dup_str(cwd) : NULL;
    if (!hc || !ic || (cwd && *cwd && !cc)) {
        free(hc);
        free(ic);
        free(cc);
        return write_leave(db, auto_txn, XKSM_ENOMEM);
    }
    db->sessions[db->n_sess++] = (art_sess_entry){hc, ic, cc, event_us, event_us, 1};
    db->sess_dirty = 1;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_session_get(art_db *db, const char *harness, const char *id, xksm_session_info *out)
{
    if (!db || !harness || !id || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    xksm_status rc = XKSM_ENOTFOUND;
    for (size_t i = 0; i < db->n_sess; ++i) {
        if (!strcmp(db->sessions[i].harness, harness) && !strcmp(db->sessions[i].id, id)) {
            out->harness = dup_str(db->sessions[i].harness);
            out->id = dup_str(db->sessions[i].id);
            out->cwd = db->sessions[i].cwd ? dup_str(db->sessions[i].cwd) : NULL;
            out->first_us = db->sessions[i].first_us;
            out->last_us = db->sessions[i].last_us;
            out->turns = db->sessions[i].turns;
            rc = (out->harness && out->id) ? XKSM_OK : XKSM_ENOMEM;
            break;
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

static int sess_cmp_desc(const void *a, const void *b)
{
    const xksm_session_info *x = a, *y = b;
    if (x->last_us != y->last_us)
        return (x->last_us < y->last_us) ? 1 : -1;
    int c = strcmp(x->harness, y->harness);
    return c ? c : strcmp(x->id, y->id);
}

xksm_status art_session_list(art_db *db, const char *harness, size_t limit, xksm_session_info **out,
                             size_t *count)
{
    if (!db || !out || !count)
        return XKSM_EINVAL;
    *out = NULL;
    *count = 0;
    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;
    pthread_rwlock_rdlock(&db->rwlock);
    size_t n = 0;
    for (size_t i = 0; i < db->n_sess; ++i)
        if (!harness || !strcmp(db->sessions[i].harness, harness))
            ++n;
    if (n == 0) {
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_OK;
    }
    xksm_session_info *v = calloc(n, sizeof *v);
    if (!v) {
        pthread_rwlock_unlock(&db->rwlock);
        return XKSM_ENOMEM;
    }
    size_t k = 0;
    for (size_t i = 0; i < db->n_sess; ++i) {
        if (harness && strcmp(db->sessions[i].harness, harness) != 0)
            continue;
        v[k].harness = dup_str(db->sessions[i].harness);
        v[k].id = dup_str(db->sessions[i].id);
        v[k].cwd = db->sessions[i].cwd ? dup_str(db->sessions[i].cwd) : NULL;
        v[k].first_us = db->sessions[i].first_us;
        v[k].last_us = db->sessions[i].last_us;
        v[k].turns = db->sessions[i].turns;
        if (!v[k].harness || !v[k].id) {
            xksm_session_list_free(v, k + 1);
            pthread_rwlock_unlock(&db->rwlock);
            return XKSM_ENOMEM;
        }
        ++k;
    }
    pthread_rwlock_unlock(&db->rwlock);
    if (k > 1)
        qsort(v, k, sizeof *v, sess_cmp_desc);
    if (limit > 0 && k > limit) {
        for (size_t i = limit; i < k; ++i) {
            free(v[i].harness);
            free(v[i].id);
            free(v[i].cwd);
        }
        k = limit;
    }
    *out = v;
    *count = k;
    return XKSM_OK;
}

xksm_status art_session_delete(art_db *db, const char *harness, const char *id)
{
    if (!db || !harness || !id)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    for (size_t i = 0; i < db->n_sess; ++i) {
        if (!strcmp(db->sessions[i].harness, harness) && !strcmp(db->sessions[i].id, id)) {
            free(db->sessions[i].harness);
            free(db->sessions[i].id);
            free(db->sessions[i].cwd);
            db->sessions[i] = db->sessions[--db->n_sess];
            db->sess_dirty = 1;
            db->txn_dirty = 1;
            break;
        }
    }
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_session_memories(art_db *db, const char *harness, const char *id, xksm_id **ids_out,
                                 size_t *count_out)
{
    if (!db || !harness || !id || !ids_out || !count_out)
        return XKSM_EINVAL;
    *ids_out = NULL;
    *count_out = 0;
    char prefix[1024];
    int pl = snprintf(prefix, sizeof prefix, "xksm-turn://%s/%s/", harness, id);
    if (pl < 0 || (size_t)pl >= sizeof prefix)
        return XKSM_EINVAL;
    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;
    pthread_rwlock_rdlock(&db->rwlock);
    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    const char *mp = (const char *)db->src_meta.ptr;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;

    /* Mark matching source slots in a bitset */
    uint8_t *sbits = db->sb.src_slot_count ? calloc((size_t)((db->sb.src_slot_count + 7ull) / 8ull), 1) : NULL;
    int any_s = 0;
    for (uint64_t s = 0; sbits && sr && mp && s < db->sb.src_slot_count; ++s) {
        if (sr[s].id == 0 || sr[s].uri_len < (uint32_t)pl ||
            (uint64_t)sr[s].uri_off + (uint64_t)pl > db->src_meta.map_len)
            continue;
        if (memcmp(mp + sr[s].uri_off, prefix, (size_t)pl) == 0) {
            sbits[s >> 3] |= (uint8_t)(1u << (s & 7u));
            any_s = 1;
        }
    }
    id_time_pair *arr = NULL;
    size_t n = 0, cap = 0;
    if (any_s && mh) {
        for (uint64_t m = 0; m < db->sb.mem_slot_count; ++m) {
            if (mh[m].id == 0 || mh[m].state != XKSM_STATE_ACTIVE || mh[m].source_id <= 0)
                continue;
            uint64_t ss = (uint64_t)(mh[m].source_id - 1);
            if (ss >= db->sb.src_slot_count || !(((unsigned)sbits[ss >> 3] >> (ss & 7u)) & 1u))
                continue;
            if (n == cap) {
                size_t nc = cap ? cap * 2u : 64u;
                id_time_pair *na = realloc(arr, nc * sizeof *na);
                if (!na) {
                    free(arr);
                    free(sbits);
                    pthread_rwlock_unlock(&db->rwlock);
                    return XKSM_ENOMEM;
                }
                arr = na;
                cap = nc;
            }
            int64_t eff = (mh[m].event_us != XKSM_TIME_NONE) ? mh[m].event_us : mh[m].created_us;
            arr[n++] = (id_time_pair){eff, mh[m].id};
        }
    }
    free(sbits);
    pthread_rwlock_unlock(&db->rwlock);
    if (n == 0) {
        free(arr);
        return XKSM_OK;
    }
    if (n > 1)
        qsort(arr, n, sizeof *arr, cmp_id_time_asc);
    xksm_id *res = malloc(n * sizeof *res);
    if (!res) {
        free(arr);
        return XKSM_ENOMEM;
    }
    for (size_t i = 0; i < n; ++i)
        res[i] = arr[i].id;
    free(arr);
    *ids_out = res;
    *count_out = n;
    return XKSM_OK;
}

xksm_status art_session_forget_ids(art_db *db, const char *harness, const char *id,
                                   xksm_id **mids_out, size_t *nm_out, xksm_id **sids_out,
                                   size_t *ns_out)
{
    if (!db || !harness || !id || !mids_out || !nm_out || !sids_out || !ns_out)
        return XKSM_EINVAL;
    *mids_out = NULL; *nm_out = 0;
    *sids_out = NULL; *ns_out = 0;
    char prefix[1024];
    int pl = snprintf(prefix, sizeof prefix, "xksm-turn://%s/%s/", harness, id);
    if (pl < 0 || (size_t)pl >= sizeof prefix)
        return XKSM_EINVAL;

    xksm_status rc = art_source_ids_with_prefix(db, prefix, 0, sids_out, ns_out);
    if (rc != XKSM_OK)
        return rc;
    if (*ns_out == 0)
        return XKSM_OK;

    int need_lock = !art__owns_txn(db);
    if (need_lock)
        pthread_rwlock_rdlock(&db->rwlock);
    uint8_t *sbits = db->sb.src_slot_count ? calloc((size_t)((db->sb.src_slot_count + 7ull) / 8ull), 1) : NULL;
    for (size_t i = 0; sbits && i < *ns_out; ++i) {
        uint64_t ss = (uint64_t)((*sids_out)[i] - 1);
        if (ss < db->sb.src_slot_count)
            sbits[ss >> 3] |= (uint8_t)(1u << (ss & 7u));
    }
    xksm_id *mids = NULL;
    size_t nm = 0, cap = 0;
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    for (uint64_t m = 0; sbits && mh && m < db->sb.mem_slot_count; ++m) {
        if (mh[m].id == 0 || mh[m].source_id <= 0)
            continue;
        uint64_t ss = (uint64_t)(mh[m].source_id - 1);
        if (ss < db->sb.src_slot_count && (((unsigned)sbits[ss >> 3] >> (ss & 7u)) & 1u)) {
            if (nm == cap) {
                size_t nc = cap ? cap * 2u : 256u;
                xksm_id *ni = realloc(mids, nc * sizeof *ni);
                if (!ni) {
                    free(mids);
                    free(sbits);
                    free(*sids_out);
                    *sids_out = NULL;
                    *ns_out = 0;
                    if (need_lock)
                        pthread_rwlock_unlock(&db->rwlock);
                    return XKSM_ENOMEM;
                }
                mids = ni;
                cap = nc;
            }
            mids[nm++] = mh[m].id;
        }
    }
    free(sbits);
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    *mids_out = mids;
    *nm_out = nm;
    return XKSM_OK;
}

/* ---- KV store --------------------------------------------------------------------------- */

xksm_status art_kv_put(art_db *db, const char *key, const void *val, size_t len)
{
    if (!db || !key || !*key || (len > 0 && !val))
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    size_t kl = strlen(key);
    for (size_t i = 0; i < db->n_kv; ++i) {
        if (db->kvs[i].key_len == kl && memcmp(db->kvs[i].key, key, kl) == 0) {
            uint8_t *nv = malloc(len ? len : 1u);
            if (!nv)
                return write_leave(db, auto_txn, XKSM_ENOMEM);
            if (len)
                memcpy(nv, val, len);
            free(db->kvs[i].val);
            db->kvs[i].val = nv;
            db->kvs[i].val_len = len;
            db->kv_dirty = 1;
            db->txn_dirty = 1;
            return write_leave(db, auto_txn, XKSM_OK);
        }
    }
    if (db->n_kv == db->cap_kv) {
        size_t nc = db->cap_kv ? db->cap_kv * 2u : 64u;
        art_kv_entry *nk = realloc(db->kvs, nc * sizeof *nk);
        if (!nk)
            return write_leave(db, auto_txn, XKSM_ENOMEM);
        db->kvs = nk;
        db->cap_kv = nc;
    }
    char *kc = malloc(kl + 1u);
    uint8_t *vc = malloc(len ? len : 1u);
    if (!kc || !vc) {
        free(kc);
        free(vc);
        return write_leave(db, auto_txn, XKSM_ENOMEM);
    }
    memcpy(kc, key, kl + 1u);
    if (len)
        memcpy(vc, val, len);
    db->kvs[db->n_kv++] = (art_kv_entry){kc, kl, vc, len};
    db->kv_dirty = 1;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

xksm_status art_kv_get(art_db *db, const char *key, void *val, size_t cap, size_t *len_out)
{
    if (!db || !key || !*key)
        return XKSM_EINVAL;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    size_t kl = strlen(key);
    xksm_status rc = XKSM_ENOTFOUND;
    for (size_t i = 0; i < db->n_kv; ++i) {
        if (db->kvs[i].key_len == kl && memcmp(db->kvs[i].key, key, kl) == 0) {
            if (len_out)
                *len_out = db->kvs[i].val_len;
            if (val && cap > 0 && db->kvs[i].val_len > 0) {
                size_t cp = db->kvs[i].val_len < cap ? db->kvs[i].val_len : cap;
                memcpy(val, db->kvs[i].val, cp);
            }
            rc = XKSM_OK;
            break;
        }
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return rc;
}

xksm_status art_kv_delete(art_db *db, const char *key)
{
    if (!db || !key || !*key)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    size_t kl = strlen(key);
    for (size_t i = 0; i < db->n_kv; ++i) {
        if (db->kvs[i].key_len == kl && memcmp(db->kvs[i].key, key, kl) == 0) {
            free(db->kvs[i].key);
            free(db->kvs[i].val);
            db->kvs[i] = db->kvs[--db->n_kv];
            db->kv_dirty = 1;
            db->txn_dirty = 1;
            break;
        }
    }
    return write_leave(db, auto_txn, XKSM_OK);
}

size_t art_kv_count(art_db *db)
{
    if (!db)
        return 0;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        (void)art_refresh(db);
        pthread_rwlock_rdlock(&db->rwlock);
    }
    size_t c = db->n_kv;
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return c;
}

xksm_status art_kv_iter_prefix(art_db *db, const char *prefix, art_kv_cb cb, void *ctx)
{
    if (!db || !cb)
        return XKSM_EINVAL;
    int need_lock = !art__owns_txn(db);
    if (need_lock) {
        xksm_status rc = art_refresh(db);
        if (rc != XKSM_OK)
            return rc;
        pthread_rwlock_rdlock(&db->rwlock);
    }
    size_t pl = prefix ? strlen(prefix) : 0u;
    for (size_t i = 0; i < db->n_kv; ++i) {
        if (pl > 0 && (db->kvs[i].key_len < pl || memcmp(db->kvs[i].key, prefix, pl) != 0))
            continue;
        if (!cb(db->kvs[i].key, db->kvs[i].val, db->kvs[i].val_len, ctx))
            break;
    }
    if (need_lock)
        pthread_rwlock_unlock(&db->rwlock);
    return XKSM_OK;
}

/* ---- append-only event log -------------------------------------------------------------- */

xksm_status art_event_append(art_db *db, int64_t memory_id, int64_t at_us, const char *action,
                             const char *detail)
{
    if (!db || !action)
        return XKSM_EINVAL;
    int auto_txn = 0;
    xksm_status rc = write_enter(db, &auto_txn);
    if (rc != XKSM_OK)
        return rc;
    uint32_t al = (uint32_t)strlen(action);
    uint32_t dl = detail ? (uint32_t)strlen(detail) : 0u;
    size_t rec_sz = sizeof(int64_t) * 2u + sizeof(uint32_t) * 2u + al + dl;
    uint8_t stack_buf[512];
    uint8_t *buf = rec_sz <= sizeof stack_buf ? stack_buf : malloc(rec_sz);
    if (!buf)
        return write_leave(db, auto_txn, XKSM_ENOMEM);
    size_t off = 0;
    memcpy(buf + off, &memory_id, sizeof memory_id); off += sizeof memory_id;
    memcpy(buf + off, &at_us, sizeof at_us); off += sizeof at_us;
    memcpy(buf + off, &al, sizeof al); off += sizeof al;
    memcpy(buf + off, &dl, sizeof dl); off += sizeof dl;
    if (al) { memcpy(buf + off, action, al); off += al; }
    if (dl) { memcpy(buf + off, detail, dl); off += dl; }

    struct stat st;
    uint64_t eoff = (fstat(db->events_fd, &st) == 0 && st.st_size > 0) ? (uint64_t)st.st_size : 0ull;
    int ok = art__pwrite_all(db->events_fd, buf, off, eoff);
    if (buf != stack_buf)
        free(buf);
    if (!ok)
        return write_leave(db, auto_txn, art__fail(db, XKSM_EIO, "event append failed"));
    db->sb.event_count++;
    db->txn_dirty = 1;
    return write_leave(db, auto_txn, XKSM_OK);
}

size_t art_event_count(art_db *db)
{
    if (!db)
        return 0;
    return (size_t)db->sb.event_count;
}

/* ---- cryptographic verification (SHA-256 + SHA3-512) ------------------------------------ */

static int hash_file_sha256(const char *path, uint8_t out[32])
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t buf[65536];
    xksm_sha256 c;
    xksm__sha256_init(&c);
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        xksm__sha256_update(&c, buf, n);
    int ok = !ferror(f);
    fclose(f);
    xksm__sha256_final(&c, out);
    return ok;
}

typedef struct mirror_ver_ctx {
    const art_db *db;
    const char *root;
    xksm_verify_report *r;
} mirror_ver_ctx;

static int mirror_verify_cb(const char *key, const void *val, size_t len, void *ctx)
{
    mirror_ver_ctx *mc = (mirror_ver_ctx *)ctx;
    int64_t sid = strtoll(key + 12, NULL, 10);
    if (sid <= 0)
        return 1;
    uint64_t slot = (uint64_t)(sid - 1);
    const art_source_rec *sr = (const art_source_rec *)mc->db->sources.ptr;
    if (!sr || slot >= mc->db->sb.src_slot_count || sr[slot].id != sid)
        return 1;
    char rel[4096];
    size_t cp = len < sizeof rel - 1 ? len : sizeof rel - 1;
    memcpy(rel, val, cp);
    rel[cp] = 0;

    mc->r->files++;
    char path[8192], tail[16];
    int pn = snprintf(path, sizeof path, "%s/%s", mc->root, rel);
    if (pn < 0 || (size_t)pn >= sizeof path) {
        if (!mc->r->file_missing++)
            mc->r->first_bad_file_source = mc->r->first_bad_file_source ? mc->r->first_bad_file_source : sid;
        return 1;
    }
    const uint8_t *s = sr[slot].sha256;
    snprintf(tail, sizeof tail, "_%02x%02x%02x%02x.md", s[0], s[1], s[2], s[3]);
    size_t rl = strlen(rel), tl = strlen(tail);
    int name_ok = rl >= tl && !strcmp(rel + rl - tl, tail);
    uint8_t h[32];
    if (!hash_file_sha256(path, h)) {
        if (!mc->r->file_missing++)
            mc->r->first_bad_file_source = mc->r->first_bad_file_source ? mc->r->first_bad_file_source : sid;
    } else if (!name_ok || memcmp(h, s, 32) != 0) {
        if (!mc->r->file_bad++)
            mc->r->first_bad_file_source = mc->r->first_bad_file_source ? mc->r->first_bad_file_source : sid;
    }
    return 1;
}

xksm_status art_verify(art_db *db, const char *mirror_root, xksm_verify_report *out)
{
    if (!db || !out)
        return XKSM_EINVAL;
    memset(out, 0, sizeof *out);
    double t0 = now_s();

    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;

    char rootbuf[4096] = {0};
    if (!mirror_root) {
        size_t n = 0;
        if (art_kv_get(db, "mirror:root", rootbuf, sizeof rootbuf - 1, &n) == XKSM_OK) {
            rootbuf[n < sizeof rootbuf ? n : sizeof rootbuf - 1] = 0;
            mirror_root = rootbuf;
        }
    }

    pthread_rwlock_rdlock(&db->rwlock);
    uint8_t h256[32], h3[64];
    const art_meta_hot *mh = (const art_meta_hot *)db->meta_hot.ptr;
    const art_mem_hashes *hh = (const art_mem_hashes *)db->hashes.ptr;
    const uint8_t *tp = (const uint8_t *)db->text.ptr;

    for (uint64_t s = 0; mh && hh && s < db->sb.mem_slot_count; ++s) {
        if (mh[s].id == 0)
            continue;
        out->memories++;
        if (mh[s].text_off + mh[s].text_len > db->sb.text_slab_len ||
            mh[s].text_off + mh[s].text_len > db->text.map_len) {
            if (!out->memory_bad++)
                out->first_bad_memory = mh[s].id;
            continue;
        }
        const void *txt = mh[s].text_len ? (tp + mh[s].text_off) : (const uint8_t *)"";
        xksm__sha256(txt, mh[s].text_len, h256);
        xksm__sha3_512(txt, mh[s].text_len, h3);
        if (memcmp(h256, hh[s].sha256, 32) != 0 || memcmp(h3, hh[s].sha3_512, 64) != 0) {
            if (!out->memory_bad++)
                out->first_bad_memory = mh[s].id;
        }
    }

    const art_source_rec *sr = (const art_source_rec *)db->sources.ptr;
    const uint8_t *bp = (const uint8_t *)db->src_body.ptr;
    for (uint64_t s = 0; sr && s < db->sb.src_slot_count; ++s) {
        if (sr[s].id == 0)
            continue;
        out->sources++;
        if (!(sr[s].flags & 1u) || sr[s].body_off == UINT64_MAX) {
            out->sources_without_body++;
            continue;
        }
        if (sr[s].body_off + sr[s].body_len > db->sb.src_body_slab_len ||
            (sr[s].body_len > 0 && sr[s].body_off + sr[s].body_len > db->src_body.map_len)) {
            if (!out->source_bad++)
                out->first_bad_source = sr[s].id;
            continue;
        }
        const void *b = sr[s].body_len ? (bp + sr[s].body_off) : (const uint8_t *)"";
        xksm__sha256(b, (size_t)sr[s].body_len, h256);
        if (memcmp(h256, sr[s].sha256, 32) != 0) {
            if (!out->source_bad++)
                out->first_bad_source = sr[s].id;
        }
    }

    if (mirror_root && *mirror_root) {
        mirror_ver_ctx mc = {db, mirror_root, out};
        for (size_t i = 0; i < db->n_kv; ++i) {
            if (db->kvs[i].key_len >= 12 && memcmp(db->kvs[i].key, "mirror:file:", 12) == 0)
                mirror_verify_cb(db->kvs[i].key, db->kvs[i].val, db->kvs[i].val_len, &mc);
        }
    }

    pthread_rwlock_unlock(&db->rwlock);
    out->seconds = now_s() - t0;
    return XKSM_OK;
}

/* ---- single-file .art archive backup, restore & idempotent merge ------------------------ */

int art_file_is_archive(const char *path)
{
    if (!path)
        return 0;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16)
        return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    char magic[8];
    ssize_t r = pread(fd, magic, 8, 0);
    close(fd);
    return r == 8 && memcmp(magic, ART_ARC_MAGIC, 8) == 0;
}

static int archive_append_file(FILE *out, const char *dir, const char *name,
                               xksm_sha256 *s256, xksm_sha3_ctx *s3, uint64_t *bytes_out)
{
    char p[4200];
    int pn = snprintf(p, sizeof p, "%s/%s", dir, name);
    if (pn < 0 || (size_t)pn >= sizeof p)
        return 0;
    struct stat st;
    if (stat(p, &st) != 0 || !S_ISREG(st.st_mode))
        return 1; /* optional file absent */

    FILE *in = fopen(p, "rb");
    if (!in)
        return 0;
    uint32_t nlen = (uint32_t)strlen(name);
    uint64_t flen = (uint64_t)st.st_size;
    if (fwrite(&nlen, sizeof nlen, 1, out) != 1 || fwrite(name, 1, nlen, out) != nlen ||
        fwrite(&flen, sizeof flen, 1, out) != 1) {
        fclose(in);
        return 0;
    }
    xksm__sha256_update(s256, &nlen, sizeof nlen);
    xksm__sha256_update(s256, name, nlen);
    xksm__sha256_update(s256, &flen, sizeof flen);
    xksm__sha3_update(s3, &nlen, sizeof nlen);
    xksm__sha3_update(s3, name, nlen);
    xksm__sha3_update(s3, &flen, sizeof flen);
    *bytes_out += sizeof nlen + nlen + sizeof flen;

    uint8_t buf[65536];
    uint64_t rem = flen;
    while (rem > 0) {
        size_t chunk = rem > sizeof buf ? sizeof buf : (size_t)rem;
        size_t r = fread(buf, 1, chunk, in);
        if (r != chunk || fwrite(buf, 1, r, out) != r) {
            fclose(in);
            return 0;
        }
        xksm__sha256_update(s256, buf, r);
        xksm__sha3_update(s3, buf, r);
        *bytes_out += r;
        rem -= r;
    }
    fclose(in);
    return 1;
}

xksm_status art_backup_archive(art_db *db, const char *dest_path, xksm_backup_report *rep)
{
    if (!db || !dest_path || !*dest_path)
        return XKSM_EINVAL;
    if (rep)
        memset(rep, 0, sizeof *rep);
    struct stat sb;
    if (lstat(dest_path, &sb) == 0)
        return art__fail(db, XKSM_EXISTS, "backup: destination %s already exists", dest_path);

    double t0 = now_s();
    xksm_status rc = art_refresh(db);
    if (rc != XKSM_OK)
        return rc;

    char tmp[4200];
    int fd = -1;
    for (int a = 0; a < 32; ++a) {
        int n = snprintf(tmp, sizeof tmp, "%s.tmp.%ld.%d", dest_path, (long)getpid(), a);
        if (n < 0 || (size_t)n >= sizeof tmp)
            return art__fail(db, XKSM_EINVAL, "backup path too long");
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0)
            break;
    }
    if (fd < 0)
        return art__fail(db, XKSM_EIO, "backup open temp failed: %s", strerror(errno));
    FILE *out = fdopen(fd, "wb");
    if (!out) {
        close(fd);
        unlink(tmp);
        return XKSM_ENOMEM;
    }

    /* Take shared lock during archive snapshot */
    pthread_rwlock_rdlock(&db->rwlock);
    if (db->lock_fd >= 0)
        flock(db->lock_fd, LOCK_SH);

    /* Collect exact list of regular component files in db->dir */
    static const char *const fixed_files[] = {
        "super.0", "super.1", "meta_hot.idx", "meta_ext.idx", "hashes.idx",
        "text.slab", "sources.idx", "sources.slab", "source_meta.slab",
        "ns.tbl", "models.tbl", "vectors.f16", "vectors.q4", "vectors.q4n",
        "vectors.bin", "vocab.f16", "ngrams.f16", "mgrams.f16", "infini.idx", "lex.inv",
        "lineage.idx", "sessions.idx", "kv.bin", "events.log"
    };
    char extra_names[ART_MAX_MODELS * 2u][64];
    size_t n_extra = 0;
    for (uint32_t m = 1; m < db->n_models; ++m) {
        snprintf(extra_names[n_extra++], 64, "vec_%u.f16", m);
        snprintf(extra_names[n_extra++], 64, "vec_%u.bits", m);
    }

    /* Count existing files */
    uint32_t file_count = 0;
    char p[4200];
    for (size_t i = 0; i < sizeof fixed_files / sizeof fixed_files[0]; ++i) {
        if (file_path(db, fixed_files[i], p, sizeof p) && stat(p, &sb) == 0 && S_ISREG(sb.st_mode))
            file_count++;
    }
    for (size_t i = 0; i < n_extra; ++i) {
        if (file_path(db, extra_names[i], p, sizeof p) && stat(p, &sb) == 0 && S_ISREG(sb.st_mode))
            file_count++;
    }

    xksm_sha256 s256;
    xksm_sha3_ctx s3;
    xksm__sha256_init(&s256);
    xksm__sha3_init(&s3, 72, 0x06u);
    uint64_t total_bytes = 0;

    uint32_t ver = 1u;
    int ok = fwrite(ART_ARC_MAGIC, 1, 8, out) == 8 && fwrite(&ver, sizeof ver, 1, out) == 1 &&
             fwrite(&file_count, sizeof file_count, 1, out) == 1;
    if (ok) {
        xksm__sha256_update(&s256, ART_ARC_MAGIC, 8);
        xksm__sha256_update(&s256, &ver, sizeof ver);
        xksm__sha256_update(&s256, &file_count, sizeof file_count);
        xksm__sha3_update(&s3, ART_ARC_MAGIC, 8);
        xksm__sha3_update(&s3, &ver, sizeof ver);
        xksm__sha3_update(&s3, &file_count, sizeof file_count);
        total_bytes += 16u;
    }
    for (size_t i = 0; ok && i < sizeof fixed_files / sizeof fixed_files[0]; ++i)
        ok = archive_append_file(out, db->dir, fixed_files[i], &s256, &s3, &total_bytes);
    for (size_t i = 0; ok && i < n_extra; ++i)
        ok = archive_append_file(out, db->dir, extra_names[i], &s256, &s3, &total_bytes);

    if (db->lock_fd >= 0)
        flock(db->lock_fd, LOCK_UN);
    pthread_rwlock_unlock(&db->rwlock);

    /* Write authenticated SHA3-512 trailer over archive body, then compute final file digests */
    uint8_t body_sha3[64];
    xksm_sha3_ctx s3_body = s3;
    xksm__sha3_final(&s3_body, body_sha3, 64);
    if (ok && fwrite(body_sha3, 1, 64, out) == 64) {
        xksm__sha256_update(&s256, body_sha3, 64);
        xksm__sha3_update(&s3, body_sha3, 64);
        total_bytes += 64u;
    } else {
        ok = 0;
    }
    if (fclose(out) != 0)
        ok = 0;
    if (!ok || chmod(tmp, 0600) != 0 || rename(tmp, dest_path) != 0) {
        unlink(tmp);
        return art__fail(db, XKSM_EIO, "backup archive write failed");
    }

    if (rep) {
        rep->bytes = total_bytes;
        xksm__sha256_final(&s256, rep->sha256);
        xksm__sha3_final(&s3, rep->sha3_512, 64);
        rep->seconds = now_s() - t0;
    }
    return XKSM_OK;
}

xksm_status art_restore_archive(const char *archive_path, const char *dst_dir)
{
    if (!archive_path || !dst_dir || !*dst_dir)
        return XKSM_EINVAL;
    FILE *in = fopen(archive_path, "rb");
    if (!in)
        return XKSM_ENOTFOUND;
    char magic[8];
    uint32_t ver = 0, fcount = 0;
    if (fread(magic, 1, 8, in) != 8 || memcmp(magic, ART_ARC_MAGIC, 8) != 0 ||
        fread(&ver, sizeof ver, 1, in) != 1 || ver != 1u ||
        fread(&fcount, sizeof fcount, 1, in) != 1 || fcount == 0 || fcount > 256u) {
        fclose(in);
        return XKSM_ECORRUPT;
    }

    /* Extract into sibling staging dir, verify SHA3-512 trailer, then move into dst_dir */
    char stage[4200];
    int sn = snprintf(stage, sizeof stage, "%s.restore.%ld", dst_dir, (long)getpid());
    if (sn < 0 || (size_t)sn >= sizeof stage || !art__mkdir_p(stage)) {
        fclose(in);
        return XKSM_EIO;
    }

    xksm_sha3_ctx s3;
    xksm__sha3_init(&s3, 72, 0x06u);
    xksm__sha3_update(&s3, magic, 8);
    xksm__sha3_update(&s3, &ver, sizeof ver);
    xksm__sha3_update(&s3, &fcount, sizeof fcount);

    int ok = 1;
    uint8_t buf[65536];
    for (uint32_t i = 0; ok && i < fcount; ++i) {
        uint32_t nlen = 0;
        uint64_t flen = 0;
        char name[256];
        if (fread(&nlen, sizeof nlen, 1, in) != 1 || nlen == 0 || nlen >= sizeof name ||
            fread(name, 1, nlen, in) != nlen || fread(&flen, sizeof flen, 1, in) != 1) {
            ok = 0;
            break;
        }
        name[nlen] = 0;
        if (strchr(name, '/') || strstr(name, "..")) {
            ok = 0;
            break;
        }
        xksm__sha3_update(&s3, &nlen, sizeof nlen);
        xksm__sha3_update(&s3, name, nlen);
        xksm__sha3_update(&s3, &flen, sizeof flen);

        char outp[4600];
        int on = snprintf(outp, sizeof outp, "%s/%s", stage, name);
        if (on < 0 || (size_t)on >= sizeof outp) {
            ok = 0;
            break;
        }
        int fd = open(outp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) {
            ok = 0;
            break;
        }
        uint64_t off = 0, rem = flen;
        while (rem > 0) {
            size_t chunk = rem > sizeof buf ? sizeof buf : (size_t)rem;
            if (fread(buf, 1, chunk, in) != chunk || !art__pwrite_all(fd, buf, chunk, off)) {
                ok = 0;
                break;
            }
            xksm__sha3_update(&s3, buf, chunk);
            off += chunk;
            rem -= chunk;
        }
        close(fd);
    }

    uint8_t want_sha3[64], got_sha3[64];
    if (ok && fread(want_sha3, 1, 64, in) == 64) {
        xksm__sha3_final(&s3, got_sha3, 64);
        if (memcmp(want_sha3, got_sha3, 64) != 0)
            ok = 0;
    } else {
        ok = 0;
    }
    fclose(in);

    if (!ok) {
        rm_rf_dir(stage);
        return XKSM_ECORRUPT;
    }
    struct stat st;
    if (stat(dst_dir, &st) == 0) {
        if (S_ISDIR(st.st_mode))
            rm_rf_dir(dst_dir);
        else
            unlink(dst_dir);
    }
    if (rename(stage, dst_dir) != 0) {
        rm_rf_dir(stage);
        return XKSM_EIO;
    }
    return XKSM_OK;
}

xksm_status art_merge_from(art_db *dst, const char *src_path, size_t *added, size_t *skipped)
{
    if (added)
        *added = 0;
    if (skipped)
        *skipped = 0;
    if (!dst || !src_path || !*src_path)
        return XKSM_EINVAL;

    char tmp_dir[256] = {0};
    const char *open_path = src_path;
    if (art_file_is_archive(src_path)) {
        snprintf(tmp_dir, sizeof tmp_dir, "/tmp/artichoke-merge-XXXXXX");
        if (!mkdtemp(tmp_dir))
            return art__fail(dst, XKSM_EIO, "merge temp dir failed");
        xksm_status rr = art_restore_archive(src_path, tmp_dir);
        if (rr != XKSM_OK) {
            rm_rf_dir(tmp_dir);
            return art__fail(dst, rr, "merge: corrupt archive %s", src_path);
        }
        open_path = tmp_dir;
    }

    art_db *src = NULL;
    xksm_status rc = art_open(open_path, 1, &src);
    if (rc != XKSM_OK) {
        art__fail(dst, rc, "merge open %s: %s", src_path, art_errmsg(src));
        art_close(src);
        if (tmp_dir[0])
            rm_rf_dir(tmp_dir);
        return rc;
    }

    rc = art_begin(dst);
    if (rc != XKSM_OK) {
        art_close(src);
        if (tmp_dir[0])
            rm_rf_dir(tmp_dir);
        return rc;
    }

    /* Map src source_id -> dst source_id */
    int64_t *smap = src->sb.src_slot_count ? calloc((size_t)src->sb.src_slot_count, sizeof *smap) : NULL;
    int64_t *mmap_ids = src->sb.mem_slot_count ? calloc((size_t)src->sb.mem_slot_count, sizeof *mmap_ids) : NULL;
    if ((src->sb.src_slot_count && !smap) || (src->sb.mem_slot_count && !mmap_ids)) {
        rc = XKSM_ENOMEM;
        goto fail;
    }

    /* 1. Merge sources */
    const art_source_rec *sr = (const art_source_rec *)src->sources.ptr;
    const char *smp = (const char *)src->src_meta.ptr;
    const uint8_t *sbp = (const uint8_t *)src->src_body.ptr;
    for (uint64_t s = 0; sr && smp && s < src->sb.src_slot_count; ++s) {
        if (sr[s].id == 0)
            continue;
        int64_t dst_sid = 0;
        if (art_source_find_sha256(dst, sr[s].sha256, &dst_sid) != XKSM_EXISTS) {
            const char *kind = smp + sr[s].kind_off;
            const char *uri = smp + sr[s].uri_off;
            int hb = (sr[s].flags & 1u) != 0 && sr[s].body_off != UINT64_MAX;
            const void *body = (hb && sr[s].body_len > 0 && sbp) ? (sbp + sr[s].body_off) : NULL;
            rc = art_source_put_ex(dst, 0, kind, uri, body, (size_t)sr[s].body_len, hb,
                                   sr[s].sha256, sr[s].imported_us, &dst_sid);
            if (rc != XKSM_OK && rc != XKSM_EXISTS)
                goto fail;
            rc = XKSM_OK;
        }
        smap[s] = dst_sid;
    }

    /* 2. Merge active memories */
    size_t n_added = 0, n_skipped = 0;
    const art_meta_hot *smh = (const art_meta_hot *)src->meta_hot.ptr;
    const art_meta_ext *sme = (const art_meta_ext *)src->meta_ext.ptr;
    const char *stp = (const char *)src->text.ptr;
    for (uint64_t m = 0; smh && m < src->sb.mem_slot_count; ++m) {
        if (smh[m].id == 0 || smh[m].state != XKSM_STATE_ACTIVE)
            continue;
        const char *ns = art_ns_name(src, smh[m].ns_id);
        const char *txt = smh[m].text_len ? (stp + smh[m].text_off) : "";
        int64_t dsrc = 0;
        if (smh[m].source_id > 0 && (uint64_t)(smh[m].source_id - 1) < src->sb.src_slot_count)
            dsrc = smap[smh[m].source_id - 1];
        int64_t soff = sme ? sme[m].source_off : 0;
        int64_t slen = sme ? sme[m].source_len : 0;
        int64_t did = 0;
        xksm_status ar = art_memory_add_ex(dst, 0, ns, (xksm_category)smh[m].category,
                                           XKSM_STATE_ACTIVE, txt, smh[m].text_len,
                                           smh[m].created_us, smh[m].modified_us, smh[m].event_us,
                                           (double)smh[m].importance, smh[m].pinned, dsrc,
                                           dsrc ? soff : 0, dsrc ? slen : 0, &did);
        if (ar == XKSM_EXISTS) {
            n_skipped++;
        } else if (ar == XKSM_OK) {
            n_added++;
            (void)art_event_append(dst, did, smh[m].modified_us, "merge", NULL);
        } else {
            rc = ar;
            goto fail;
        }
        mmap_ids[m] = did;
    }

    /* 3. Merge sessions */
    for (size_t i = 0; i < src->n_sess; ++i) {
        const art_sess_entry *se = &src->sessions[i];
        rc = art_session_put(dst, se->harness, se->id, se->cwd, se->first_us, se->last_us, se->turns);
        if (rc != XKSM_OK)
            goto fail;
    }

    /* 4. Merge compatible vectors */
    for (uint32_t mi = 0; mi < src->n_models; ++mi) {
        const art_model_slab *sms = &src->models[mi];
        if (sms->dim == 0 || sms->count == 0 || !sms->vecs.ptr)
            continue;
        size_t ddim = art_vec_dim_model(dst, sms->name);
        if (ddim != 0 && ddim != sms->dim)
            continue;
        float *vbuf = malloc((size_t)sms->dim * sizeof *vbuf);
        if (!vbuf) {
            rc = XKSM_ENOMEM;
            goto fail;
        }
        for (uint64_t m = 0; m < src->sb.mem_slot_count; ++m) {
            if (!mmap_ids[m] || !slot_has_vec_model(src, (int)mi, m))
                continue;
            if (art_vec_has(dst, sms->name, mmap_ids[m]))
                continue;
            const uint16_t *row = (const uint16_t *)sms->vecs.ptr + m * (uint64_t)sms->stride_u16;
            art_f16_to_f32_vec(row, vbuf, sms->dim);
            (void)art_vec_put_f32_model(dst, sms->name, mmap_ids[m], vbuf, sms->dim);
        }
        free(vbuf);
    }

    rc = art_commit(dst);
    if (rc == XKSM_OK) {
        if (added)
            *added = n_added;
        if (skipped)
            *skipped = n_skipped;
    }
    goto done;

fail:
    art_rollback(dst);
done:
    free(smap);
    free(mmap_ids);
    art_close(src);
    if (tmp_dir[0])
        rm_rf_dir(tmp_dir);
    return rc;
}

/* ---- telemetry -------------------------------------------------------------------------- */

void art_get_stats(art_db *db, art_engine_stats *out)
{
    if (!db || !out)
        return;
    memset(out, 0, sizeof *out);
    (void)art_refresh(db);
    pthread_rwlock_rdlock(&db->rwlock);
    out->generation = db->sb.generation;
    out->memories_active = db->sb.active_mem_count;
    out->memories_slots = db->sb.mem_slot_count;
    out->sources_count = db->sb.src_slot_count;
    if (db->n_models > 0) {
        out->vec_count = db->models[0].count;
        out->vec_dim = db->models[0].dim;
        out->vec_stride_u16 = db->models[0].stride_u16;
        out->vec_slab_bytes = db->models[0].vecs.file_len;
    }
    out->meta_hot_bytes = db->meta_hot.file_len;
    out->text_slab_bytes = db->sb.text_slab_len;
    const art_vocab_hdr *vh = vocab_hdr_locked(db);
    if (vh) {
        out->vocab_words = vh->nwords;
        out->vocab_bytes = db->vocab.file_len;
    }
    out->lex_bytes = db->lex.file_len;
    out->lex_indexed_slots = db->sb.lex_indexed_slots;
    out->lex_tail_slots = (db->sb.mem_slot_count > db->sb.lex_indexed_slots)
                              ? (db->sb.mem_slot_count - db->sb.lex_indexed_slots)
                              : 0ull;
    /* Sum directory file sizes */
    DIR *d = opendir(db->dir);
    if (d) {
        struct dirent *de;
        char p[4200];
        struct stat st;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.')
                continue;
            int n = snprintf(p, sizeof p, "%s/%s", db->dir, de->d_name);
            if (n > 0 && (size_t)n < sizeof p && stat(p, &st) == 0 && S_ISREG(st.st_mode))
                out->total_disk_bytes += (uint64_t)st.st_size;
        }
        closedir(d);
    }
    pthread_rwlock_unlock(&db->rwlock);
}
