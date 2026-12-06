/* test_cache.c: Tier-1 record cache = 25 % of records, CLOCK behaviour, delete
 * propagation, copy independence, capacity tracking, randomized oracle check,
 * and 4 GiB expanded RAM cache unlock. argv[1] = scratch database path. */
#define _POSIX_C_SOURCE 200809L
#include "test.h"
#include "internal.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static void remove_db(const char *p)
{
    test_remove_db(p);
}

static xksm_cache_info stats(xksm *x)
{
    xksm_cache_info i;
    xksm_cache_stats(x, &i);
    return i;
}

/* add memories "record N" for N in [from, to); ids[N] receives each id */
static int add_range(xksm *x, int from, int to, xksm_id *ids)
{
    int n = to - from;
    xksm_memory_in *in = calloc((size_t)n, sizeof *in);
    char (*t)[32] = malloc(sizeof *t * (size_t)n);
    xksm_status *st = malloc(sizeof *st * (size_t)n);
    int ok = in && t && st;
    for (int i = 0; ok && i < n; ++i) {
        int len = snprintf(t[i], sizeof t[i], "record %d", from + i);
        in[i].category = XKSM_CAT_EPISODIC;
        in[i].text = t[i];
        in[i].text_len = (size_t)len;
    }
    ok = ok && xksm_memory_add_batch(x, in, (size_t)n, ids + from, st) == XKSM_OK;
    for (int i = 0; ok && i < n; ++i)
        ok = st[i] == XKSM_OK;
    free(in);
    free(t);
    free(st);
    return ok;
}

static int text_is(xksm *x, xksm_id id, int n)
{
    char want[32];
    snprintf(want, sizeof want, "record %d", n);
    xksm_memory m;
    if (xksm_memory_get(x, id, &m) != XKSM_OK)
        return 0;
    int ok = !strcmp(m.text, want) && m.id == id;
    xksm_memory_free(&m);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    setenv("XKSM_CONFIG", "/dev/null", 1);
    const char *path = argv[1];
    remove_db(path);
    xksm *x = NULL;
    CHECK(xksm_open(path, &x) == XKSM_OK);
    CHECK(stats(x).capacity == 0 && stats(x).resident == 0);

    enum { N = 1200 };
    static xksm_id id[N];
    static int alive[N];
    CHECK(add_range(x, 0, 100, id));
    CHECK(stats(x).records == 100 && stats(x).capacity == 25);

    /* sequential scan: every get misses, 25 stay, the last 25 ids */
    for (int i = 0; i < 100; ++i)
        CHECK(text_is(x, id[i], i));
    xksm_cache_info s = stats(x);
    CHECK(s.misses == 100 && s.hits == 0 && s.resident == 25 && s.evictions == 75);
    for (int i = 75; i < 100; ++i)
        CHECK(text_is(x, id[i], i));
    s = stats(x);
    CHECK(s.hits == 25 && s.misses == 100);

    /* delete of a resident record is never served from the cache afterwards */
    CHECK(text_is(x, id[99], 99));
    CHECK(xksm_memory_delete(x, id[99]) == XKSM_OK);
    xksm_memory m;
    CHECK(xksm_memory_get(x, id[99], &m) == XKSM_ENOTFOUND);
    CHECK(stats(x).records == 99 && stats(x).capacity == 25);

    /* a returned copy is the caller's: scribbling on it does not reach the cache */
    CHECK(xksm_memory_get(x, id[98], &m) == XKSM_OK);
    m.text[0] = 'X';
    xksm_memory_free(&m);
    CHECK(text_is(x, id[98], 98));

    /* capacity follows the store: grow, then shrink with immediate eviction */
    CHECK(add_range(x, 100, 105, id));
    CHECK(stats(x).records == 104 && stats(x).capacity == 26);
    for (int i = 0; i < 30; ++i)
        CHECK(xksm_memory_delete(x, id[i]) == XKSM_OK);
    s = stats(x);
    CHECK(s.records == 74 && s.capacity == 19 && s.resident <= 19);

    /* reopen: empty cache, capacity from the stored count */
    xksm_close(x);
    CHECK(xksm_open(path, &x) == XKSM_OK);
    s = stats(x);
    CHECK(s.records == 74 && s.capacity == 19 && s.resident == 0);

    /* randomized oracle: gets and deletes against ground truth */
    CHECK(add_range(x, 105, N, id));
    for (int i = 0; i < N; ++i)
        alive[i] = !(i < 30 || i == 99);
    uint64_t r = 0x2545F4914F6CDD1Du;
    int bad = 0, cap_violations = 0;
    for (int op = 0; op < 3000; ++op) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        int k = (int)(r % N);
        if (r % 10 == 0 && alive[k]) {
            bad += xksm_memory_delete(x, id[k]) != XKSM_OK;
            alive[k] = 0;
        } else if (alive[k]) {
            bad += !text_is(x, id[k], k);
        } else {
            bad += xksm_memory_get(x, id[k], &m) != XKSM_ENOTFOUND;
        }
        s = stats(x);
        cap_violations += s.resident > s.capacity;
    }
    printf("random: %d wrong results, %d capacity violations; hits %llu misses %llu "
           "evictions %llu, resident %u / capacity %u of %lld records\n",
           bad, cap_violations, (unsigned long long)s.hits, (unsigned long long)s.misses,
           (unsigned long long)s.evictions, s.resident, s.capacity, (long long)s.records);
    CHECK(bad == 0 && cap_violations == 0);
    int64_t live = 0;
    for (int i = 0; i < N; ++i)
        live += alive[i];
    CHECK(s.records == live && s.capacity == (uint32_t)((live + 3) / 4));

    /* host RAM memory buffer defaults to 256 MiB; explicit byte ceiling evicts at once and holds */
    CHECK(s.byte_limit == XKSM_CACHE_BYTES_DEFAULT && s.bytes > 0);
    size_t per = s.bytes / s.resident, lim = per * 40;
    xksm_cache_set_byte_limit(x, lim);
    s = stats(x);
    CHECK(s.byte_limit == lim && s.bytes <= lim && s.resident <= 40 && s.resident > 0);
    int over = 0;
    for (int i = 0; i < N; ++i) {
        if (!alive[i])
            continue;
        bad += !text_is(x, id[i], i);
        s = stats(x);
        over += s.bytes > lim || s.resident > s.capacity;
    }
    CHECK(bad == 0 && over == 0);
    /* ceiling off again: the cache refills to exactly 25 % of the records */
    xksm_cache_set_byte_limit(x, 0);
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < N; ++i)
            if (alive[i])
                (void)text_is(x, id[i], i);
    s = stats(x);
    CHECK(s.byte_limit == 0 && s.resident == s.capacity);
    /* percentage: clamped to 5..50, capacity follows, shrinking evicts immediately */
    CHECK(stats(x).percent == 25);
    CHECK(xksm_cache_set_percent(x, 80) == 50);
    s = stats(x);
    CHECK(s.percent == 50 && s.capacity == (uint32_t)((s.records * 50 + 99) / 100));
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i < N; ++i)
            if (alive[i])
                (void)text_is(x, id[i], i);
    s = stats(x);
    CHECK(s.resident == s.capacity); /* grew into the larger share */
    CHECK(xksm_cache_set_percent(x, 1) == 5);
    s = stats(x);
    CHECK(s.percent == 5 && s.capacity == (uint32_t)((s.records * 5 + 99) / 100) &&
          s.resident <= s.capacity);
    int bad5 = 0;
    for (int i = 0; i < N; ++i)
        if (alive[i])
            bad5 += !text_is(x, id[i], i);
    CHECK(bad5 == 0 && stats(x).resident <= stats(x).capacity);
    CHECK(xksm_cache_set_percent(x, XKSM_CACHE_PCT_DEFAULT) == 25);

    /* a ceiling smaller than one record: nothing is cached, reads still work */
    xksm_cache_set_byte_limit(x, 8);
    s = stats(x);
    CHECK(s.resident == 0 && s.bytes == 0);
    CHECK(text_is(x, id[200], 200) || !alive[200]);
    CHECK(stats(x).resident == 0);

    /* A different handle can delete a record already resident in this handle. */
    xksm_cache_set_byte_limit(x, XKSM_CACHE_BYTES_DEFAULT);
    xksm_id shared_id = 0;
    xksm_memory_in shared = {0};
    shared.category = XKSM_CAT_EPISODIC;
    shared.text = "cache cross handle deletion sentinel";
    shared.text_len = strlen(shared.text);
    CHECK(xksm_memory_add(x, &shared, &shared_id) == XKSM_OK);
    CHECK(xksm_memory_get(x, shared_id, &m) == XKSM_OK);
    xksm_memory_free(&m);
    xksm *other = NULL;
    CHECK(xksm_open(path, &other) == XKSM_OK);
    CHECK(xksm_memory_delete(other, shared_id) == XKSM_OK);
    CHECK(xksm_memory_get(x, shared_id, &m) == XKSM_ENOTFOUND);

    /* Admission after a foreign commit must retain the generation captured before
     * the read, even if the local handle has refreshed in the meantime. */
    shared.text = "cache late admission sentinel";
    shared.text_len = strlen(shared.text);
    CHECK(xksm_memory_add(x, &shared, &shared_id) == XKSM_OK);
    int64_t old_generation = art_change_counter(x->art);
    CHECK(art_memory_get(x->art, shared_id, &m) == XKSM_OK);
    CHECK(xksm_memory_delete(other, shared_id) == XKSM_OK);
    (void)art_memory_count(x->art, NULL);
    xksm__cache_put(x, &m, old_generation);
    xksm_memory_free(&m);
    CHECK(xksm_memory_get(x, shared_id, &m) == XKSM_ENOTFOUND);
    xksm_close(other);

    /* Context-heuristic 8 MiB L3-hot tier, turn-aware eviction, and cached-first recall. */
    {
        xksm_id rel_id = 0, un_ids[8] = {0};
        xksm_memory_in mi = {0};
        mi.category = XKSM_CAT_EPISODIC;
        mi.text = "nvme artichoke infinigram suffix array latency";
        mi.text_len = strlen(mi.text);
        CHECK(xksm_memory_add(x, &mi, &rel_id) == XKSM_OK);
        for (int i = 0; i < 8; ++i) {
            char buf[64];
            int bl = snprintf(buf, sizeof buf, "unrelated boilerplate topic_%d zzz_%d", i, i);
            mi.text = buf;
            mi.text_len = (size_t)bl;
            CHECK(xksm_memory_add(x, &mi, &un_ids[i]) == XKSM_OK);
        }
        /* Set active turn context matching rel_id */
        const char *q = "nvme artichoke infinigram suffix";
        xksm__cache_set_context(x, q, strlen(q), 42u);
        /* Tight L3 limit (256 B) and tight RAM limit (1200 B) to force eviction + demotion */
        xksm__cache_set_l3_limit(x, 256u);
        xksm_cache_set_byte_limit(x, 1200u);
        CHECK(xksm_memory_get(x, rel_id, &m) == XKSM_OK);
        xksm_memory_free(&m);
        for (int i = 0; i < 8; ++i) {
            CHECK(xksm_memory_get(x, un_ids[i], &m) == XKSM_OK);
            xksm_memory_free(&m);
        }
        CHECK(xksm__cache_l3_bytes(x) <= 256u);
        /* Context-matching rel_id must survive eviction and be returned by cached-first recall */
        xksm_id hids[8];
        double hsc[8];
        size_t nh = xksm__cache_recall_hot(x, hids, hsc, 8u, 2u);
        CHECK(nh >= 1u && hids[0] == rel_id);
        /* Restore default limits */
        xksm__cache_set_context(x, NULL, 0u, 0u);
        xksm__cache_set_l3_limit(x, XKSM_L3_BYTES_DEFAULT);
        xksm_cache_set_byte_limit(x, XKSM_CACHE_BYTES_DEFAULT);

        /* Expanded 4 GiB RAM cache unlocks 100% record capacity (bounded by byte_limit) */
        xksm_cache_set_byte_limit(x, 4096ull << 20);
        xksm_cache_info exp_ci = stats(x);
        CHECK(exp_ci.byte_limit == (4096ull << 20));
        CHECK((int64_t)exp_ci.capacity == exp_ci.records);
        xksm_cache_set_byte_limit(x, XKSM_CACHE_BYTES_DEFAULT);
    }

    /* Phase 3: Cross-process POSIX mmap shared record cache slab (cache.shm) */
    {
        xksm_shm_cache_info sh0;
        xksm__cache_shm_stats(x, &sh0);
        CHECK(sh0.attached == 1);
        CHECK(sh0.slots == 2048u && sh0.slot_bytes == 4096u);
        CHECK(sh0.total_bytes == 4096ull + 2048ull * 4096ull);

        /* Verify private 0600 permissions on <store>/cache.shm */
        char spath[4200];
        snprintf(spath, sizeof spath, "%s/cache.shm", path);
        struct stat st;
        CHECK(stat(spath, &st) == 0 && (st.st_mode & 0777) == 0600);

        /* Populate hot record in parent, then verify warm shm_hit in a forked child process */
        xksm_id shm_id = 0;
        xksm_memory_in smi = {0};
        smi.category = XKSM_CAT_EPISODIC;
        smi.text = "cross process shared cache slab payload 0xCAFE";
        smi.text_len = strlen(smi.text);
        CHECK(xksm_memory_add(x, &smi, &shm_id) == XKSM_OK);
        CHECK(xksm_memory_get(x, shm_id, &m) == XKSM_OK);
        xksm_memory_free(&m);

        xksm_shm_cache_info sh_pre;
        xksm__cache_shm_stats(x, &sh_pre);
        pid_t cp = fork();
        CHECK(cp >= 0);
        if (cp == 0) {
            xksm *cx = NULL;
            int ok = 0;
            if (xksm_open(path, &cx) == XKSM_OK) {
                xksm_memory cm;
                if (xksm_memory_get(cx, shm_id, &cm) == XKSM_OK) {
                    ok = (strcmp(cm.text, smi.text) == 0);
                    xksm_memory_free(&cm);
                }
                xksm_close(cx);
            }
            _exit(ok ? 0 : 1);
        }
        int wst = 0;
        CHECK(waitpid(cp, &wst, 0) == cp && WIFEXITED(wst) && WEXITSTATUS(wst) == 0);
        xksm_shm_cache_info sh_post;
        xksm__cache_shm_stats(x, &sh_post);
        CHECK(sh_post.hits > sh_pre.hits);

        /* Corrupt payload bytes directly in cache.shm: reader must detect FNV mismatch,
         * increment corrupt_recoveries, and still return true text from Artichoke. */
        uint32_t set = (uint32_t)(((uint64_t)shm_id * 0x9E3779B97F4A7C15ull) >> 54) & 1023u;
        int sfd = open(spath, O_RDWR);
        CHECK(sfd >= 0);
        for (uint32_t w = 0; w < 2u; ++w) {
            off_t off = (off_t)(4096ull + ((uint64_t)(set * 2u + w) * 4096ull));
            int64_t sid = 0;
            if (pread(sfd, &sid, sizeof sid, off + 8) == (ssize_t)sizeof sid && sid == shm_id) {
                char bang = '!';
                CHECK(pwrite(sfd, &bang, 1, off + 200 + 8) == 1);
            }
        }
        xksm_shm_cache_info sh_pre_cor;
        xksm__cache_shm_stats(x, &sh_pre_cor);
        xksm *rx = NULL;
        CHECK(xksm_open(path, &rx) == XKSM_OK);
        CHECK(xksm_memory_get(rx, shm_id, &m) == XKSM_OK);
        CHECK(strcmp(m.text, smi.text) == 0);
        xksm_memory_free(&m);
        xksm_shm_cache_info sh_post_cor;
        xksm__cache_shm_stats(rx, &sh_post_cor);
        CHECK(sh_post_cor.corrupt_recoveries > sh_pre_cor.corrupt_recoveries);
        xksm_close(rx);

        /* Simulate a dead-PID lock holder using a reaped child PID: reader must steal lock
         * atomically, increment dead_lock_recoveries, and return true text without stalling. */
        pid_t dead = fork();
        CHECK(dead >= 0);
        if (dead == 0)
            _exit(0);
        CHECK(waitpid(dead, &wst, 0) == dead);
        uint64_t dead_lock = ((uint64_t)(uint32_t)dead << 32) | 1ull;
        for (uint32_t w = 0; w < 2u; ++w) {
            off_t off = (off_t)(4096ull + ((uint64_t)(set * 2u + w) * 4096ull));
            int64_t sid = 0;
            if (pread(sfd, &sid, sizeof sid, off + 8) == (ssize_t)sizeof sid && sid == shm_id) {
                CHECK(pwrite(sfd, &dead_lock, sizeof dead_lock, off) == (ssize_t)sizeof dead_lock);
            }
        }
        close(sfd);
        xksm_shm_cache_info sh_pre_dead;
        xksm__cache_shm_stats(x, &sh_pre_dead);
        CHECK(xksm_open(path, &rx) == XKSM_OK);
        CHECK(xksm_memory_get(rx, shm_id, &m) == XKSM_OK);
        CHECK(strcmp(m.text, smi.text) == 0);
        xksm_memory_free(&m);
        xksm_shm_cache_info sh_post_dead;
        xksm__cache_shm_stats(rx, &sh_post_dead);
        CHECK(sh_post_dead.dead_lock_recoveries > sh_pre_dead.dead_lock_recoveries);
        xksm_close(rx);

        /* Cross-process delete invalidation */
        CHECK(xksm_memory_delete(x, shm_id) == XKSM_OK);
        CHECK(xksm_open(path, &rx) == XKSM_OK);
        CHECK(xksm_memory_get(rx, shm_id, &m) == XKSM_ENOTFOUND);
        xksm_close(rx);
        printf("shm_cache: hits=%llu misses=%llu puts=%llu stale=%llu corrupt_rec=%llu dead_rec=%llu\n",
               (unsigned long long)sh_post_dead.hits, (unsigned long long)sh_post_dead.misses,
               (unsigned long long)sh_post_dead.puts, (unsigned long long)sh_post_dead.stale_evictions,
               (unsigned long long)sh_post_dead.corrupt_recoveries,
               (unsigned long long)sh_post_dead.dead_lock_recoveries);
    }

    xksm_close(x);
    remove_db(path);
    return test_report("cache");
}
