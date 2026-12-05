/* store.c: persistent vectors backed directly by Artichoke's 64-byte-aligned F16 VEX SIMD
 * mmap slabs (vectors.f16 + per-model vec_<id>.f16). Zero SQLite, zero .vidx sidecar files. */
#include "../scheduler/scheduler.h"
#include "internal.h"

#include <string.h>

xksm_status xksm_vector_put(xksm *x, xksm_id memory, const char *model, const float *v, size_t dim)
{
    if (!x || !x->art || !model || !*model || !v || dim == 0 || dim > 65536u)
        return x ? xksm__fail(x, XKSM_EINVAL, "vector_put: invalid arguments") : XKSM_EINVAL;
    xksm_status rc = art_vec_put_f32_model(x->art, model, memory, v, dim);
    if (rc != XKSM_OK && rc != XKSM_ENOTFOUND)
        return xksm__fail(x, rc, "vector_put: %s", art_errmsg(x->art));
    return rc;
}

xksm_status xksm_vector_search(xksm *x, const char *model, const float *q, size_t dim,
                               const xksm_vector_opts *opts, xksm_search_result *out)
{
    if (!x || !x->art || !model || !*model || !q || dim == 0 || !out)
        return XKSM_EINVAL;
    xksm_vector_opts o = {0};
    if (opts)
        o = *opts;
    int used_par = 0;
    uint64_t scanned = 0;
    art_vec_filter vf = {
        .model = model,
        .ns = o.ns,
        .categories = o.categories,
        .after_us = 0,
        .before_us = 0,
        .limit = o.limit ? o.limit : 10u,
        .pool = xksm__pool(x),
        .as_of_us = o.as_of_us,
        .serial_crossover_slots = xksm__sched_crossover(x->sched),
        .used_parallel_out = &used_par,
        .scanned_slots_out = &scanned,
    };
    double t0 = xksm__now_s();
    xksm_status rc = art_vec_scan_f16(x->art, q, dim, &vf, out);
    double dt_us = (xksm__now_s() - t0) * 1e6;
    if (rc == XKSM_OK && x->sched)
        xksm__sched_record(x->sched, used_par ? XKSM_STAGE_VEC_PARALLEL : XKSM_STAGE_VEC_SERIAL,
                           dt_us, scanned);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "vector_search: %s", art_errmsg(x->art));
    return XKSM_OK;
}

xksm_status xksm_vector_rebuild_quant(xksm *x)
{
    if (!x || !x->art)
        return XKSM_EINVAL;
    xksm_status rc = art_vec_rebuild_quant(x->art);
    if (rc != XKSM_OK)
        return xksm__fail(x, rc, "vector_rebuild_quant: %s", art_errmsg(x->art));
    return XKSM_OK;
}

int xksm_vector_has_quant(xksm *x)
{
    return (x && x->art) ? art_vec_has_quant(x->art) : 0;
}
