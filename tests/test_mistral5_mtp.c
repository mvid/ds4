/* Exercise real Mini Metal drafts, changing only their token IDs to force each rejection. */
#define DS4_TEST_HOOKS 1
#include "../ds4.c"
#include <assert.h>

static void same_state(ds4_session *s, ds4_session *ref) {
    ds4_m5_gpu_graph *a = &s->m5_graph, *b = &ref->m5_graph;
    assert(a->pos == b->pos && a->mtp_pos == b->mtp_pos);
    assert(ds4_session_pos(s) == ds4_session_pos(ref));
    assert(ds4_session_argmax(s) == ds4_session_argmax(ref));
    assert(!memcmp(s->logits, ref->logits, DS4_N_VOCAB * sizeof(float)));
    const size_t kv = DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float);
    const size_t idx = g_ds4_m5.dsa_head_dim * sizeof(float);
#define SAME(field, bytes) assert(!memcmp(ds4_gpu_tensor_contents(a->field), ds4_gpu_tensor_contents(b->field), (bytes)))
    SAME(mtp_kv_k, a->mtp_pos * kv);
    SAME(mtp_kv_v, a->mtp_pos * kv);
    SAME(mtp_idx_k, a->mtp_pos * idx);
    for (uint32_t i = 0; i < g_ds4_m5.n_blocks; i++) {
        if (ds4_m5_is_gdp(i)) {
            SAME(gdp_state[i], ds4_gpu_tensor_bytes(a->gdp_state[i]));
            SAME(gdp_q_hist[i], ds4_gpu_tensor_bytes(a->gdp_q_hist[i]));
            SAME(gdp_k_hist[i], ds4_gpu_tensor_bytes(a->gdp_k_hist[i]));
            SAME(gdp_v_hist[i], ds4_gpu_tensor_bytes(a->gdp_v_hist[i]));
        } else if (ds4_m5_is_attn(i)) {
            SAME(kv_k[i], a->pos * kv);
            SAME(kv_v[i], a->pos * kv);
            SAME(idx_k[i], a->pos * idx);
        }
    }
#undef SAME
}

static void cycle(ds4_session *s, ds4_session *ref, int width, int keep, int budget, int cap) {
    ds4_engine *e = s->engine;
    char err[256] = {0};
    int expected[4] = {0}, out[4];
    for (int i = 0; i < keep; i++) {
        expected[i] = ds4_session_argmax(ref);
        assert(!ds4_token_is_stop(e, expected[i]));
        if (width > 1) {
            assert(m5_graph_mtp_predict(&ref->m5_graph, &e->model, &e->weights,
                                        false, 0, expected[i], NULL));
        }
        assert(ds4_session_eval(ref, expected[i], err, sizeof(err)) == 0);
    }
    if (keep < width) expected[keep] = (ds4_session_argmax(ref) + 1) % DS4_N_VOCAB;
    const uint64_t proposed = s->m5_mtp_proposed;
    m5_test_drafts = expected + 1;
    int n = ds4_session_eval_speculative_argmax(s, expected[0], budget, ds4_token_eos(e),
                                                out, cap, err, sizeof(err));
    m5_test_drafts = NULL;
    if (n < 0) fprintf(stderr, "%s\n", err);
    assert(n == keep && !memcmp(out, expected, keep * sizeof(int)));
    assert(s->m5_mtp_proposed - proposed == (uint64_t)(width - 1));
    same_state(s, ref);
}

static void check_depth(const char *path, int depth) {
    int ids[] = {3, 7, 11, 15, 21, 29};
    ds4_tokens prompt = { .v = ids, .len = 6 };
    const int width = depth + 1;
    const int ctx = prompt.len + width * (width + 1) / 2 + 2 + 2 + 1 + 2;
    ds4_engine_options opt = { .backend = DS4_BACKEND_METAL, .model_path = path,
                               .glm_mtp = true, .mtp_draft_tokens = depth, .context_size = ctx };
    ds4_engine *e;
    ds4_session *s, *ref;
    char err[256] = {0};
    assert(ds4_engine_open(&e, &opt) == 0);
    assert(ds4_engine_mtp_draft_tokens(e) == width);
    assert(ds4_session_create(&s, e, ctx) == 0 && ds4_session_create(&ref, e, ctx) == 0);
    assert(ds4_session_sync(s, &prompt, err, sizeof(err)) == 0);
    assert(ds4_session_sync(ref, &prompt, err, sizeof(err)) == 0);
    for (int keep = 1; keep <= width; keep++) cycle(s, ref, width, keep, 4, 4);
    cycle(s, ref, 2, 2, 2, 4);
    cycle(s, ref, 2, 2, 4, 2);

    /* Sampling after greedy verification needs current logits and an untouched RNG. */
    uint64_t rng = 42, serial_rng = 42;
    int first = ds4_session_sample(s, 0.8f, 20, 0.9f, 0, &rng), out[4];
    assert(first == ds4_session_sample(ref, 0.8f, 20, 0.9f, 0, &serial_rng));
    assert(ds4_session_eval_speculative(s, first, 4, ds4_token_eos(e), 0.8f, 20, 0.9f, 0, &rng,
                                        out, 4, err, sizeof(err)) == 1);
    assert(out[0] == first && rng == serial_rng);
    assert(ds4_session_eval(ref, first, err, sizeof(err)) == 0);
    same_state(s, ref);
    cycle(s, ref, 2, 1, 4, 4);
    cycle(s, ref, 1, 1, 4, 4);
    assert(ds4_session_pos(s) == ctx);
    ds4_session_free(ref);
    ds4_session_free(s);
    ds4_engine_close(e);
    printf("Mistral 5 Metal depth %d matched serial decode\n", depth);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    check_depth(argv[1], 2);
    check_depth(argv[1], 3);
    return 0;
}
