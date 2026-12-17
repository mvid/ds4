#include "ds4_gpu.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

bool ds4_log_is_tty(FILE *fp) {
    return isatty(fileno(fp)) != 0;
}

struct candidate {
    float score;
    int32_t id;
};

static int compare(const void *a, const void *b) {
    const struct candidate *x = a, *y = b;
    if (x->score == y->score) return x->id - y->id;
    return x->score > y->score ? -1 : 1;
}

static int check(int pos, int k) {
    enum { T = 5, H = 8, D = 128 };
    const int width = pos + T;
    ds4_gpu_tensor *qi = ds4_gpu_tensor_alloc_managed(T * H * D * sizeof(float));
    ds4_gpu_tensor *wi = ds4_gpu_tensor_alloc_managed(T * H * sizeof(float));
    ds4_gpu_tensor *keys = ds4_gpu_tensor_alloc_managed(width * D * sizeof(float));
    ds4_gpu_tensor *scores = ds4_gpu_tensor_alloc_managed(T * width * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc_managed(T * k * sizeof(int32_t));
    struct candidate *ref = malloc(width * sizeof(*ref));
    int ok = 0;
    if (!qi || !wi || !keys || !scores || !sel || !ref) goto done;
    float *q = ds4_gpu_tensor_contents(qi), *w = ds4_gpu_tensor_contents(wi);
    float *x = ds4_gpu_tensor_contents(keys), *scratch = ds4_gpu_tensor_contents(scores);
    const int32_t *ids = ds4_gpu_tensor_contents(sel);
    if (!q || !w || !x || !scratch || !ids) goto done;
    memset(q, 0, T * H * D * sizeof(float));
    memset(w, 0, T * H * sizeof(float));
    memset(x, 0, width * D * sizeof(float));
    for (int j = 0; j < T * width; j++) scratch[j] = FLT_MAX;

    /* One active head per row. Its weight cancels 1/sqrt(H*D) exactly. */
    for (int t = 0; t < T; t++) {
        q[(t * H + t) * D + t] = 1.0f;
        w[t * H + t] = t % 2 ? 32.0f : -32.0f;
    }
    for (int j = 0; j < width; j++) {
        x[j * D] = (j * 13) % 31;
        x[j * D + 1] = 1.0f + ((j * 197) % 4096) * FLT_EPSILON;
        x[j * D + 2] = FLT_MAX;  /* -FLT_MAX must not mark a consumed key. */
        x[j * D + 3] = j % 7;
    }
    if (!ds4_gpu_m5_dsa_select_tensor(sel, scores, qi, wi, keys, T, pos, H, D, k) ||
        !ds4_gpu_synchronize()) goto done;
    for (int t = 0; t < T; t++) {
        const int n = pos + t + 1;
        for (int j = 0; j < n; j++) {
            const float v = x[j * D + t];
            ref[j] = (struct candidate){t % 2 ? v : -v, j};
        }
        if (n > k) qsort(ref, n, sizeof(*ref), compare);
        for (int i = 0; i < n && i < k; i++) {
            if (ids[t * k + i] != ref[i].id) {
                fprintf(stderr, "DSA n=%d k=%d rank=%d: got %d, expected %d\n",
                        n, k, i, ids[t * k + i], ref[i].id);
                goto done;
            }
        }
    }
    ok = 1;
done:
    free(ref);
    ds4_gpu_tensor_free(qi);
    ds4_gpu_tensor_free(wi);
    ds4_gpu_tensor_free(keys);
    ds4_gpu_tensor_free(scores);
    ds4_gpu_tensor_free(sel);
    return ok;
}

static int check_attention(int pos, int k) {
    enum { T = 4, H = 2, D = 256 };
    int width = pos + T, ok = 0;
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc_managed(T * H * D * sizeof(float));
    ds4_gpu_tensor *keys = ds4_gpu_tensor_alloc_managed(width * D * sizeof(float));
    ds4_gpu_tensor *values = ds4_gpu_tensor_alloc_managed(width * D * sizeof(float));
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc_managed(T * k * sizeof(int32_t));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc_managed(T * H * D * sizeof(float));
    if (!q || !keys || !values || !sel || !out) goto done;
    float *query = ds4_gpu_tensor_contents(q), *x = ds4_gpu_tensor_contents(keys);
    float *v = ds4_gpu_tensor_contents(values), *y = ds4_gpu_tensor_contents(out);
    int32_t *ids = ds4_gpu_tensor_contents(sel);
    if (!query || !x || !v || !y || !ids) goto done;
    for (int i = 0; i < T * H * D; i++) query[i] = (i % 19 - 9) / 8.0f;
    for (int i = 0; i < width * D; i++) {
        x[i] = (i % 23 - 11) / 8.0f;
        v[i] = (i % 31 - 15) / 16.0f;
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < k; i++) ids[t * k + i] = pos + t - i;

    if (!ds4_gpu_m5_attn_nope_mqa_tensor(out, q, keys, values, sel, T, pos, H, 1, D, k) ||
        !ds4_gpu_synchronize()) goto done;
    for (int row = 0; row < T * H; row++) {
        int t = row / H, n = pos + t + 1;
        double ref[D] = {0}, sum = 0;
        for (int i = 0; i < n && i < k; i++) {
            int j = n <= k ? i : ids[t * k + i];
            double dot = 0;
            for (int d = 0; d < D; d++) dot += query[row * D + d] * x[j * D + d];
            double weight = exp(dot / sqrt(D));
            sum += weight;
            for (int d = 0; d < D; d++) ref[d] += weight * v[j * D + d];
        }
        for (int d = 0; d < D; d++) {
            if (!(fabs(y[row * D + d] - ref[d] / sum) < 1e-5)) {
                fprintf(stderr, "attention n=%d k=%d row=%d d=%d mismatch\n", n, k, row, d);
                goto done;
            }
        }
    }
    ok = 1;
done:
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(keys);
    ds4_gpu_tensor_free(values);
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(out);
    return ok;
}

int main(void) {
    if (!ds4_gpu_init()) return 1;
    int ok = check(2046, 2048) && check(8188, 2048) &&
             check(5, 7) && check(62, 64) && check(2047, 2049) &&
             check_attention(5, 7) && check_attention(2046, 2048);
    ds4_gpu_cleanup();
    puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
