#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N_IMAGES 10000
#define N_FEATURES 3072
#define WARMUP 100
#define TIMED 1000

int tree_predict(const float *x);

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s features.bin sklearn_pred.bin\n", argv[0]);
        return 1;
    }
    float *features = malloc((size_t)N_IMAGES * N_FEATURES * sizeof(float));
    int *reference = malloc(N_IMAGES * sizeof(int));
    FILE *f = fopen(argv[1], "rb");
    FILE *g = fopen(argv[2], "rb");
    if (!features || !reference || !f || !g) {
        fprintf(stderr, "could not open the input files\n");
        return 1;
    }
    if (fread(features, sizeof(float), (size_t)N_IMAGES * N_FEATURES, f) != (size_t)N_IMAGES * N_FEATURES ||
        fread(reference, sizeof(int), N_IMAGES, g) != N_IMAGES) {
        fprintf(stderr, "input files are the wrong size\n");
        return 1;
    }
    fclose(f);
    fclose(g);

    /* same protocol as bench.py: 100 warm-up calls, then 1000 timed calls on images 0 to 999 */
    volatile int sink = 0;
    for (int i = 0; i < WARMUP; i++)
        sink += tree_predict(features + (size_t)i * N_FEATURES);

    static double times[TIMED];
    for (int i = 0; i < TIMED; i++) {
        const float *x = features + (size_t)i * N_FEATURES;
        double start = now_ms();
        sink += tree_predict(x);
        times[i] = now_ms() - start;
    }
    qsort(times, TIMED, sizeof(double), compare_doubles);

    /* one timer read costs about as much as the tree itself, so also time 1000 calls in a loop
       (repeated 200 times) and divide: that is the better estimate of one call */
    double loop_start = now_ms();
    for (int rep = 0; rep < 200; rep++)
        for (int i = 0; i < TIMED; i++)
            sink += tree_predict(features + (size_t)i * N_FEATURES);
    double loop_mean = (now_ms() - loop_start) / (200.0 * TIMED);

    int mismatches = 0;
    for (int i = 0; i < N_IMAGES; i++)
        if (tree_predict(features + (size_t)i * N_FEATURES) != reference[i])
            mismatches++;

    printf("{\"mismatches_vs_sklearn\": %d, \"p50_ms\": %.6f, \"p95_ms\": %.6f, \"loop_mean_ms\": %.6f}\n",
           mismatches, times[TIMED / 2], times[(int)(TIMED * 0.95)], loop_mean);
    return 0;
}
