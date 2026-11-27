// shamrock: exhaustive search over the chains of N spins on a ring, for N = 37, ..., 40. The energy of a chain s is the
// sum of the absolute values of its discrete Fourier transform, which is the trace norm Tr|S| of the circulant sign matrix S.
// For each N the program finds the biggest energy, the number of chains attaining it, one such chain, and the density of
// states. We fix s_0 = +1 (global sign), and for N even s_1 = +1 too (multiplication by (-1)^j shifts the spectrum).
// Compile: cc -O3 -o shamrock shamrock.c -lpthread -lm      Run: ./shamrock      Output: folder shamrock_output
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>
#define NAME "shamrock"
#define WORKERS 4
#define PREFIX 8
#define BINS 400
#define MAXN 64
static int N, first, half, freebits; static double C[MAXN][MAXN], S[MAXN][MAXN], scale; static int nexttask; static time_t t0;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
typedef struct { double best; uint64_t count; uint64_t arg; uint64_t hist[BINS]; } result;
static result total;
static void transform(const int *s, double *re, double *im) {
    for (int k = 0; k <= half; k++) { double a = 0, b = 0; for (int j = 0; j < N; j++) { a += s[j] * C[j][k]; b += s[j] * S[j][k]; } re[k] = a; im[k] = b; }
}
static void *worker(void *arg) {
    result *r = calloc(1, sizeof(result)); double re[MAXN], im[MAXN], w[MAXN]; int s[MAXN];
    for (int k = 0; k <= half; k++) w[k] = 2; w[0] = 1; if (N % 2 == 0) w[half] = 1;
    for (;;) {
        pthread_mutex_lock(&lock); int task = nexttask++; pthread_mutex_unlock(&lock);
        if (task >= (1 << PREFIX)) break;
        int low = freebits - PREFIX; uint64_t steps = 1ULL << low, gray = 0;
        for (int j = 0; j < N; j++) s[j] = 1;
        for (int b = 0; b < PREFIX; b++) if ((task >> b) & 1) s[first + low + b] = -1;
        transform(s, re, im);
        for (uint64_t i = 0;; ) {
            double e = 0;
            for (int k = 0; k <= half; k++) e += w[k] * sqrt(re[k] * re[k] + im[k] * im[k]);
            int bin = (int)(e * scale); if (bin >= BINS) bin = BINS - 1; r->hist[bin]++;
            if (e > r->best - 1e-6) {
                if (e > r->best + 1e-6) { r->best = e; r->count = 0; r->arg = gray | ((uint64_t)task << low); }
                r->count++;
            }
            if (++i == steps) break;
            int j = __builtin_ctzll(i); gray ^= 1ULL << j; j += first; double f = -2.0 * s[j]; s[j] = -s[j];
            if ((i & 0xFFFF) == 0) transform(s, re, im);
            else for (int k = 0; k <= half; k++) { re[k] += f * C[j][k]; im[k] += f * S[j][k]; }
        }
        pthread_mutex_lock(&lock);
        if (r->best > total.best + 1e-6) { total.best = r->best; total.count = 0; total.arg = r->arg; }
        if (r->best > total.best - 1e-6) total.count += r->count;
        for (int b = 0; b < BINS; b++) { total.hist[b] += r->hist[b]; r->hist[b] = 0; }
        r->best = 0; r->count = 0;
        if ((task & 15) == 15 || low < 24) { printf(NAME ": N = %d, block %d of %d done, %ld seconds\n", N, task + 1, 1 << PREFIX, (long)(time(NULL) - t0)); fflush(stdout); }
        pthread_mutex_unlock(&lock);
    }
    free(r); return NULL;
}
int main(int argc, char **argv) {
    int a = argc > 1 ? atoi(argv[1]) : 37, b = argc > 2 ? atoi(argv[2]) : 40; char path[256]; mkdir(NAME "_output", 0755); t0 = time(NULL);
    for (N = a; N <= b; N++) {
        first = N % 2 ? 1 : 2; half = N / 2; freebits = N - first; scale = BINS / pow(N, 1.5); nexttask = 0; memset(&total, 0, sizeof(total));
        for (int j = 0; j < N; j++) for (int k = 0; k <= half; k++) { C[j][k] = cos(2 * M_PI * j * k / N); S[j][k] = sin(2 * M_PI * j * k / N); }
        pthread_t th[WORKERS];
        for (int i = 0; i < WORKERS; i++) pthread_create(&th[i], NULL, worker, NULL);
        for (int i = 0; i < WORKERS; i++) pthread_join(th[i], NULL);
        int mult = N % 2 ? 2 : 4; snprintf(path, sizeof(path), NAME "_output/" NAME "_N%d.txt", N); FILE *f = fopen(path, "w");
        fprintf(f, "N = %d\nenergy = %.9f\nratio = %.9f\nstates = %llu\nchain = ", N, total.best, total.best / pow(N, 1.5), (unsigned long long)(mult * total.count));
        for (int j = 0; j < N; j++) fputc(j < first ? '+' : (((total.arg >> (j - first)) & 1) ? '-' : '+'), f);
        fprintf(f, "\nseconds = %ld\nhistogram of energy / N^1.5 in %d bins on [0,1], counts to be multiplied by %d:\n", (long)(time(NULL) - t0), BINS, mult);
        for (int i = 0; i < BINS; i++) fprintf(f, "%llu\n", (unsigned long long)total.hist[i]);
        fclose(f); printf(NAME ": N = %d finished, energy %.6f, %llu states, %ld seconds\n", N, total.best, (unsigned long long)(mult * total.count), (long)(time(NULL) - t0)); fflush(stdout);
    }
    return 0;
}
