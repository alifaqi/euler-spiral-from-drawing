/* Same answers as a full scan of the 2023 dataset, but rows are sorted by the x of their first point, so only a slice is
   visited, and most of it is rejected from three of the 30 points. K is sorted, id0 gives the original row. */
#include <math.h>
static int lower(const float *K, int n, float v) { int a = 0, b = n; while (a < b) { int m = (a + b) / 2; if (K[6L*m] < v) a = m + 1; else b = m; } return a; }
/* K: first, middle and last point of every row. Writes the rows whose largest point distance is below T, with their mean squared
   distance; stops with -1 when more than cap are found. */
int below(const float *K, const int *id0, const float *D, int n, int nb, const float *q, float T, int *id, float *ms, int cap) {
    float t2 = T * T; int m = 0, h = 2 * (nb / 2), e = 2 * (nb - 1); const float k[6] = {q[0], q[1], q[h], q[h+1], q[e], q[e+1]};
    int c1 = lower(K, n, k[0] + T * 1.001f + 1e-6f);
    for (int c = lower(K, n, k[0] - T * 1.001f - 1e-6f); c < c1; c++) {
        const float *a = K + 6L * c; float x = (a[0]-k[0])*(a[0]-k[0]) + (a[1]-k[1])*(a[1]-k[1]), y = (a[2]-k[2])*(a[2]-k[2]) + (a[3]-k[3])*(a[3]-k[3]), z = (a[4]-k[4])*(a[4]-k[4]) + (a[5]-k[5])*(a[5]-k[5]);
        if ((x >= t2) | (y >= t2) | (z >= t2)) continue;
        const float *o = D + 2L * nb * id0[c]; float s = 0, w = 0;
        for (int i = 0; i < nb; i++) { float u = o[2*i]-q[2*i], v = o[2*i+1]-q[2*i+1], g = u*u + v*v; s += g; w = w > g ? w : g; }
        if (sqrtf(w) < T) { if (m == cap) return -1; id[m] = id0[c]; ms[m++] = s / nb; }
    }
    return m;
}
/* rows with mean squared distance <= lim */
int within(const float *K, const int *id0, const float *D, int n, int nb, const float *q, float lim, int *id, float *ms, int cap) {
    float L = lim * nb; int m = 0, h = 2 * (nb / 2), e = 2 * (nb - 1); const float k[6] = {q[0], q[1], q[h], q[h+1], q[e], q[e+1]};
    float w0 = sqrtf(L) * 1.001f + 1e-6f; int c1 = lower(K, n, k[0] + w0);
    for (int c = lower(K, n, k[0] - w0); c < c1; c++) {
        const float *a = K + 6L * c; float x = 0; for (int j = 0; j < 6; j++) x += (a[j]-k[j])*(a[j]-k[j]);
        if (x > L * 1.0001f) continue;
        const float *o = D + 2L * nb * id0[c]; float s = 0;
        for (int i = 0; i < nb; i++) { float u = o[2*i]-q[2*i], v = o[2*i+1]-q[2*i+1]; s += u*u + v*v; }
        if (s / nb <= lim) { if (m == cap) return -1; id[m] = id0[c]; ms[m++] = s / nb; }
    }
    return m;
}
