/* rows of the 2023 dataset whose discrete Frechet distance to q is below T; K as in scan_fast.c */
#include <math.h>
int below_frechet(const float *K, const int *id0, const float *D, int n, int nb, const float *q, float T, int *id, float *fd) {
    float t2 = T * T, e2x = q[2*nb-2], e2y = q[2*nb-1]; int m = 0, a = 0, b = n;
    while (a < b) { int c = (a + b) / 2; if (K[6L*c] < q[0] - T) a = c + 1; else b = c; }
    for (int c = a; c < n && K[6L*c] <= q[0] + T; c++) {
        const float *k = K + 6L * c, *o;
        if ((k[0]-q[0])*(k[0]-q[0]) + (k[1]-q[1])*(k[1]-q[1]) >= t2 || (k[4]-e2x)*(k[4]-e2x) + (k[5]-e2y)*(k[5]-e2y) >= t2) continue;   /* first and last points are paired */
        float r[64]; o = D + 2L * nb * id0[c]; int dead = 0;
        for (int i = 0; i < nb && !dead; i++) { float diag = 0; dead = 1;
            for (int j = 0; j < nb; j++) { float u = o[2*i]-q[2*j], v = o[2*i+1]-q[2*j+1], d = u*u + v*v, best;
                if (i == 0) best = j ? r[j-1] : 0; else { float up = r[j]; best = up; if (j) { if (r[j-1] < best) best = r[j-1]; if (diag < best) best = diag; } diag = up; }
                r[j] = d > best ? d : best; if (r[j] < t2) dead = 0; } }
        if (!dead && r[nb-1] < t2) { id[m] = id0[c]; fd[m++] = sqrtf(r[nb-1]); }
    }
    return m;
}
