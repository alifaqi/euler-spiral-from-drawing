/* Shortest path through layers of osculating-circle candidates (thesis eq. 4.5).
   f: per node 11 doubles: r, Nx,Ny,Nz (centre = midpoint + r N), Bx,By,Bz, Tx,Ty,Tz, slope dz per unit projected length.
   off: first node of each layer (nl+1 entries); mid: xy of the midpoints; h: half projected segment lengths. */
#include <math.h>
#include <stdlib.h>
double freeform_dp(const double *f, const int *off, const double *mid, const double *h, int nl, double delta, int *path) {
    int tot = off[nl], *back = malloc(tot * sizeof(int)); double *cost = calloc(tot, sizeof(double));
    for (int l = 1; l < nl; l++) {
        int a0 = off[l-1], a1 = off[l]; double dx = mid[2*l] - mid[2*l-2], dy = mid[2*l+1] - mid[2*l-1];
        int n = a1 - a0; double *S = malloc(11 * n * sizeof(double));
        for (int k = 0; k < 11; k++) for (int i = 0; i < n; i++) S[k*n+i] = f[11*(a0+i)+k];
        #pragma omp parallel for
        for (int j = off[l]; j < off[l+1]; j++) {
            const double *q = f + 11*j; double w[n];
            #pragma omp simd
            for (int i = 0; i < n; i++) {
                double r = S[i], dz = h[l-1]*S[10*n+i] + h[l]*q[10];
                double cx = dx + q[0]*q[1] - r*S[n+i], cy = dy + q[0]*q[2] - r*S[2*n+i], cz = dz + q[0]*q[3] - r*S[3*n+i];
                double b = S[4*n+i]*q[4] + S[5*n+i]*q[5] + S[6*n+i]*q[6], t = S[7*n+i]*q[7] + S[8*n+i]*q[8] + S[9*n+i]*q[9];
                b = b > 1 ? 1 : b < -1 ? -1 : b; t = t > 1 ? 1 : t < -1 ? -1 : t;
                double A = acos(b), B = acos(t);
                w[i] = cost[a0+i] + delta*((q[0]-r)*(q[0]-r) + cx*cx + cy*cy + cz*cz) + (1-delta)*(A*A + B*B);
            }
            int m = 0; for (int i = 1; i < n; i++) if (w[i] < w[m]) m = i;
            cost[j] = w[m]; back[j] = a0 + m;
        }
        free(S);
    }
    int m = off[nl-1]; for (int j = m; j < tot; j++) if (cost[j] < cost[m]) m = j;
    double c = cost[m]; for (int l = nl-1; l >= 0; l--) { path[l] = m; if (l) m = back[m]; }
    free(back); free(cost); return c;
}
