/* Core of the piecewise 3D Euler spiral reconstruction.
 *
 * Model: curvature k(s) and torsion t(s) are continuous and piecewise linear in
 * normalised arc length s in [0,1]. The Frenet frame F=[T N B] obeys F' = F W(k,t);
 * it is integrated with 4th-order Magnus half steps, positions with Simpson's rule.
 * Parameters for M segments (np = 3M+9):
 *   k[M+1], t[M+1], logw[M] (segment lengths), logL, q[4] (initial frame), ox, oy
 * k and t are for a curve of unit length; the physical values are k/L and t/L.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NS 128            /* integration steps */
#define MAXP 64
#define MAXK 512
typedef double d;
static void expmul(const d F[9], d wx, d wy, d wz, d G[9]){ /* G = F exp([w]x) */
  d a2=wx*wx+wy*wy+wz*wz,a=sqrt(a2),A,B;
  if(a<1e-4){A=1-a2/6;B=0.5-a2/24;}else{A=sin(a)/a;B=(1-cos(a))/a2;}
  d E[9]={1-B*(wy*wy+wz*wz),B*wx*wy-A*wz,B*wx*wz+A*wy,
          B*wx*wy+A*wz,1-B*(wx*wx+wz*wz),B*wy*wz-A*wx,
          B*wx*wz-A*wy,B*wy*wz+A*wx,1-B*(wx*wx+wy*wy)};
  for(int i=0;i<3;i++)for(int j=0;j<3;j++)
    G[3*i+j]=F[3*i]*E[j]+F[3*i+1]*E[3+j]+F[3*i+2]*E[6+j];
}
/* one Magnus-4 step of length h, (k,t) linear from (k0,t0) to (k1,t1) */
static void mstep(const d F[9], d h, d k0,d t0,d k1,d t1,d G[9]){
  const d c=0.21132486540518713;
  d ka=k0+c*(k1-k0),ta=t0+c*(t1-t0),kb=k1-c*(k1-k0),tb=t1-c*(t1-t0);
  /* body vector (t,0,k); [a1,a2] -> a1 x a2 = (0, ka*tb-ta*kb, 0) */
  expmul(F,0.5*h*(ta+tb),0.14433756729740643*h*h*(ka*tb-ta*kb),0.5*h*(ka+kb),G);
}
static void q2F(const d*q,d F[9]){
  d n=1/sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]),w=q[0]*n,x=q[1]*n,y=q[2]*n,z=q[3]*n;
  F[0]=1-2*(y*y+z*z);F[1]=2*(x*y-w*z);F[2]=2*(x*z+w*y);
  F[3]=2*(x*y+w*z);F[4]=1-2*(x*x+z*z);F[5]=2*(y*z-w*x);
  F[6]=2*(x*z-w*y);F[7]=2*(y*z+w*x);F[8]=1-2*(x*x+y*y);
}
/* integrate on ns steps placed so that knots coincide with step ends.
 * out: S[ns+1], X[3(ns+1)], T[3(ns+1)], Tm[3ns] (mid tangents), and if not NULL
 * kt[2(ns+1)] and N[2(ns+1)] (curvature times normal, xy part) */
static d PRIOR=0;  /* noise std / prior std of k,t: turns the fit into a MAP estimate */
static d PT=0;            /* same for the position of each point along the curve (length fraction) */
static d PL=0,PL0=0;     /* same for log(3D length / projected length) */
void set_prior(d v,d l,d l0,d t){PT=t;PRIOR=v;PL=l;PL0=l0;}
static int FLAT=0;         /* 1: torsion and tilt stay at their starting value 0 (flat curves only) */
void set_flat(int f){FLAT=f;}
static int integrate(const d*p,int M,int ns,d*S,d*X,d*T,d*Tm,d*kt,d*N){
  const d*k=p,*t=p+M+1,*lw=p+2*M+2; d L=exp(p[3*M+2]);
  d w[32],sum=0;int n[32],tot=0;
  for(int i=0;i<M;i++){w[i]=exp(lw[i]);sum+=w[i];}
  for(int i=0;i<M;i++){w[i]/=sum;n[i]=ns/M;tot+=n[i];}   /* fixed split keeps residuals smooth */
  n[M-1]+=ns-tot;
  d F[9],G[9];q2F(p+3*M+3,F);
  d x[3]={p[3*M+7],p[3*M+8],0},s=0;int c=0;
  S[0]=0;for(int a=0;a<3;a++){X[a]=x[a];T[a]=F[3*a];}
  if(kt){kt[0]=k[0];kt[1]=t[0];}
  if(N){N[0]=k[0]*F[1];N[1]=k[0]*F[4];}
  for(int i=0;i<M;i++){d h=w[i]/n[i];
    for(int j=0;j<n[i];j++){
      d u0=(d)j/n[i],um=(j+0.5)/n[i],u1=(j+1.0)/n[i];
      d k0=k[i]+u0*(k[i+1]-k[i]),km=k[i]+um*(k[i+1]-k[i]),k1=k[i]+u1*(k[i+1]-k[i]);
      d t0=t[i]+u0*(t[i+1]-t[i]),tm=t[i]+um*(t[i+1]-t[i]),t1=t[i]+u1*(t[i+1]-t[i]);
      mstep(F,h/2,k0,t0,km,tm,G);
      d Ta[3]={F[0],F[3],F[6]};
      mstep(G,h/2,km,tm,k1,t1,F);
      s+=h;c++;S[c]=s;
      for(int a=0;a<3;a++){Tm[3*(c-1)+a]=G[3*a];
        x[a]+=L*h/6*(Ta[a]+4*G[3*a]+F[3*a]);X[3*c+a]=x[a];T[3*c+a]=F[3*a];}
      if(kt){kt[2*c]=k1;kt[2*c+1]=t1;}
      if(N){N[2*c]=k1*F[1];N[2*c+1]=k1*F[4];}
    }}
  return c;
}
void curve3d(const d*p,int M,int ns,d*S,d*X,d*T,d*kt){d*Tm=malloc(3*ns*sizeof(d));integrate(p,M,ns,S,X,T,Tm,kt,0);free(Tm);}

/* Projected curve on step j as a quintic in f in [0,1] matching position, tangent and
 * curvature at both ends: c[0..5] for x, c[6..11] for y. */
static void quintic(const d*S,const d*X,const d*T,const d*N,d L,int j,d*c){
  d h=(S[j+1]-S[j])*L,g=(S[j+1]-S[j])*h;
  for(int q=0;q<2;q++,c+=6){
    d a=h*T[3*j+q],b=g*N[2*j+q]/2,A=X[3*j+3+q]-X[3*j+q]-a-b,B=h*T[3*j+3+q]-a-2*b,C=g*N[2*j+2+q]-2*b;
    c[0]=X[3*j+q];c[1]=a;c[2]=b;c[3]=10*A-4*B+C/2;c[4]=-15*A+7*B-C;c[5]=6*A-3*B+C/2;}
}
static void at(const d*c,d f,d*o,d*v,d*a){   /* position, first and second derivative in f */
  for(int q=0;q<2;q++,c+=6){
    o[q]=c[0]+f*(c[1]+f*(c[2]+f*(c[3]+f*(c[4]+f*c[5]))));
    v[q]=c[1]+f*(2*c[2]+f*(3*c[3]+f*(4*c[4]+f*5*c[5])));
    a[q]=2*c[2]+f*(6*c[3]+f*(12*c[4]+f*20*c[5]));}
}
/* Bernstein coefficients on [0,1] of g(f) = (Q-o(f)).o'(f), degree 9, for the quintic of step j. g > 0 where the
 * distance to Q decreases. The end values use the node data, so neighbouring steps agree on the sign at their node. */
static void slope(const d*S,const d*X,const d*T,const d*N,d L,int j,const d*Q,d*g){
  static const d b5[6]={1,5,10,10,5,1},b4[5]={1,4,6,4,1},b9[10]={1,9,36,84,126,126,84,36,9,1};
  d h=(S[j+1]-S[j])*L,k=(S[j+1]-S[j])*h;
  for(int i=0;i<10;i++)g[i]=0;
  for(int q=0;q<2;q++){
    d x0=X[3*j+q]-Q[q],x1=X[3*j+3+q]-Q[q],v0=h*T[3*j+q],v1=h*T[3*j+3+q],a0=k*N[2*j+q],a1=k*N[2*j+2+q];
    d P[6]={x0,x0+v0/5,x0+2*v0/5+a0/20,x1-2*v1/5+a1/20,x1-v1/5,x1};
    d V[5]={v0,5*(P[2]-P[1]),5*(P[3]-P[2]),5*(P[4]-P[3]),v1};
    for(int a=0;a<6;a++)for(int b=0;b<5;b++)g[a+b]-=P[a]*b5[a]*V[b]*b4[b];}
  for(int i=0;i<10;i++)g[i]/=b9[i];
}
/* All local minima in f of the distance from Q to one step: the roots where g goes from + to -. The number of sign changes
 * of the Bernstein coefficients bounds the number of roots, and is exact when it is 0 or 1; otherwise the interval is halved.
 * A single root is then found by Newton steps that never leave its bracket. Returns their number (at most 5). */
static int minima(const d*c,const d*Q,const d*g,d lo,d hi,d*out,int n){
  int ch=0;d last=0;
  for(int i=0;i<10;i++)if(g[i]!=0){if(last*g[i]<0)ch++;last=g[i];}
  if(ch==0||n>=5)return n;
  if(ch==1){
    if(last>0)return n;                                  /* - to +: a maximum */
    d f=(lo+hi)/2;
    for(int it=0;it<60;it++){
      d o[2],v[2],a[2];at(c,f,o,v,a);d ex=Q[0]-o[0],ey=Q[1]-o[1],G=ex*v[0]+ey*v[1],H=v[0]*v[0]+v[1]*v[1]-ex*a[0]-ey*a[1];
      if(G>0)lo=f;else hi=f;
      d x=H>0?f+G/H:lo-1;
      if(!(x>lo&&x<hi))x=(lo+hi)/2;
      d e=fabs(x-f);f=x;if(e<1e-12)break;}
    out[n]=f;return n+1;}
  if(hi-lo<1e-9){out[n]=(lo+hi)/2;return n+1;}           /* roots that coincide */
  d l[10],r[10];memcpy(r,g,sizeof r);l[0]=r[0];
  for(int k=1;k<10;k++){for(int i=0;i<10-k;i++)r[i]=(r[i]+r[i+1])/2;l[k]=r[0];}
  d m=(lo+hi)/2;n=minima(c,Q,l,lo,m,out,n);
  /* the root may be the midpoint itself */
  if(l[9]==0&&l[8]>0&&r[1]<0&&n<5)out[n++]=m;
  return minima(c,Q,r,m,hi,out,n);
}
int step_minima(const d*S,const d*X,const d*T,const d*N,d L,const d*Q,d*out){   /* for the tests: one step, S[2],X[6],T[6],N[4] */
  d c[12],g[10];quintic(S,X,T,N,L,0,c);slope(S,X,T,N,L,0,Q,g);return minima(c,Q,g,0,1,out,0);}
/* mode 0: points matched at equal fractions of projected length, 2K residuals.
 * mode 1: signed normal distance of each input point to the projected curve, plus
 *         tangential residuals at both ends (K+2 residuals).
 * frac = part of the input used (prefix fits). u[K]: input length fractions. */
static int residual(const d*p,int M,const d*Q,const d*u,int K,int mode,d*r){
  static __thread d W[MAXK],S[NS+1],X[3*NS+3],T[3*NS+3],Tm[3*NS],U[NS+1],N[2*NS+2],D[NS+1];
  integrate(p,M,NS,S,X,T,Tm,0,N); d L=exp(p[3*M+2]);
  U[0]=0;for(int j=0;j<NS;j++){d a=hypot(T[3*j],T[3*j+1]),b=hypot(Tm[3*j],Tm[3*j+1]),c=hypot(T[3*j+3],T[3*j+4]);
    U[j+1]=U[j]+(S[j+1]-S[j])*L*(a+4*b+c)/6;}
  if(!(U[NS]>1e-9)||!isfinite(U[NS]))return -1;
  int j=0,m=0;
  for(int i=0;i<K;i++){
    d g=u[i]*U[NS];while(j<NS-1&&U[j+1]<g)j++;
    d f=(g-U[j])/(U[j+1]-U[j]+1e-300);if(f<0)f=0;if(f>1)f=1;
    /* invert U(s) inside the step: quadratic speed model, 2 Newton steps */
    d v0=hypot(T[3*j],T[3*j+1]),vm=hypot(Tm[3*j],Tm[3*j+1]),v1=hypot(T[3*j+3],T[3*j+4]),hL=(S[j+1]-S[j])*L;
    d A=v0,B=-3*v0+4*vm-v1,C=2*v0-4*vm+2*v1;
    for(int it=0;it<2;it++){d v=A+f*(B+f*C);if(v<1e-3)break;d e=hL*f*(A+f*(B/2+f*C/3))-(g-U[j]);f-=e/(hL*v);if(f<0)f=0;if(f>1)f=1;}
    d o[2],co[12];
    if(mode==0){d v[2],a[2];quintic(S,X,T,N,L,j,co);at(co,f,o,v,a);r[m++]=o[0]-Q[2*i];r[m++]=o[1]-Q[2*i+1];}
    else{
      /* Candidates are all local minima of the distance to the projected curve within NS/10 steps of the current
       * match, and the ends of this window where the distance still decreases outwards; the window keeps points at a
       * crossing on their own branch. The candidate with the smallest score is used: squared distance + (PT * shift
       * along the drawing)^2. A step is skipped only if a lower bound of its score is no better than the best score: a
       * step of length h whose ends are at distances D0, D1 contains no point closer than
       * (D0+D1-h)/2, and its shift is at least that of its nearer end (0 if it contains the match). */
      int lo=j-NS/10,hi=j+NS/10,b=j;if(lo<0)lo=0;if(hi>NS)hi=NS;d bd=1e300,cost=1e300,val=0;W[i]=0;
      for(int c=lo;c<=hi;c++){D[c]=hypot(X[3*c]-Q[2*i],X[3*c+1]-Q[2*i+1]);if(D[c]<bd){bd=D[c];b=c;}}
      if(b==hi)b--;
      for(int c=lo-1;c<=hi;c++){
        int e=c<lo?b:c;if((e==b&&c>=lo)||(e==hi&&cost<1e300))continue;   /* start next to the nearest node */
        d ff[7],G[10];int n=0;
        if(e==hi){e=b;ff[n++]=D[b]<=D[b+1]?0:1;quintic(S,X,T,N,L,e,co);}   /* no minimum (rounding): the nearest node */
        else{
          d h=(S[e+1]-S[e])*L,low=(D[e]+D[e+1]-h)/2,off=(g<U[e]?U[e]-g:g>U[e+1]?g-U[e+1]:0)/U[NS];
          if(low<0)low=0;
          if(low*low+PT*PT*off*off>=cost)continue;
          quintic(S,X,T,N,L,e,co);slope(S,X,T,N,L,e,Q+2*i,G);n=minima(co,Q+2*i,G,0,1,ff,0);
          if(e==lo&&G[0]<=0)ff[n++]=0;
          if(e==hi-1&&G[9]>=0)ff[n++]=1;}
        for(int w=0;w<n;w++){
          d v[2],a[2];at(co,ff[w],o,v,a);d ex=Q[2*i]-o[0],ey=Q[2*i+1]-o[1],sh=(U[e]+ff[w]*(U[e+1]-U[e])-g)/U[NS],sc=ex*ex+ey*ey+PT*PT*sh*sh;
          if(sc<cost){cost=sc;W[i]=sh;val=(ey*v[0]-ex*v[1])/(hypot(v[0],v[1])+1e-300);}
        }}
      r[m++]=val;
      if(i==0||i==K-1){int e=i?NS:0;d ex=T[3*e],ey=T[3*e+1],en=hypot(ex,ey)+1e-12;
        r[m++]=((Q[2*i]-X[3*e])*ex+(Q[2*i+1]-X[3*e+1])*ey)/en;}
    }
  }
  if(mode)for(int i=0;i<K;i++)r[m++]=PT*W[i];
  /* weak priors: keep |k|,|t| finite, segment lengths balanced */
  for(int i=0;i<2*M+2;i++){d a=fabs(p[i])-60;r[m++]=(a>0?copysign(1e-2*a,p[i]):0)+PRIOR*p[i];}
  d mw=0;for(int i=0;i<M;i++)mw+=p[2*M+2+i]/M;
  for(int i=0;i<M;i++){d a=fabs(p[2*M+2+i]-mw)-1.5;r[m++]=a>0?1e-1*a:0;}
  r[m++]=1e-3*mw;r[m++]=PL*(p[3*M+2]-PL0);
  return m;
}
int residuals(const d*p,int M,const d*Q,const d*u,int K,int mode,d*r){return residual(p,M,Q,u,K,mode,r);}
static int chol(d*A,d*b,int n){
  for(int i=0;i<n;i++){for(int j=0;j<=i;j++){d s=A[i*n+j];for(int k=0;k<j;k++)s-=A[i*n+k]*A[j*n+k];
      if(i==j){if(s<=0)return 0;A[i*n+i]=sqrt(s);}else A[i*n+j]=s/A[j*n+j];}}
  for(int i=0;i<n;i++){d s=b[i];for(int k=0;k<i;k++)s-=A[i*n+k]*b[k];b[i]=s/A[i*n+i];}
  for(int i=n-1;i>=0;i--){d s=b[i];for(int k=i+1;k<n;k++)s-=A[k*n+i]*b[k];b[i]=s/A[i*n+i];}
  return 1;
}
/* Levenberg-Marquardt. Q must be scaled to unit total length. Returns data RMS. */
d fit(d*p,int M,const d*Q,const d*u,int K,int mode,int iters){
  int np=3*M+9,mr=2*MAXK+MAXP+4;d*r=malloc(sizeof(d)*mr*(np+2)),*r2=r+mr,*J=r+2*mr;
  d A[MAXP*MAXP],g[MAXP],B[MAXP*MAXP],dx[MAXP],pn[MAXP];
  int m=residual(p,M,Q,u,K,mode,r);d lam=1e-3,c=0;if(m<0){free(r);return 1e9;}
  for(int i=0;i<m;i++)c+=r[i]*r[i];
  for(int it=0;it<iters;it++){
    for(int a=0;a<np;a++){d h=1e-6*(1+fabs(p[a])),o=p[a];
      if(FLAT&&((a>M&&a<2*M+2)||a==3*M+4||a==3*M+5)){memset(J+a*mr,0,m*sizeof(d));continue;}
      p[a]=o+h;
      if(residual(p,M,Q,u,K,mode,r2)<0){free(r);p[a]=o;return 1e9;}
      p[a]=o;d*Ja=J+a*mr;for(int i=0;i<m;i++)Ja[i]=(r2[i]-r[i])/h;}
    for(int a=0;a<np;a++){const d*Ja=J+a*mr;d s=0;for(int i=0;i<m;i++)s+=Ja[i]*r[i];g[a]=-s;
      for(int b=0;b<=a;b++){const d*Jb=J+b*mr;s=0;for(int i=0;i<m;i++)s+=Ja[i]*Jb[i];A[a*np+b]=A[b*np+a]=s;}}
    int ok=0;d cn=c;
    for(int tr=0;tr<10;tr++){
      memcpy(B,A,sizeof(d)*np*np);for(int a=0;a<np;a++){B[a*np+a]+=lam*(A[a*np+a]+1e-9)+1e-15;dx[a]=g[a];}
      if(chol(B,dx,np)){for(int a=0;a<np;a++)pn[a]=p[a]+dx[a];
        if(residual(pn,M,Q,u,K,mode,r2)>0){cn=0;for(int i=0;i<m;i++)cn+=r2[i]*r2[i];if(cn<c){ok=1;break;}}}
      lam*=6;}
    if(!ok)break;
    memcpy(p,pn,sizeof(d)*np);memcpy(r,r2,sizeof(d)*m);
    d*q=p+3*M+3,n=1/sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);for(int a=0;a<4;a++)q[a]*=n;
    int stop=(c-cn)<1e-7*c||cn<1e-18;c=cn;lam=lam*0.2>1e-12?lam*0.2:1e-12;if(stop&&it>3)break;
  }
  int nd=mode?K+2:2*K;d s=0;for(int i=0;i<nd;i++)s+=r[i]*r[i];
  free(r);return sqrt(s/K);
}
void fit_many(d*P,int cnt,int M,const d*Q,const d*u,int K,int mode,int iters,d*rms){
  int np=3*M+9;
  #pragma omp parallel for schedule(dynamic,1)
  for(int i=0;i<cnt;i++)rms[i]=fit(P+(long)i*np,M,Q,u,K,mode,iters);
}
/* project M=1 curves and resample at nb equal fractions of projected length */
void library(const d*P,int cnt,int nb,float*out){
  #pragma omp parallel for schedule(static)
  for(int c=0;c<cnt;c++){enum{n=64};d S[n+1],X[3*n+3],T[3*n+3],Tm[3*n],U[n+1];
    integrate(P+(long)c*12,1,n,S,X,T,Tm,0,0);U[0]=0;
    for(int j=0;j<n;j++)U[j+1]=U[j]+hypot(X[3*j+3]-X[3*j],X[3*j+4]-X[3*j+1]);
    int j=0;d mx=0,my=0;float*o=out+(long)c*2*nb;
    for(int i=0;i<nb;i++){d g=U[n]*i/(nb-1);while(j<n-1&&U[j+1]<g)j++;d f=(g-U[j])/(U[j+1]-U[j]+1e-300);if(f>1)f=1;
      d x=X[3*j]+f*(X[3*j+3]-X[3*j]),y=X[3*j+1]+f*(X[3*j+4]-X[3*j+1]);o[2*i]=x/U[n];o[2*i+1]=y/U[n];mx+=o[2*i];my+=o[2*i+1];}
    for(int i=0;i<nb;i++){o[2*i]-=mx/nb;o[2*i+1]-=my/nb;}}
}
/* baseline helper: max and mean-square pointwise distance of each entry to a query */
void scan(const float*D,int cnt,int nb,const float*q,float*mx,float*ms){
  #pragma omp parallel for schedule(static)
  for(int c=0;c<cnt;c++){const float*o=D+(long)c*2*nb;float s=0,m=0;
    for(int i=0;i<nb;i++){float a=o[2*i]-q[2*i],b=o[2*i+1]-q[2*i+1],e=a*a+b*b;s+=e;m=m>e?m:e;}
    ms[c]=s/nb;mx[c]=sqrtf(m);}
}
