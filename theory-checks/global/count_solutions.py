# Exhaustive finite-field count of ALL Euler-spiral germs with the same drawing germ (K0..K8), for special families.
# Extends theory/global_uniqueness.py: prescribed strata, plus the branch N_z=0 that the old search skipped.
import subprocess, sys, os, tempfile, sympy as sp
k,k1,t,t1,x,y,z,w=S=sp.symbols('k k1 t t1 x y z w')
D=lambda f: sp.expand(sp.diff(f,k)*k1+sp.diff(f,t)*t1+sp.diff(f,x)*k*y+sp.diff(f,y)*(-k*x+t*z)-sp.diff(f,z)*t*y+sp.diff(f,w)*w**3*x*k*y)
M=9; K=[k*z*w**3]
for i in range(M-1): K.append(sp.expand(w*D(K[-1])))
P=int(sys.argv[1]); N=int(sys.argv[2]); st=int(sys.argv[3]); mx=max(max(m) for f in K for m in sp.Poly(f,*S).monoms())+1
def code(f):
    return ''.join(f"r+=(ll){int(c)%P}*"+'%P*'.join([f"pw[{j}][{e}]" for j,e in enumerate(m) if e] or ['1'])+"%P;" for m,c in sp.Poly(f,*S).terms())
src=f'''#include <stdio.h>
#include <stdlib.h>
typedef long long ll; enum{{P={P},MX={mx},M={M}}}; static ll inv[P],sq[P];
static void pows(const ll*v,ll pw[8][MX]){{for(int j=0;j<8;j++){{pw[j][0]=1;for(int e=1;e<MX;e++)pw[j][e]=pw[j][e-1]*v[j]%P;}}}}
'''+''.join(f"static ll K{i}(ll pw[8][MX]){{ll r=0;{code(f)}return r%P;}}\n" for i,f in enumerate(K))+'static ll(*F[M])(ll[8][MX])={'+','.join(f'K{i}' for i in range(M))+'};\n'+'''
static void fill(ll*v,const ll*T){ll z=v[6],w=v[7],w2=w*w%P,w3=w2*w%P,pw[8][MX];
  v[0]=T[0]*inv[z*w3%P]%P;v[1]=v[3]=0;pows(v,pw);v[1]=(T[1]-K1(pw)+P)%P*inv[z*w3%P*w%P]%P;pows(v,pw);
  if(v[5])v[3]=(T[2]-K2(pw)+P)%P*inv[(P-v[0]*v[5]%P*w3%P*w2%P)%P]%P;}
static int test(ll*u,const ll*T,int from){ll p2[8][MX];pows(u,p2);for(int i=from;i<M;i++)if(F[i](p2)!=T[i])return 0;return 1;}
int main(){for(ll a=1;a<P;a++)for(ll b=1;b<P;b++)if(a*b%P==1)inv[a]=b;for(int i=0;i<P;i++)sq[i]=-1;for(ll a=0;a<P;a++)sq[a*a%P]=a;
  srand(11);int hist[64]={0},big=0;int st='''+str(st)+''';
  for(int n=0;n<'''+str(N)+''';){
    ll v[8],T[M],pw[8][MX];for(int j=0;j<6;j++)v[j]=1+rand()%(P-1);
    if(st==1)v[1]=v[3]=0;            /* helix */
    if(st==2)v[1]=0;                 /* constant curvature */
    if(st==3)v[3]=0;                 /* constant torsion */
    if(st==4)v[2]=v[3]=0;            /* flat clothoid, tilted */
    if(st==5)v[3]=v[1]*v[2]%P*inv[v[0]]%P; /* tau/kappa constant, generic view */
    if(st==6)v[1]=v[2]=v[3]=0;       /* tilted circle */
    if(st==7||st==8){v[5]=0;v[3]=v[1]*v[2]%P*inv[v[0]]%P;} /* tau/kappa constant, view along axis */
    ll z2=((1-v[4]*v[4]-v[5]*v[5])%P+P)%P,q=((1-v[4]*v[4])%P+P)%P;if(sq[z2]<=0||sq[q]<=0)continue;
    v[6]=sq[z2];v[7]=inv[sq[q]];
    if(st==7||st==8){v[2]=v[0]*v[4]%P*inv[v[6]]%P;v[3]=v[1]*v[4]%P*inv[v[6]]%P;if(st==8)v[1]=v[3]=0;}
    pows(v,pw);for(int i=0;i<M;i++)T[i]=F[i](pw);if(!T[0])continue;n++;
    int cnt=0;
    #pragma omp parallel for reduction(+:cnt) schedule(dynamic,4)
    for(int xx=0;xx<P;xx++){ll q=((1-(ll)xx*xx)%P+P)%P;if(sq[q]<=0)continue;ll w0=inv[sq[q]];
      for(int yy=0;yy<P;yy++){ll z2=((q-(ll)yy*yy)%P+P)%P;if(sq[z2]<=0)continue;
        for(int s=0;s<4;s++){ll zz=s&1?P-sq[z2]:sq[z2],ww=s&2?P-w0:w0;
          if(!yy){for(ll t=0;t<P;t++){ll u[8]={0,0,t,0,xx,0,zz,ww},p2[8][MX];fill(u,T);pows(u,p2);if(K2(p2)!=T[2])continue;
              for(ll q1=0;q1<P;q1++){u[3]=q1;cnt+=test(u,T,3);}}continue;}
          ll f[4],c[4];for(int j=0;j<4;j++){ll u[8]={0,0,j,0,xx,yy,zz,ww},p2[8][MX];fill(u,T);pows(u,p2);f[j]=(K3(p2)-T[3]+P)%P;}
          ll d1=f[1]-f[0],d2=f[2]-2*f[1]+f[0],d3=f[3]-3*f[2]+3*f[1]-f[0];
          c[0]=f[0];c[1]=((d1%P+P)*6-(d2%P+P)*3+(d3%P+P)*2)%P*inv[6]%P;c[2]=((d2%P+P)-(d3%P+P)+P)%P*inv[2]%P;c[3]=(d3%P+P)%P*inv[6]%P;
          c[1]=(c[1]+P)%P;c[2]=(c[2]+P)%P;
          for(ll t=0;t<P;t++)if((((c[3]*t+c[2])%P*t+c[1])%P*t+c[0])%P==0){ll u[8]={0,0,t,0,xx,yy,zz,ww};fill(u,T);cnt+=test(u,T,3);}
        }}}
    if(cnt>=63)big++;hist[cnt<63?cnt:63]++;}
  for(int i=0;i<64;i++)if(hist[i])printf("  %s%d solutions: %d instances\\n",i==63?">=":"",i,hist[i]);}
'''
f=os.path.join(tempfile.gettempdir(),f'gu{st}'); open(f+'.c','w').write(src); subprocess.check_call(['gcc','-O1','-march=native','-fopenmp',f+'.c','-o',f])
name=['generic','helix','constant curvature','constant torsion','flat clothoid tilted','tau/kappa constant, generic view','tilted circle','Euler spiral seen along axis','helix seen along axis'][st]
print(name,'p',P); print(subprocess.check_output([f]).decode(),end='')
