"""Topological entropy h of the Henon map H(x,y)=(1+y-1.4x^2, 0.3x) on its set K of bounded orbits: a rigorous enclosure.

Coordinates: x_{i+1}=1-a x_i^2+b x_{i-1}, state (x_i,x_{i-1}), H(x,y)=(1-a x^2+b y, x), a=7/5, b=3/10.
Method (proofs in README.md): a finite "tower" of strips around arcs of the unstable curve of the fixed point p0, cut at the folds by leaves of
W^s(p0).  Each strip is mapped over the strips of its children; at a fold there are two legs and one strip around the fold, which is covered twice.
   lower bound: h >= log rho(graph of the legs)            (each bi-infinite walk is shadowed by one real orbit, finite-to-one)
   upper bound: h <= log rho(graph of the legs + 2 x fold edges)   (a walk with C fold edges has at most 2^C complex shadowing orbits)
PART 1 makes the tower (data only), PART 2 charts and bounds on discs, PART 3 the defects of the edges, PART 4 the inequalities of an edge,
PART 5 searches the radii (data only), PART 6 checks all conditions, PART 7 computes the two spectral radii.
Only if every CHECK is ok the interval is printed.
Rounding: sums of non-negative terms have relative errors <1e-12, covered by factors 1+1e-9 in the final comparisons; every difference that can
cancel carries an explicit absolute bound of its rounding error (eV, PE0, PE1, PE2, PN, PV, TBR, ex, pc, pr, ...).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[_v]="1"
import sys,time,json,zlib,base64,itertools
import numpy as np
from mpmath import iv
np.seterr(all='ignore')
T_START=time.time()
import resource
def log(*q): print('%6.1fs %5.0fMB '%(time.time()-T_START,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 2**10)),*q,flush=True)
class Fail(Exception): pass
def need_(cond,msg):
    if not cond: raise Fail(msg)
a=1.4;b=0.3
# =====================================================================================================================
# PART 1. The tower (data only: nothing in this part has to be right, everything that is used later is checked in PART 2-5)
# =====================================================================================================================
W0=1e-10;DEG=42                                 # W0: width of the folds at which two fold classes are identified; DEG: degree of the arcs
WF=.2*W0;AMAX=150;DT=4*np.sqrt(W0);CF=8.;ND=DEG+1
xs=(-(1-b)+np.sqrt((1-b)**2+4*a))/(2*a); lam=-a*xs-np.sqrt((a*xs)**2+b); rs0=-a*xs+np.sqrt((a*xs)**2+b)
def _cs(m):                                     # cos(pi m/(2 ND)) with exact reduction of the integer m
    m=m%(4*ND); m=min(m,4*ND-m); sg=1.0
    if m>ND: m=2*ND-m; sg=-1.0
    return sg*(np.cos(np.pi*m/(2*ND)) if 2*m<=ND else np.sin(np.pi*(ND-m)/(2*ND)))
V2C=np.array([[(2-(k==0))/ND*_cs(k*(2*j+1)) for k in range(ND)] for j in range(ND)]); TAU=np.array([_cs(2*j+1) for j in range(ND)])
DM=np.zeros((ND,ND))                            # coefficients of the derivative (Chebyshev basis): (C@DM)
for k in range(1,ND):
    for j in range(k-1,-1,-2): DM[k,j]=2*k if j>0 else k
GR=np.sort(np.concatenate([[-1.,1.],np.cos(np.pi*(np.arange(39)+.5)/39)])); GV=np.cos(np.arange(ND)[:,None]*np.arccos(np.clip(GR,-1,1))[None,:])
def ev(C,t):                                    # Clenshaw
    t2=2*t; u=np.zeros_like(t); v=C[...,-1]+0*t
    for j in range(C.shape[-1]-2,0,-1): u,v=v,t2*v-u+C[...,j]
    return t*v-u+C[...,0]
def choprel(C,sc):
    k=np.maximum.accumulate((np.abs(C)>sc[:,None])[:,::-1],axis=1)[:,::-1]; k[:,0]=True; return np.where(k,C,0.)
def stab(x,y,n=14):                             # (1/slope) of the stable direction from n forward steps
    o=[]
    for i in range(n): o.append(x); x,y=np.clip(1-a*x*x+b*y,-3,3),x
    r=np.full_like(x,0.1)
    for v in reversed(o): q=2*a*v+r; r=b/np.where(np.abs(q)<1e-9,1e-9,q)
    return r
def _leaf0():                                   # local stable manifold of p0 as a polynomial x=L0(y)
    y=1.45*np.cos(np.pi*(np.arange(24)+.5)/24); z=np.full((40,24),xs); z[0]=y
    for it in range(400):
        for i in range(1,39): z[i]=np.sqrt(np.maximum((1+b*z[i-1]-z[i+1])/a,0))
    return np.polynomial.chebyshev.Chebyshev.fit(y,z[1],20,domain=[-1.45,1.45]).convert(kind=np.polynomial.Polynomial).coef[::-1]
L0=[float(v) for v in _leaf0()]
def side0(x,y):
    r=0.0
    for c in L0: r=r*y+c
    return x-r
def newleaf(x1,x0,sgn,w,rat,Hmax=130):          # a leaf of W^s(p0) at distance between w and rat*w from (x1,x0)
    lo=x1+sgn*w; hi=x1+sgn*rat*w; px,py=lo,x0; qx,qy=hi,x0
    for j in range(1,Hmax):
        f=side0(px,py); g=side0(qx,qy)
        if f*g<0:
            if j<4: return None
            l,h=0.0,1.0
            for it in range(64):
                m=.5*(l+h); x,y=lo+(hi-lo)*m,x0
                for i in range(j-1): x,y=1-a*x*x+b*y,x
                if side0(x,y)*f>0: l=m
                else: h=m
            m=.5*(l+h); x,y=lo+(hi-lo)*m,x0; ox=[y,x]
            for i in range(j+4): x,y=1-a*x*x+b*y,x; ox.append(x)
            for rep_ in range(4):
                k=[0.0]*(len(ox)+1); c_=[0.0]*(len(ox)+1); big_=0.; r=0.0;dr=0.0
                for cc_ in L0: dr=dr*ox[j-1]+r; r=r*ox[j-1]+cc_
                k[j]=dr; c_[j]=r-ox[j]
                for i in range(j-1,0,-1):
                    res=1-a*ox[i]*ox[i]+b*ox[i-1]-ox[i+1]; q_=2*a*ox[i]+k[i+1]; k[i]=b/q_; c_[i]=(res-c_[i+1])/q_
                d=0.0
                for i in range(1,j+1): d=k[i]*d+c_[i]; ox[i]+=d; big_=max(big_,abs(d))
                if big_<1e-15: break
            for i in range(j+1,len(ox)): ox[i]=rs0*(ox[i-1]-xs)+xs
            k=[0.0]*(len(ox)+1); k[len(ox)]=rs0
            for i in range(len(ox)-1,0,-1): k[i]=b/(2*a*ox[i]+k[i+1])
            ru=[9.,9.]; gr=[0.,1.]; worst=9.
            for i in range(1,j+3): v=-2*a*ox[i]+b/ru[i]; ru.append(v if abs(v)>1e-3 else 1e-3); gr.append(gr[-1]*abs(ru[-1]))
            for i in range(4,j):
                if gr[i]*w>.1*DT: worst=min(worst,abs(ox[i]-(b/ru[i]-k[i+1])/(2*a))/DT)
            return j,ox[:j+4],k[:j+4],gr[:j+4],worst
        px,py=1-a*px*px+b*py,px; qx,qy=1-a*qx*qx+b*qy,qx
    return None
def critical(X,G,X_,G_):                        # the point where the image of the arc is tangent to the stable direction
    N=len(X); XV=X@GV;YV=G@GV;DX=X_@GV;DY=G_@GV; X1=1-a*XV*XV+b*YV; bq=b*DY/np.where(DX==0,1e-30,DX)
    f=XV-np.clip((bq-b/(2*a*np.maximum(X1,.3)+.1))/(2*a),-.12,.06); near=np.abs(f)<.08
    k1=stab(X1[near],XV[near]); f[near]=XV[near]-np.clip((bq[near]-k1)/(2*a),-.12,.06)
    sg=f>0; ch=(sg[:,1:]!=sg[:,:-1])&(np.minimum(np.abs(XV[:,1:]),np.abs(XV[:,:-1]))<.25); cost=np.where(ch,np.abs(f[:,1:])+np.abs(f[:,:-1]),9e9); j=np.argmin(cost,1); has=ch.any(1)
    t=np.zeros(N); i=np.nonzero(has)[0]
    if len(i):
        l=GR[j[i]];h=GR[j[i]+1];fl=f[i,j[i]];fh=f[i,j[i]+1];P,Q,P_,Q_=(X[i],G[i],X_[i],G_[i]); P2,Q2=P_@DM,Q_@DM; m=l-fl*(h-l)/(fh-fl); wd=h-l
        for it in range(14):
            x=ev(P,m);y=ev(Q,m);dx=ev(P_,m);dy=ev(Q_,m); k1=stab(1-a*x*x+b*y,x); fm=x-(b*dy/dx-k1)/(2*a); df=dx-b*(ev(Q2,m)*dx-dy*ev(P2,m))/(dx*dx)/(2*a); dt=np.clip(fm/df,-wd,wd); m=m-dt
        bad=(np.abs(dt)>1e-6)|(m<l-.3*wd)|(m>h+.3*wd)|(np.abs(m)>1); t[i]=m; has[i[bad]]=False
    return t,has,np.sign(XV[:,-1]-XV[:,0]),sg[:,len(GR)//2]
ser=np.zeros(70); ser[0]=xs; ser[1]=1.0         # unstable manifold of p0: x(lam z)=1-a x(z)^2+b x(z/lam)
for _n in range(2,len(ser)): ser[_n]=-a*sum(ser[i]*ser[_n-i] for i in range(1,_n))/(lam**_n+2*a*xs-b*lam**-_n)
Wu=lambda z: sum(ser[i]*z**i for i in range(len(ser)))
class Tower: pass
def build(TREE,INF,SH):
    T=Tower(); LG=[([1.]*AMAX,1.)];LN=[0];LX=[[xs]*AMAX];LK=[[rs0]*AMAX]; cl={}
    def addleaf(x1,x0,sgn,w,own):
        w=w*1.3**SH.get(own,0); best=None
        for z in range(12):
            for rat in (1.9,2.5,5.,20.,100.,1000.):
                r=newleaf(x1,x0,sgn,w,rat)
                if r is not None: break
            if r is not None and (best is None or (min(r[4],1),-r[0])>(min(best[4],1),-best[0])): best=r
            if r is not None and r[4]>=1 and r[0]<=1.25*np.log(1/w)/.46+12: break
            w*=1.15
        need_(best is not None,'no leaf'); j,ox,k,gr,_=best; LN.append(j);LX.append(ox+[xs]*(AMAX-len(ox)));LK.append(k+[rs0]*(AMAX-len(k))); return len(LN)-1
    zz=-1.15/2-1.15/2*TAU
    S=dict(X=(Wu(zz)[None,:])@V2C,G=(Wu(zz/lam)[None,:])@V2C,A=np.array([0]),aA=np.array([0]),B=np.array([-1]),aB=np.array([1]),h=np.array([(4**31-1)//3],dtype=np.int64),idx=np.array([-1]),sA=np.array([.3]),sB=np.array([.3]))
    K0=np.zeros(0,np.int64);K1=K0.copy(); nst=0; gst=[0]; aX=[];aG=[];aE=[];aS=[];edges=[];vmap={};cutinfo=[]; LXn=np.zeros((64,AMAX));LKn=np.zeros((64,AMAX));nfill=0; T.kind=[]
    while len(S['X']):
        N=len(S['X']); X,G=S['X'],S['G']; X_,G_=X@DM,G@DM; tc,ok,s,right=critical(X,G,X_,G_); dE=[]
        for sg_ in (-1.,1.):
            t=np.full(N,sg_); x=ev(X,t);y=ev(G,t);dx=ev(X_,t);dy=ev(G_,t); k1=stab(1-a*x*x+b*y,x); f_=(x+k1/(2*a))*dx-b*dy/(2*a); dd_=dx*dx+(x+k1/(2*a))*ev(X_@DM,t)-b*ev(G_@DM,t)/(2*a); dE.append(np.abs(f_/dd_))
        cut=np.nonzero(ok)[0]; un=np.nonzero(~ok)[0]; ch=[]; newv=[]
        if len(cut):
            i=cut; Xi,Gi,Xi_,Gi_=X[i],G[i],X_[i],G_[i]; t=tc[i]; x=ev(Xi,t);y=ev(Gi,t);xt=ev(Xi_,t);X1=1-a*x*x+b*y;k1=stab(X1,x)
            Xtt=ev(Xi_@DM,t);Gtt=ev(Gi_@DM,t); Ac=-(-2*a*(xt*xt+x*Xtt)+b*Gtt-k1*Xtt); hc=S['h'][i]; lc=np.zeros(len(i),int)
            for l,ws in TREE.items(): lc[np.isin(hc&((1<<2*l)-1),ws)]=l
            need_((lc>0).all(),'class tree'); lf=np.zeros(len(i),int)
            for q in range(len(i)):
                l=int(lc[q]); key=(l,int(hc[q])&((1<<2*l)-1)); need_(key in INF,'class data')
                if key not in cl:
                    lo,hi,xr=INF[key]; w=max(.5*(hi-lo),WF); lm=addleaf(lo,xr,-1,w,(key,0))
                    for L_ in (LN,LX,LK): L_.append(L_[lm])
                    vm=addleaf(lo,xr,-1,1.5*(lo-LX[lm][1]),(key,1)); vp=addleaf(hi,xr,1,w,(key,2)); cl[key]=(lm,vm,vp,xr); newv.append((lm,vm,vp,xr,int(hc[q])))
                lf[q]=cl[key][0]
            LXa=np.array([LX[l][:7] for l in lf]);LK6=np.array([LK[l][6] for l in lf]); tt=[]
            for side in (-1,1):
                d2=(X1-k1*x-(LXa[:,1]-k1*LXa[:,0]))*2/np.abs(Ac); tl=t+side*np.sqrt(np.maximum(d2,1e-16)); nn=d2>1e-16
                for it in range(8):
                    x0=ev(Xi,tl);y0=ev(Gi,tl);dx=ev(Xi_,tl);dy=ev(Gi_,tl)
                    for j in range(6): x0,y0,dx,dy=1-a*x0*x0+b*y0,x0,-2*a*x0*dx+b*dy,dx
                    f=(x0-LXa[:,6])-LK6*(y0-LXa[:,5]); g=dx-LK6*dy; lim=.3*np.abs(tl-t); tl=np.where(nn,tl-np.clip(f/g,-lim,lim),tl)
                good=side*tl<1-1e-15; tt.append(tl); eA,aA,eB,aB=S['A'][i],S['aA'][i]+1,S['B'][i],S['aB'][i]+1; sym=(side*s[i]>0).astype(np.int64)
                if side==-1: al=(tl-1)/2; be=(tl+1)/2; eB,aB=lf+sym,np.ones(len(i),int)
                else: al=(tl+1)/2; be=(1-tl)/2; eA,aA=lf+sym,np.ones(len(i),int)
                g=good&(eA>=0)&(eB>=0); zA,zB=(S['sA'][i]/be,(t-tl)/be) if side==-1 else ((tl-t)/be,S['sB'][i]/be); ch.append([v[g] for v in (i,al,be,eA,aA,eB,aB,sym,zA,zB,np.full(len(i),1 if side==-1 else 2))])
            for q in range(len(i)):
                if S['idx'][i[q]]>=0: cutinfo.append((S['idx'][i[q]],t[q],tt[0][q],tt[1][q],lf[q]))
        if len(un): j=un; ch.append([j,np.zeros(len(j)),np.ones(len(j)),S['A'][j],S['aA'][j]+1,S['B'][j],S['aB'][j]+1,right[j].astype(np.int64),S['sA'][j],S['sB'][j],np.zeros(len(j),int)])
        j,al,be,eA,aA,eB,aB,sym,zA,zB,kind=[np.concatenate([c[q] for c in ch]) for q in range(11)]
        tA_,tB_=al-be,al+be; dEe=[np.where(np.abs(tA_+1)<1e-9+1e-3*be,dE[0][j],9.)/be,np.where(np.abs(tB_-1)<1e-9+1e-3*be,dE[1][j],9.)/be]; ne=len(j); hn=((S['h'][j]<<2)|sym)&(2**62-1); src=S['idx'][j]
        if newv:
            m=len(newv); eA=np.append(eA,[v[1] for v in newv]);eB=np.append(eB,[v[2] for v in newv]);aA=np.append(aA,np.ones(m,int));aB=np.append(aB,np.ones(m,int))
            hn=np.append(hn,np.array([((v[4]<<2)|2)&(2**62-1) for v in newv],dtype=np.int64)); al=np.append(al,np.zeros(m));be=np.append(be,np.ones(m));zA=np.append(zA,np.full(m,.3));zB=np.append(zB,np.full(m,.3))
        zA[:ne]=np.minimum(zA[:ne],dEe[0]);zB[:ne]=np.minimum(zB[:ne],dEe[1]); LNa=np.array(LN); z=aA>=LNa[eA]; eA=np.where(z,0,eA);aA=np.where(z,0,aA); z=aB>=LNa[eB]; eB=np.where(z,0,eB);aB=np.where(z,0,aB)
        cA=eA.astype(np.int64)*256+aA; cB=eB.astype(np.int64)*256+aB; fl=cA>cB
        eA,eB,aA,aB,cA,cB=np.where(fl,eB,eA),np.where(fl,eA,eB),np.where(fl,aB,aA),np.where(fl,aA,aB),np.where(fl,cB,cA),np.where(fl,cA,cB)
        be=np.where(fl,-be,be); zA,zB=np.where(fl,zB,zA),np.where(fl,zA,zB); zA=np.minimum(zA,.3);zB=np.minimum(zB,.3); nl=len(LX)
        while len(LXn)<nl: e_=np.zeros((len(LXn),AMAX)); LXn=np.concatenate([LXn,e_]); LKn=np.concatenate([LKn,e_])
        for q in range(nfill,nl): LXn[q]=LX[q]; LKn[q]=LK[q]
        nfill=nl; Xj,Gj,Xj_,Gj_=X[j],G[j],X_[j],G_[j]; te=[]
        for sg_,el,ag in ((-1,eA[:ne],aA[:ne]),(1,eB[:ne],aB[:ne])):      # the ends of the child lie on their leaves
            t=al[:ne]+sg_*be[:ne]; l0=el<=0; lx,ly,lk=LXn[el,ag],LXn[el,ag-1],LKn[el,ag]
            for it in range(3):
                x=ev(Xj,t);y=ev(Gj,t);dx=ev(Xj_,t);dy=ev(Gj_,t); x1=1-a*x*x+b*y; r_=0*x;dr_=0*x
                for c_ in L0: dr_=dr_*x+r_; r_=r_*x+c_
                fx=np.where(l0,x1-r_,(x1-lx)-lk*(x-ly)); sl=np.where(l0,dr_,lk); dt=fx/(-2*a*x*dx+b*dy-sl*dx); lim=.05*np.abs(be[:ne]); t=np.where(el<0,t,t-np.clip(dt,-lim,lim))
            te.append(t)
        al[:ne]=(te[0]+te[1])/2; be[:ne]=(te[1]-te[0])/2
        x=ev(X[j],al[:ne]);y=ev(G[j],al[:ne]); sd=np.zeros(len(eA),np.int64); sd[:ne]=((1-a*x*x+b*y)>x*0+np.array([xs]))&(eA[:ne]==0)
        K=(cA*(1<<30)+cB)*2+sd; u,first,inv=np.unique(K,return_index=True,return_inverse=True); ids=np.full(len(u),-1)
        if len(K0): pos=np.minimum(np.searchsorted(K0,u),len(K0)-1); kn=K0[pos]==u; ids[kn]=K1[pos[kn]]
        nw=ids<0; m=int(nw.sum()); ids[nw]=nst+np.arange(m); eid=ids[inv]; f=first[nw]; Xn=np.zeros((m,ND));Gn=np.zeros((m,ND)); isv=f>=ne; o=np.nonzero(~isv)[0]; fo=f[o]
        if len(o):
            jj=j[fo]; Xp,Gp=X[jj],G[jj]; tn=al[fo][:,None]+be[fo][:,None]*TAU[None,:]; X0,Y0=Xp.copy(),Gp.copy(); X0[:,0]=0;Y0[:,0]=0; xv=ev(X0[:,None,:],tn);yv=ev(Y0[:,None,:],tn)
            cx=ev(X0,al[fo]);cy=ev(Y0,al[fo]); big_=(np.abs(xv).max(1)+np.abs(yv).max(1)); cut_=al[fo]!=0; xv-=cx[:,None];yv-=cy[:,None]; xc_=Xp[:,0]+cx;yc_=Gp[:,0]+cy
            R=(-a*(2*xc_[:,None]+xv)*xv+b*yv)@V2C; Q=xv@V2C; sc=np.where(cut_,6e-16*big_,0)+1.5e-16*(np.abs(xv).max(1)+np.abs(yv).max(1)); R=choprel(R,sc);Q=choprel(Q,sc); R[:,0]+=1-a*xc_*xc_+b*yc_; Q[:,0]+=xc_; Xn[o]=R;Gn[o]=Q
        for z in np.nonzero(isv)[0]:
            v=newv[f[z]-ne]; xa,xb=LX[v[1]][1],LX[v[2]][1]
            if fl[f[z]]: xa,xb=xb,xa
            Xn[z,0]=(xa+xb)/2;Xn[z,1]=(xb-xa)/2;Gn[z,0]=v[3]
        g=src>=0; edges.append((src[g],eid[:ne][g],al[:ne][g],be[:ne][g],kind[g]))
        for q,v in enumerate(newv): vmap[v[0]]=eid[ne+q]
        if m: aE.append(np.stack([eA[f],aA[f],eB[f],aB[f]],1)); aX.append(Xn);aG.append(Gn)
        kk=np.concatenate([K0,u[nw]]); oo=np.argsort(kk); K1=np.concatenate([K1,ids[nw]])[oo]; K0=kk[oo]; nst+=m
        S=dict(X=Xn,G=Gn,A=eA[f],aA=aA[f],B=eB[f],aB=aB[f],h=hn[f],idx=ids[nw],sA=zA[f],sB=zB[f]); gst.append(nst); aS.append(np.stack([zA[f],zB[f]],1)); need_(nst<4*10**5,'too many states')
    T.n=nst;T.gst=np.array(gst);T.X=np.concatenate(aX);T.G=np.concatenate(aG);T.ends=np.concatenate(aE);T.s=np.concatenate(aS); T.e=[np.concatenate([e[q] for e in edges]) for q in range(5)]; T.cut=cutinfo; T.v=np.array([vmap[c[4]] for c in cutinfo]); return T
# ---------- data: the classes of folds (bits of the past), the range of the fold tips of each class, shifts of a few leaves
CFG="""
c-rk;XFycf)@5KuQ50s>vG-nx3L+L%7#YM^XY^iCY(%juhA1j17NXd&#NK;H11JiL3S#dVpS=Vtb}U#BlyA;D`{sSjlVFcY=KWc3?mcCfwa-0!MJ=7z4FAi`!7K;iesi--|C1S^`3FAFk<EDXPn`e0&kKHGf8_rVKmMw9+I?nw%>N-gGdJ<;
o8;HGvQ9yhUw<zi%KjbSRSVPi^dE8FS^iCVWohD(>APwAZkoQErhJ+FGM$Ge9-4S)%9qKn&%RDh!V-jP!gQnicbdh!`#UG;w^ina_gHguHrj8e(fkHk^aXKba1HvcG<qMCMZYPH&y!8xA@vuwgo4rg48lFx*b!&*=kL>PGaG2(Wc2<c{ZA&$
o7H^!4+AdQ#9jWC;+@MZvpsrQ=5^9(!oCl+yU~Y@PY;u2`kid?dE*#k@o90&sQPXmekd=L-#8zn|85mTs8wXKk4@&^wf^cjTL1YxvrX^jvvbWan^!3T#^-IEv@j*!Wn*Uho@JQ7SKPlD9$SA|UZ#hdna+oA;C!$$T1QP6lQiegliz0+S=6u9
*U6)FaWcMVC2x6mJtk8<DyzLa|BsFQc@y*Jets*wmF|fyS=>95&1vO`Kab0)46A=6KeF2=nd<P^C)QhX*!z74YW>a5|5~3Z@1}G9%bfGl`wsL#rO$jnuVL|d_#G2#p6R!9cJ*ibe*R1U=S%U@>_O&x$p7T?WbUtW?(MYtvV7m^^kvuo(ER^h
&o2wPk=^zG+>fkym27SMdA=);EHbVCIIDPBXMVo(6Zega{XBJ%9QMzwhm0_b%=<OBHJ!WfICnp`&W-sYZSbYOqo0fKf4BRu>APUM*M5ulT1hY3Ko8U;aAvjN&OBfDyfBNg$`r8VNIv4&C+dFLeYd23^>cmaccxX#G%s!MKjVAjk_|8Z&`UP*
Jj!h{{|A<|edd3Duc?vQ{>L`&_Q&}A_*8x*S2ugF`(SqWtIy4&xJO~%RDC9g@j##Y%I9-j^*{G3&g$DbXaDW>pGF2{=bv%Cyl)?7{N2r#KRdoIU*9)>f0uj1w{{L?bx$yzOQv(_W9}s}`~F@1)+tke^+oE7(r31xP_0ydn0@vicAmr;@jHh8
;E^=m)%L^U{IPXwTrc}R@Ozt4J@W#__PV^M|7JU5GCfES=a$9h&#WtItG#=^^ylW%jQo-Qe2P>*DyPgm-gANrHh)>3t9@F1{ndHT&hF2h|E%J*$Nb~?pmfS&Jrgg!X<lS^5BOR<k<2JbD7Xlj^C11dgtSZ>XGjf{(SouB`jgTB9cT3|uUDOh
Nq-(U_g{=we-q4OLKB+so5#E+G@%JiXhIX3@Lz-0CN!Z5|FvlIjiX-r`>pi%*i?jCLLH%=P#_egar76|1wv6mnT*z#(R&%aCzL7ZJx8TT`x9yjb%c6Cfl!p5)8ESw3AGBYAPR&cp;k@kM(+vr6abM>t0+M83())mG@qmN_dwLre&ml*l#%`P
o={7uBh(WLgrYRgO+j{%J%nntlGaz!`bt_~N$V?VeI>20r1h1wK8;hT$S)Q7#Zjf=s3z1CiiAovjU!YOY6*3OdP0Fvl;-Ja9-*F4Bvgttj!;dgCDak>2?at?`mIotKWd7jn&L>$3AKWT_S4XQ8rn}o`)O!D4eh6){WP>6jnlgE=Y(1}`b{Vj
Y6W^us1)63UpLy9#u4fW^@IYUD2-R^XdNA`qoZ|nw2qF}(a}0OT1Q9g&^U#j;-;s#>4^t=;(?xcK<^2aY8pqVCe#w@2=#;lp(xGM(>y{wp-89{X&j-NP)n#I)DsGXqV!uKl0O`!Ki8@y6bMB^71g_1LV?B;3WTB{oli86P)(>M)Dh|l1wv68
NBmUMUl>*qstL7(Izm06KqyM{=pa@T>Ip@?#B-WQsHB5hMW`m!66y%`gaV-`&C^qz5GvJLvR_N~YRO(L*{dac2{l^EhnDg|;|N6w-DsRZ;|K*pkx(hp{)AdW9ig63AQUCkP#sa-ii9dXJ(rN`RV37@1@ccI{{-?+p!%ohgj)Il3WOq|mUyXD
ixfZNDWR57N2n(h2t{ceeHaBotsDI&6bV)I!Bi9K2}MFJeMkjDC4Ep;gla-9p^i{bC=iO`AN3}qdXrJT$*A6BRBtk>HyPENjOtBB^(LcwlTp3NsNQ5$Z!)Sk8P%JN>P<%VCZl?jQN8hbN{%9-N=45J^@Jj!p+03)pE9aX8P%tZ>QhGbDWm$7
QGN39S{hF%5Q>Cq9sMRW)HB6})+H3B=K`%qC=iN-hWe&B(Re~Fp^i{bC=iO$JiUhY*O32O@?T5-YRO+M`Ku*=2{l^sTT6b^I6_fEHyS6<I6{F?BsA1F`9tFfb%c6Cfl!oC<3@J4(Y|ivA3c{)p!bA^`X>Jb@=qZD2sHxvMehj>buXj3C;#X<
U33LPkx)w)Umc;IP#_cu)pU^*2~~8VR1@k6MM5QAG*yIZLM@?=P){fjiV|vQ9$i$mgaV-`J$Iw$gd(AuF18|}iY~ZnLOr1<J*SJWmQWxR36*pqRuQTRwS+oCJ)uA-O5>@K5eZe)(5MOZgrfAE8XYa6KqwNbsR0rR)%0BzrSB_!2UODcK||+0
p_&>bEulatN=V-gH8oILLV-{uRMK}uMW`dx6RN3!5(!n*NT~_+gd(BfLa3qV8tELT--K#vz(hhdeJ?}_l`6_VN4-o>ycCF+#BUekH`R|wsHXZ*68}|FeaI;93d*kw<y-Sdp5>HhIptYSd6rY2<&<YR<ylU7mQ$YPlxI2RSx$MDQ=a9NXF2&J
Cx7^S7mgyKA@6d^JMAaXe)OJDl+caF2{evSAQTA=agkG8<dk<g<y}sBr#Ofd2a)0+QXJ?#p&{>NH~rSoZ$d-<$xiyMqu+#v{F8mszA6RfUqSg-P`nfrF9pR*LGe;hyc85C1;s@{@lcT83i6xQ<rirKA80+1)}!AV={eQSA1LuuPdw!)5FZ6P
-vt-x+|`pmdTBi+tw+ckYQs1cjZ@J$6|G0Vd4p;gr>1f0|F649|4yPnf8fdZ-$9h#Q~U5g@1=hqk=pG4c`yAtf|6d7)q6U&vYs!#`+cr#=1cE&+0K_`GymQ1t^V*&`j;Uyzt8jD?}c}+|KIoGJLgOKzI5M`=2N=Nrr)hrcUt%}XZ_~>)2Ge9
>zs6Xm2IId&zx_j>W(H)x$SJVbkhNk1$Uht!`w8%hH>qy<QTti^lj()VnoEQ_9@OO#XPz!3%TvQyui^LyMk^zAGmeBeFcvc=kOC}%Pls%&wcs$sHui|wWFpL+HH8B$K9#{dmp`eKHj%n`!bNdpSz*@{V9h1pE#V~!S=78F{k=d!~UVYD=h0^
*nj__^x@+S<5ms0v^3tZfALA~eRdn>&#N}}))vF_{Hq_I2{HVBy72c}cMbCzyZ>_fm|>i2*!9S0!}CY#OKHrX)SX=y+%Vud^R#Ne8Qw4axxrmFe{{(H-`IS`^{try=wK-32Q|Ee`J>8vrL*}HX7_EDvH6+v{qF~Nc&SfuE@m%QVg4VgS+^&%
zpdT8m(2df1=71G8Qxzgv9~|-qtp)HLY@XcJfF2|%lsI5=)@1q56e?!$1^`Fq@Eqh>>4~XsX4PNIWqa$R>Sid=08@tV_2tT;n9g~{Zl`$jb-bXUeY*>t^ca}%-U>y%LB>{EKY06_zYv~UzHD;&(`-zE6|^<e|S~LgZB*MPOCLhM-9)tD@Ik`
Zg{?@Tb^X*&-9+>roJ$&x52-?4~vKAqu=eP7~a1~3AjAnu<!ZB7OM*y_Dz^L?l`k&bB^Kej|}Stq^=&_&aiKtVkfpUehj~~XwH7a`nj7{Z^rmxoj$J>Ti^eVlgQ$=sq2MAw*JH)E?s2t?rgi#hxv6kw0sKlYf7=}y_jE)M=SJXe(gV2)`rDx
;?bYlF~2T&#r0x-t?V~@Ec0u2mj{u|pTwuNt1y4={t`2U#WClUmn~QvmzV2?ICiyaSc&B+CC4&vwx4sp#;@3ZPwecFr^n4t4`BN(c1kJC_S;(QP#d;i?^-9l*nWzGGmxhyx1)!wGpy6mVe7SR20qun(88bXx8p{eW^BJV35nO)ek+beE7^YC
k`~rvym!6PsRP@$b(ipTwr}@YeqGqUE{U;2*}mmFb}P^Jjq>c;itRgn^(zmyZ_&f<li9x0$_@h$LY3XXgSX8i!Go=*?ZAWH$5(*|Ltm8!56-Ra2_F2ktOt0o{7zBuAhK8a1B?gpb_JqY+*Z4_0uOp`zxjyeskPF48souF4Mu?nhbBdV2Pa45
1`lR#_zpZM>LY*$BY)`Ll=0yD+k#^l589+I0}rM(Dg_<{w)6lG9_hA#2j;y>g9km9>;MlAM!W_Oe#v(RJg}~110L)TP6ZG8guLm&{CY4y*_y@YdG2xG!POVn!Gp`E$AJeq^PSwn{8<pV9XybgI+1=|NO2yW(s>xmS4yrzi7a2aS8v!;*>L{s
baHOO?3oc<qzkj>u(wyQTZZu|E_xf5w~<Fn*t5Lt^GGPe&Z{lMuX!;04$T$cF#EKJwsmIq{k$}47_+Zp;WHJOeZK}@ZprL(y;}hJJNh~t`ExH~ae~D?s)YYd7RSqjw=ZXL%%xv=3iaLXazhr!mdhUxV{x1vJ$omMV?%AkA{Ixx8W-JJ9HTbt
wao4-D^j{LyVpI|-)C_gJ99(=i=*xF=Xsd@&o%@(F#C5^tRgbI^SJrHWp-Z;?$C+ZeY9ow0A_a^_imM$-4#1MY{Bea`)HU5zTfK|!tCx5bfziJyZZ5-Y(HPibq&~e;!VwVo@_n8R153&hWRnFxmB3Gz7K;tv+skf-oCxe-jP?ws+Y0zv+d(<
Hw^LpzOr3ymX8)b5tXA1_Wka<HIU`wr|r9+u(}!Wu-V0%hH-6cjGx2&NWJR6mVH;Q7QQx}<zb}nt@=~hd8D~BmF<6E>Bd~lk25xNIx*gFIx%tv^W$dYo_m=ejTWtH58n4^SCrYYFIsrZc(Ez0dmP(0=bXLn%)g4h=Q=U}LgR1rU_6+3C}%mg
Uqr_Z@Gl~+FZ?^+vKRa-uD$~Q(w|gW#OnW{zF<{W|NUqE$CBC8;Z@~*s5>_|>|Z^9734ohlNjW`;{GMbf6c%c<p0E-AmsnM;bF*s&-I&-|GvHNApe?~`;q?<o?8M~{G6+<xWf3X?xDhYm#^B2mTdoqg`Om`IPM%!1w4t}UBZj`6@MTAJbAvf
EqLPIG#ES?6ZQ%`X=s@sFrN5NT@0SIQ`7`c%I#hWo^;+G4W86_bPPQCzIa3Mq(fp5crxF<8|tmXv<IlSMr}fVXZ8)apDUilc|hU9sJAL*ol$R%=7gi(F52Zrz3nd58}$|+GY$1NvD!-1TiNCVQE!gh=Aqu)a$iTi?O3a<$n3e{bpZ9YIpaY)
W>0;ec+{J>-{WH}-agyUo@~eVDJ~1#YgpI*X38^WhgtHjiR_$no_V4-i_4Wd`|GlEE^<H#<R|vzCFEy+{z1skfeVWovHa+lwD4#7@wf0retK<ehWs=glZN~h8|RtE;xK2#5Pud2%gtA>vN$Zb6OTCf`?ZdTJ>9!TGJ8C8{)9Z8YH=R*>=NRD
JT-2*6nPrfy<Hy`CuITGyev*F^Vdhd)`XWS&EhmKz7Oi#+^ie&mSi&wdAp-_Lf-0mS3}-@UMA<~Qn!`JTg0sP$lIue2T<Q#ZyZ8>N4>a-`kt`68tVJn;FEb7|F4x;5B_&P91i|>ONj*kqmIo+eJ@HlkNR%!>Vo>7?ywy7-Kz0k)OW{XQK;|I
Rl1|TuY~)dzJ>6~sPFa_Poch>UEGfPF3`(r8rxsyy#w{Fy0aDaoqk|2>ib3I_NecX-9u4dQ)Nw1-|ZT7L4Duz>WKOtKIk;+yT0NC>f6EdBI<i<NgLF6P~>COci4tD@Xuj~1N^Ht`Z4?y4p+?2*0t|ky%zJUz=ADRnO|+aoly6)m*hg-*XVuk
Df6#Su_tqxU(L)Ou4aCDly5bI?K5QFL7WR|8=iYIKUON_GnpShk8#2|F}jj7{7CJ(K7sMWa#Q~ij33pjxTY}suNLVEzV<s72)?@HC{T~_^~$Jg;A?@cQ@~gECr80ouY09%o*ZgB2Iomhhh5<7oRb9>Gro4)7zw`ajqxtQ{9AC}={1Yn4_?P{
zO0x$73WL0YB76R98*OZ&Y4w%qH)eBe3Nj_=vNKi!|Xj==@t0ACcYH-yrxbyoI7WFP6VHSyVVqYPCMAJFN^=8j)QUjEUu8RHskXP`<|s(oJwrpjdQ5Lptaz0@wJt}=cV(ufY0H<C&A}Q2?uZv<*I8BKEDW@2tK>bt&I3JYjXtg^BSl|{N5~I
fcTYk4MY4&pTCKE?|v->eh<r`fZu^<I-y>zT9kp`_a~d7UMtt01OHygSEC*+&)<Z-`QnB-v3dzD(5oY}x5%_B^O}t@^f?yx;LT6Vf_kvJnCaaB{3*OY6#ThcCdUZ2{+9W-z?<&RUYuifF}(0?@aIr!2Ke))yDRuJu*bdztS*L*{$&d8eHWD-
8IM8&Gf)qE*H3}pOFYNI@2LxG!|#>}L*Tc$V+j17-8m<CbD>qrkzWmVK5lY-FthjC9#8OK<%w2^N7;qH!v9+ZXCS{%RJY-Oz3;0de>L{{!T+{}4$ffDgC;avz_9*;N8Za=pZ5I_#KmjqK*Xhtjg4iv;r)fyvk;F_doqTz^)no9!S8w-&cMH*
q_Obtb?EvYY@NyBYxuossZ~xk|75~4*n4iN6Z~Br9Rq(mTq+HJn{Jv6e{<(u4S%<kdxShYh9<!;`(N`T&!<(bkmuf`Y~kmC8;{`UqD{-;XU6Ps<oR`%OYpPgx-j@NcDe@s^oT6BnZ>W|@%^x?XZ%{^eVn`j^1e?#5Ps%b*AjW3)n^Iv{_DMh
$a}r0-;wu+C9KXf{~H`ThrFjuw_d~Yp0AlB@;=UQ8RBwfVHn~Pe6}j`9?<$F@~&Ml9C5gRdnV$buUHjv2-q_YahP~>4&pGe!dt|l-py#_J;y3f*nRzAX+LIntE4u_f5Ri5h?8~3YQ&{bk5!1v>vI<om%X;-k^dXIQ9Ldd(a8Vib{&xay4&v|
|2|F~5HFt}M<ZUZOAe1<`zF094j$B6SZhAp*K5Zj#3@h1*Wkmo&X>T4A{}qR@9zaa_^tI110SYDMSu_LG98by^&%&j!;i3QA>c*F_(bgElj|{_x0l-ki?4e+i`i#0vEn?2j>~6aT+X;su;XZeJJwU)$}^k27aXlH?(XSR7?-ElORO{YU{&Bs
m$O)Jq}Uka$_`kGajC2FVZEugPFSzP!J=4it2})!!?Ow1p|@Ba^@HBxG<7}nmV1@jLT|CowH10xho|n)Tdv=-gx-?)pUu!)8o73W-r^8>9D2)>b+@6n%uc@yJ>|rz)6iQc|2i9b%j*Ry=q-gFEXDg{;cuX~OsZ1@dW*Xk*IR;D&4u1_UQrQx
%Pz||&|B=%xZZL(p6e~;x^ul{+<mUMlvr{NdPzpznb1q_-Ms<5WcG~9&|AF6^@rY)zk#JK`)&+P<9dsq>HzeXCCO2k9~Qp}^V5f4#{B5bKR|Dh#c;jFZvfX@oSeDd;wy5!rIJ0@TPjrMdP|%g*IVo_bG=2C!S$BpOI&YxeSzyOovhA5Z*g76
^_HN$TyH7p&h?gJ{kYzevYzWLr_XY|<v&;Eq0bIISqy#liWR=-vjYYWN1q)ut`Pd{Mr*r6Z#kdZ1bR#3hda<``z*=}y=7L+dFU+%;ya+vp4a#q`s{gc1JP%HcTA2xyHrvz`s^+?W1zRV=U)%KWkHLR=(D>QT!udTlvfS(+41cbpwF(+sv-L9
*C#Kc&pv<gGWu-SpVy$z)>~9WpKUky2KwxVdn!Y3Ia;wI^p-LC2cys4@-iNM_Q+9l&}Vy`dIG&gJ*^)4>?=`RZ+W<t>n#Twa=j%ZpfU88t#ejGZ}AV%LT`Cd#sPU!tUL?7WyYXX=q*EE9fsagqswp5Tb|XKg*+Wj+6%p<L+d!`Eg8w}ptm?q
=nTE3rI-Z0<(J~|&|7kESPi{p<*c62Tbcz%LT{Pn9{|0@+U5ZCmQHi}L2tPb(G7Y_$zgBNuixs`4E@9H-du0_r5D#*E)C*(%VBGK@F23<M)2TS-Rj`M<QILxgYhB#!GnOpCBcL7E$yJUSUVSo-V(V|4<6W-PlDc}-z<mTGCF<?crdH{4)CDS
FeP{pl2HRZ=upN3JZQbv2YQQ6T>^TGZL5{wLE`}xz=NDV9l(PoJGX)dH?Nfi4;t6o1s()<djlTK+k6o`2pXmW4=(0S2M_A>Fb5AD>pq9x^60zq;DM%o5_nKx@p$mSdBHj8EoXA>0uLrv<$6nz=Ui`@mYeG>?ZUX;a=!uBTP!DVz2$L#uD6VK
=X%Q+(pw63;d+a9G}l{(%;$QG?g-ag#**H$sW{hLI!)ku%TEuu-eQ-|^_GFHxZYB+EZ19x4dHsr@its<ar}|%EqT{)y=CkUuD48W#`Tucc3f{!nS0<qn>QmB{n`F#58P+9!-H_29S~rKzAX2HDd@}2B-*1Ni*FN%`)dpPF1Wu=dEE#1*IN<&
aDR<H^%(cpn-xak{(3yLAMUR?e9xgD8{T0r`msu@*P|Z`aq~bw*1}tXe#K%u*IW7=nSg%9eH+(XdW;%}eoRn2K|dD0g6l0A54heEx|!=Om0okbC1pi(^kbbjaJ?nKD**kNW-`}Xj!wCaek{D|UFa>(-g3R=_${utJW!6pJ*3NWuDAFd;d;yc
JRa!B&NLL!j}<K8jehJuy8Y<K?zBITer!qWo9M^(HMB%O=CeK&{_Sqi5B}{e)(8GAp3L<Yv&W9;yT*(!hrVmKG7){%ydNFVM=g5T4EuM|bG@Z(Yp%E0lHO8e4A)x*W^lb_{aCKIl;6bl7XLw9Z#gxG>n)3vakwvzwhlu-RIEjDoOh7}H=z$Y
z56BlAfL81z>`Pe<<R%sau@@i%(wFdPZkgU1^rHFA36G+Usha1pJSK496Y&Kwl;Xu_x=X(r18sm@T78B0(jz@;0m5Ryfh9xarE#;y=^M<1oh^eb2{{vg*JJhGqfGW^_DpkxZbk<w+Pf*g1r^$ZB?y4sJG=|(@}5MkGS6AxsdBEV^#A}Z}aDI
y(P7W3VKV(TCTVJ81xW&OS`pPZ)v#mCG?iQ*Uv+5X+6^%dW+5O=g?cuU)zoQXyLvmaUXq|`vC5vp=V1WKRI??Mt+)?9gO^3wq60frAX1%&|B8L=6cK9t}T(D{k_tWpCx@dLvP7<dN}l!Wz}!sUhlVYKjN@<wjTXk&!b+rzy7d;>n#&4E}))w
Hmi+1RkK`%JPqm69{2vShqS2cMK_#K*LIq6&|3;u?T7l_K8x!u3$}B;rAfgC$lJnrTjZ^5Sq0)`*LoH5b|szbEv;e>qrPtj9YKBH8<K?jem?a()OY-dQ_x$6ALe??J@d`re;NO+;D4iBb5Y+*YF<QrKXuTczE4$Of%+a)Vjt@J{CuvrL{Ild
eVeTsg8Kd`JcR41mcOCCt3HiEeOJks7kW!*i5S%P(@{~VZ%q?F)c1-+uD4v-$@P}7#_p)^xQbm--@#=&p}t4<Jd66a_dALD?$F{A>br6h*IObkKSh0)@oEeITr3>n-z%#p@b5^7E&8WUVm<UtHtw<Lo9a|@Mcx1Cr$XI(+<b)o>Avh0`ld&Y
Dd?Af?<1gZig7-UbHORa9Q{)Hf|k%*URKrMobXN2zz_fCVd$UaxqQ(-HD2b1{%OPM-r#F9*U{js&5(lVn~NkRfv?qTO$T2cPM-i@Wp!<Fo_JgskMrc_mRRsLaY!-fEr(OKalQukL7ycH(V)-j)c!Qim)bLD;e5GwCl-Cz#DzI<&b)oN3+IgQ
mU}p7d?y5;AKO199eh6fqzw2R;rkuVo$q!`2A|6}Yz{s<%3RT}4XWUe^JlGHA)G(9zJ1ZZEqN1<b7*JX_26^9uqxp5{ps7l=buAQgU>&B9Ktyi^x6S@9<Xf^`0O!1v)(fFN3ORxujG15DM@d+!1b0hq_-rJ-jd@i*IR-~Z;7A6^_I4dTyKd`
aJ^*%=`CXux!&SegzGKWtKCQ6eYS!Fcw@Jm>n%;~G~iE>H{sw<dA$|-?x`M0;7y|xuD6sbl38z=>dp0*#9mx)Netq8i`QkYx8xql^%k=t)8Y5k?}FjCN4z8awkt6Ve%EX>1%6NQwFGax>&nm%7N7kPeQK9Jop`?;qeDC*>xIMrGyP^EzZ0U9
;Qy}$Ya)Ng>kozh!zOUOB_oyVEi+P|px-{ykLxXC0=eEYq_-M<c6`p+h(}?21^iEU<a$d}(pwzwbG_wQ@<#O6M@DSKcQb#K3Vm(^mrbyD%L}fzY|h|%i;rs=_&aGt2>kVH&GnWlow(i-carNZzGt}J(xM*MTN*9ldW)-VGW-m`#Pyal(OhpC
JDlq+#Y#uOpG#94!ymt<C7`zyY<UoN?XJ8Yd2d~x>n*MmxZbks4cA-p?&W&RxcY_Qci>g7x4c=$^%ig2^T_+Q=Ui_owSwy{NxhaME-wAU5tkm5sv+-p^;~aB%Rd5fINEd;;xJ+{*IPO-4@MjcI?hELGWv79rPhEQ&|Aiq?F73c%an!Q5?!<{
^1nV$N5pBO;~K<eMFQ7bmX^MRxC9U2ddsVETyMGiJJ(z696XVKVe|v!Kk80L#H;wQAjB(S`zYuUPvS~~2kYYMK$o~tV+rCER3;62OQpoi;KPQcN$`8E<52iLsb~cF&|*m>_z)c475v@SOwM(c*V8lUEt=e1Zz-qXdW+k7uD3Lp#Pt@h@v|{5
bXXbK(M|I`)?2HzhCXt%dmfB?Sok-L+Z@dGmeRMl-r|zV^_E-Kt{7MT1lL<GyybdJ%m}Wx9H>zO>n-wm3%$kr`2DRD{I|xgx!YuN<q0#LCpjLks~fR3Hg0*;pmz2Fv6GYRE|gz9^N(@MMy^{Q+$}J6>YID>^R9}BHEZdz&$Dzutcz9g=kq%U
#@3BGb*kv{h}f}jir%bYcrVS%?)}H^zb^UQ{U(Oz(t6T7<8jh+<M$sr|44GnH)9R<trM1uzG46M-`M^p`8WPJI4t75{m5!xX`L^%zOg^X@%Yqzzx4X=>*wdnlQG}3+fN$zsr#CE@L@cdb@F26)Ud42Cu4iE8~?fD{-xvixp`;2pYeLx&6n)T
F23)Zw~zf!7~7E@52W`WT2I-1Kfc!a^R;>Mt=3!5yYtU={52x>)sd)#T`Ru)Ih37WA8OB+j+3dr-*4TI{q9TqyssZ$o3HPizpVWI*7*Fn?J-`@m_Nq$j`qDGhWG@2@wzaM!-x7kdf}-i`<eu1Y47{`FFlt~+Q-=5tmaF<jmJytNO_m$OZNWd
d8YUo+x2(Jdv<nz?)+!9@5k~XtM!bZXNAW6&uZT1Uhn?^1toR1
"""
def getcfg():
    r=zlib.decompress(base64.b85decode(CFG.replace("\n",""))); k=int(np.frombuffer(r,'<i8',1)[0]); v=[int(x) for x in np.frombuffer(r,'<i8',k,8)]; f=np.frombuffer(r,'<f8',-1,8*k+8).reshape(3,-1); i=1; TREE={};INF={};SH={}
    for _ in range(v[0]):
        l,q=v[i],v[i+1]; w=[v[i+2]]; i+=3
        for d in v[i:i+q-1]: w.append(w[-1]+d)
        i+=q-1; TREE[l]=w
    q=v[i]; i+=1
    for j in range(q): INF[(v[i+j],v[i+q+j])]=tuple(float(z) for z in f[:,j])
    i+=2*q; q=v[i]; i+=1
    for j in range(q): SH[((v[i],v[i+1]),v[i+2])]=v[i+3]; i+=4
    return TREE,INF,SH
# =====================================================================================================================
# PART 2. Charts Psi_s(t,m)=P_s(t)+m n_s(t)/D_s(t), D_s=det(P_s',n_s); cells of [-1,1]; bounds of the chart on discs
# =====================================================================================================================
U=1.2e-16                                       # > unit roundoff 2^-53
TREE,INF,SH=getcfg(); T=build(TREE,INF,SH); n=T.n; X=T.X;G=T.G; X_=X@DM;G_=G@DM; log('tower: states',n,'edges',len(T.e[0]),'folds',len(T.cut))
def enddir(sg):                                 # unit stable direction at an end
    t=np.full(n,sg); x,y=ev(X,t),ev(G,t); x1=1-a*x*x+b*y; r1=stab(x1,x,24); v=np.stack([np.full(n,b),2*a*x+r1],1); v/=np.sqrt((v**2).sum(1))[:,None]
    d=ev(X_,t)*v[:,1]-ev(G_,t)*v[:,0]; return v*np.sign(d)[:,None]
nA=enddir(-1.);nB=enddir(1.)
def dend(sg,v0,K=24):                           # its derivative along the arc, cut at length 1
    t=np.full(n,sg); x,y,dx,dy=ev(X,t),ev(G,t),ev(X_,t),ev(G_,t); q_=[x];dq=[dx]
    for i in range(K): x,y,dx,dy=1-a*x*x+b*y,x,-2*a*x*dx+b*dy,dx; q_.append(x);dq.append(dx)
    r=np.full(n,.1);dr=np.zeros(n)
    for i in range(K,0,-1): q=2*a*q_[i]+r; q=np.where(np.abs(q)<1e-9,1e-9,q); dr=-b/q**2*(2*a*dq[i]+dr); r=b/q
    w=np.stack([np.full(n,b),2*a*q_[0]+r],1); L=np.sqrt((w**2).sum(1)); dw=2*a*dq[0]+dr; sgn=np.sign((w*v0).sum(1)); z=w/L[:,None]
    d=np.stack([-z[:,0]*z[:,1]*dw,dw*(1-z[:,1]**2)],1)/L[:,None]; d*=sgn[:,None]; l=np.sqrt((d**2).sum(1)); return d*np.minimum(1,1/np.maximum(l,1e-300))[:,None]
dA_=dend(-1.,nA);dB_=dend(1.,nB); isv=np.zeros(n,bool); isv[T.v]=True; lin_=(nB-nA)/2; dA_[isv]=lin_[isv];dB_[isv]=lin_[isv]
NCF=np.zeros((n,5,2)); M_=(nA+nB)/2; U_=(nB-nA)/2; Q_=(dB_+dA_)/2-U_; P_=(dB_-dA_)/2          # n_s(t)=sum_k NCF[s,k] t^k : cubic Hermite interpolation + NW (1-t^2)^2
NCF[:,0]=M_-P_/2; NCF[:,1]=U_-Q_/2; NCF[:,2]=P_/2; NCF[:,3]=Q_/2
gq=np.geomspace(1e-5,1,26); gg=np.unique(np.concatenate([-1+gq,1-gq])); MVg=np.cos(np.arange(ND)[:,None]*np.arccos(gg)[None,:]); q1=(1-gg**2)**2; pg=gg[None,:]**np.arange(5)[:,None]; ln_=np.abs(X[:,1:]).sum(1)+np.abs(G[:,1:]).sum(1); NW=np.zeros((n,2))
for z in range(0,n,8000):                       # choice of the bump NW: keep n_s away from the tangent
    S_=np.arange(z,min(z+8000,n)); DXg=X_[S_]@MVg;DYg=G_[S_]@MVg; spg=np.sqrt(DXg**2+DYg**2); ux,uy=DXg/spg,DYg/spg; wt=np.minimum(1,2.5*(1-np.abs(gg))+2*np.where(gg<0,T.s[S_,:1],T.s[S_,1:])); n0g=NCF[S_,:,0]@pg;n1g=NCF[S_,:,1]@pg
    def score(W_): a0,a1=n0g+W_[:,:1]*q1,n1g+W_[:,1:]*q1; return (ux*a1-uy*a0)/np.sqrt(a0*a0+a1*a1)/wt
    N_=np.zeros((len(S_),2)); best=score(N_).min(1); free=(best<.3)&(ln_[S_]>1e-3)&~isv[S_]
    for rnd in range(4):
        j=np.argmin(score(N_),1); i=np.arange(len(S_)); nx,ny=-uy[i,j],ux[i,j]; W_=N_.copy()
        for lam_ in (.05,.1,.25,.5,1.): w=W_+lam_*np.stack([nx,ny],1); s2=score(w).min(1); up=free&(s2>best*1.05+1e-4)&(np.abs(w).max(1)<2); best=np.where(up,s2,best); N_[up]=w[up]
    NW[S_]=N_
NCF[:,0]+=NW;NCF[:,2]-=2*NW;NCF[:,4]+=NW
flip=(((nA*nB).sum(1)<.3)&(ln_<1e-2)|(np.abs(nA-nB).max(1)>.03)&(ln_<1e-3))&~isv; ch0,ch1=X[:,1::2].sum(1),G[:,1::2].sum(1); lc=np.sqrt(ch0**2+ch1**2); z_=np.nonzero(flip)[0]; NCF[z_]=0; NCF[z_,0]=np.stack([-ch1[z_]/lc[z_],ch0[z_]/lc[z_]],1)
nrm=lambda v: np.sqrt(v[:,0]**2+v[:,1]**2)
def nT(st,t,d=4):                               # Taylor coefficients of n_s at t
    c0,c1,c2,c3,c4=[NCF[st,k_] for k_ in range(5)]; t=t[:,None]; o=[c0+t*(c1+t*(c2+t*(c3+t*c4)))]
    if d>0: o.append(c1+t*(2*c2+t*(3*c3+t*4*c4)))
    if d>1: o+=[c2+t*(3*c3+6*t*c4),c3+4*t*c4,c4]
    return o
def nval(st,t): v=nT(st,t,0)[0]; return v[:,0],v[:,1]
def nsup(o,R_): a2,a3,a4=nrm(o[2]),nrm(o[3]),nrm(o[4]); return nrm(o[1])+R_*(2*a2+R_*(3*a3+4*R_*a4)),2*a2+R_*(6*a3+12*R_*a4)       # sup|n'|, sup|n''| on a disc of radius R_
PN=3e-15*sum((1+k_)*nrm(NCF[:,k_]) for k_ in range(5))           # rounding error of n_s and n_s'
for z_,sg_ in ((0,-1.),(1,1.)):                  # s: distance of the end to the zero of D_s (only used to choose the cells)
    t_=np.full(n,sg_); i_=np.arange(n); n0_,n1_=nval(i_,t_); dn_=nT(i_,t_,1)[1]; dx_,dy_,ddx_,ddy_=ev(X_,t_),ev(G_,t_),ev(X_@DM,t_),ev(G_@DM,t_); D_=dx_*n1_-dy_*n0_; D1_=ddx_*n1_-ddy_*n0_+dx_*dn_[:,1]-dy_*dn_[:,0]
    sD=D_/np.maximum(np.abs(D1_),1e-300); T.s[:,z_]=np.minimum(T.s[:,z_],np.maximum(sD,1e-12))
# ---------- universal cells: graded towards both ends (ratio 1.2), levels l: bisected l times
RQ=1.2; K0_=4; KM=100; NB_=10; q4=RQ**-K0_; lo_=[];hi_=[]
def add(l,h): lo_.append(l);hi_.append(h); return len(lo_)-1
Lend=np.full(KM+2,-1);Lgr=Lend.copy();Rend=Lend.copy();Rgr=Lend.copy()
for k in range(K0_+1,KM+1): Lend[k]=add(-1,-1+RQ**-k); Rend[k]=add(1-RQ**-k,1)
for k in range(K0_,KM): Lgr[k]=add(-1+RQ**-(k+1),-1+RQ**-k); Rgr[k]=add(1-RQ**-k,1-RQ**-(k+1))
BK=np.array([add(-(1-q4)+2*(1-q4)*j/NB_,-(1-q4)+2*(1-q4)*(j+1)/NB_) for j in range(NB_)])
lo_=np.array(lo_);hi_=np.array(hi_); NU0=len(lo_); BLO,BWD=lo_,hi_-lo_; LMAX=5; ubase=[NU0*((1<<l)-1) for l in range(LMAX+1)]
lo2=np.concatenate([(lo_[:,None]+(hi_-lo_)[:,None]*np.arange(1<<l)/(1<<l)).ravel() for l in range(LMAX+1)]); wd2=np.concatenate([np.repeat((hi_-lo_)/(1<<l),1<<l) for l in range(LMAX+1)])
UC=lo2+wd2/2; UR=wd2/2+1e-15; NUc=len(UC); g_u=1-np.abs(UC); endc=np.zeros(NU0,bool); endc[Lend[Lend>=0]]=True; endc[Rend[Rend>=0]]=True      # the cells [UC-UR,UC+UR] of a state cover [-1,1]
g_r=np.maximum(g_u,np.concatenate([np.repeat(np.where(endc,hi_-lo_,0),1<<l) for l in range(LMAX+1)])); CL_=np.array([1,.5,.25,.125,.1,.1,.1]); RST=UR+np.maximum(np.minimum(2.1*g_r,.02+.3*g_r)*np.concatenate([np.full(NU0<<l,CL_[l]) for l in range(LMAX+1)]),1e-5)
QM=17
Vm=np.zeros((ND,ND)); Vm[0]=1                    # Vm[d,k]=T_k^(d)(1)/d! >= |T_k^(d)(x)|/d! on [-1,1]
for d in range(1,ND): Vm[d]=Vm[d-1]*np.maximum(np.arange(ND)**2.-(d-1)**2,0)/((2*d-1)*d)
eV=np.zeros((ND,ND))                             # rounding error of the three-term recurrence below: e_k=sum_j U_{k-j}(x) delta_j, |U_i|<=i+1
for d in range(ND):
    de=np.zeros(ND); de[2:]=4*U*(2*Vm[d,1:-1]+Vm[d,:-2]+(2*Vm[d-1,1:-1] if d else 0))+(2*eV[d-1,1:-1] if d else 0)
    for k in range(2,ND): eV[d,k]=(np.arange(k-1,0,-1)*de[2:k+1]).sum()
eV=eV*1.01+60*U*Vm                               # + the error of the scalar products with the table
RSTB=UR+.6; VT=np.zeros((QM,ND,NUc)); V3=np.zeros((ND,NUc));V3B=np.zeros((ND,NUc)); Vq=None       # VT[d,k,i]=T_k^(d)(UC_i)/d! ; V3, V3B: sup of |third derivative of T_k| on B(UC,RST), B(UC,RSTB) (the latter for degree<=9)
for d in range(ND):
    V=np.zeros((ND,NUc))
    if d==0: V[0]=1; V[1]=UC
    if d==1: V[1]=1
    for k in range(2,ND):
        V[k]=2*UC*V[k-1]-V[k-2]
        if d: V[k]+=2*Vq[k-1]
    Vq=V
    if d<QM: VT[d]=V
    if d>2:
        w=(np.abs(V)+eV[d][:,None])*(d*(d-1)*(d-2)); V3+=w*RST**(d-3)
        if d<10: V3B+=w*RSTB**(d-3)
V3B[10:]=1e25; del V,Vq,w
log('tables'); aX=np.abs(X);aG=np.abs(G); kq_=np.arange(ND); PE1,PE2=(aX+aG)@eV[1],2*((aX+aG)@eV[2]); PE0=(aX+aG)@eV[0]                                   # rounding errors of P', P'', P at the cell centres
PV=(aX[:,1:]+aG[:,1:])@((8*(kq_+1)*(kq_+2)+4*kq_**2)[1:]*U)                                                   # rounding error of a Clenshaw evaluation of P_s-P_s(const) at a real point of [-1.01,1.01]
kk_=lambda s: np.clip(np.ceil(np.log(1/(.2*s))/np.log(RQ)).astype(int),K0_+1,KM)
kL,kR=kk_(T.s[:,0]),kk_(T.s[:,1]); cnt0=kL+kR+NB_-2*K0_+2
def ubas(st,pos0,sid):                          # base cell number pos0 (from left to right) of the states st[sid]
    l=kL[st][sid];r=kR[st][sid]; pos=pos0
    return np.where(pos==0,Lend[l],np.where(pos<=l-K0_,Lgr[np.clip(l-pos,0,KM)],np.where(pos<l-K0_+1+NB_,BK[np.clip(pos-(l-K0_+1),0,NB_-1)],np.where(pos<l+r-2*K0_+NB_+1,Rgr[np.clip(pos-(l-K0_+1+NB_)+K0_,0,KM)],Rend[r]))))
def cells_(st,L,sid,u,R):                       # bounds on the disc B(UC,R) (R2 > R for the second point of the estimates), all rounding errors included
    ub=ubase[L]; un=NU0<<L; XX,GG=X[st],G[st]; sl_=slice(ub,ub+un); f=lambda C,V: (C@V[:,sl_])[sid,u-ub]; S_=st[sid]
    x1,y1,x2,y2=f(XX,VT[1]),f(GG,VT[1]),2*f(XX,VT[2]),2*f(GG,VT[2]); g0=f(GG,VT[0]); S3=np.sqrt(f(aX[st],V3)**2+f(aG[st],V3)**2); S3B=np.sqrt(f(aX[st],V3B)**2+f(aG[st],V3B)**2); sb=(S3B<1e12)&(R*1.5>RST[u]); S3=np.where(sb,S3B,S3); rlim=np.where(sb,RSTB[u],RST[u])
    TL=np.maximum(2*UR[u]+R,TF[S_]*(g_u[u]+np.where(UC[u]<0,T.s[S_,0],T.s[S_,1]))); R2=R+TL; o_=nT(S_,UC[u]); n0,n1=o_[0].T;nu0,nu1=o_[1].T; nl,nw=nsup(o_,R2); pn=PN[S_]; nl=nl+pn; nc=np.sqrt(n0**2+n1**2); ns=nc+R*nl+pn; nm=nc-R*nl-pn; e1,e2=PE1[S_],PE2[S_]
    p1=np.sqrt(x1**2+y1**2)+e1;p2=np.sqrt(x2**2+y2**2)+e2; P1=p1+R*p2+.5*R*R*S3; P2=p2+R*S3
    D=x1*n1-y1*n0; D1=x2*n1-y2*n0+x1*nu1-y1*nu0; D2=S3*ns+2*P2*nl+P1*nw; DL=D-R*np.abs(D1)-.5*R*R*D2-((e1+4*U*P1)*ns+P1*pn)-R*((e2+6*U*P2)*ns+e1*nl+(P2+P1)*pn)
    C2=np.abs(x2*n1-y2*n0)+e2*ns+P2*pn+R2*(S3*ns+P2*nl); CV=np.abs(x1*y2-y1*x2)+e1*P2+e2*P1+.5*R*R*S3*P2+P1*R2*S3
    return sid,u,R,(x1,y1,g0,n0,n1,nl,ns,P1,DL,p2+R2*S3,C2,CV,nm,nu0,nu1,nw,rlim,TL,R2)
LEV=np.zeros(n,int); TF=np.full(n,.15); act=np.arange(n); PM=np.zeros(n)        # PM: sup |P_s'| on [-1,1]
for l in range(LMAX):                           # the cells of a state are bisected until D_s varies little on a cell
    nxt=[]; w_=max(20,1200>>l); TF[act]=.15*CL_[l]                  # TF: size of the discs for the second point of the estimates (data, changed by the search)
    for z in range(0,len(act),w_):
        i=act[z:z+w_]; c_=cnt0[i]<<l; sid=np.repeat(np.arange(len(i)),c_); pos=np.arange(c_.sum())-np.repeat(np.cumsum(c_)-c_,c_); u=ubase[l]+(ubas(i,pos>>l,sid)<<l)+(pos&((1<<l)-1)); Q=cells_(i,l,sid,u,UR[u]*1.3)[3]
        (np.maximum.at(PM,i[sid],Q[7]) if l==0 else None); q=np.full(len(i),9.); np.minimum.at(q,sid,Q[8]/np.maximum(Q[0]*Q[4]-Q[1]*Q[3],1e-300)); nxt.append(i[q<.4])
    act=np.concatenate(nxt); LEV[act]=l+1; TF[act]=.15*CL_[l+1]
    if len(act)==0: break
cnt=cnt0<<LEV; ORD=np.argsort(LEV,kind='stable'); off_=np.concatenate([[0],np.cumsum(cnt[ORD])]); off=np.zeros(n,int); off[ORD]=off_[:-1]; NC=int(off_[-1]); log('cells',NC,'levels',np.bincount(LEV))
ub_=np.array(ubase)
def uids(st):
    c_=cnt[st]; sid=np.repeat(np.arange(len(st)),c_); pos=np.arange(c_.sum())-np.repeat(np.cumsum(c_)-c_,c_); L=LEV[st][sid]; return sid,pos,ub_[L]+(ubas(st,pos>>L,sid)<<L)+(pos&((1<<L)-1))
def uidp(st,pos): L=LEV[st]; return ub_[L]+(ubas(st,pos>>L,np.arange(len(st)))<<L)+(pos&((1<<L)-1))
def flat(st): c_=cnt[st]; return np.repeat(off[st]-np.cumsum(c_)+c_,c_)+np.arange(c_.sum())
def cells(st,TH): sid,pos,u=uids(st); ix=flat(st); return (ix,)+cells_(st,LEV[st[0]],sid,u,(UR[u]+TH[ix])*(1+1e-12))           # states of one level
lq=np.log(RQ)
def locate(st,t):                               # number of the cell of state st that contains t (checked at the end)
    l,r=kL[st],kR[st]; g=np.maximum(1+t,1e-300);h=np.maximum(1-t,1e-300); pl=np.maximum(l-np.floor(-np.log(g)/lq).astype(int),0); pr=l-K0_+1+NB_+np.minimum(np.floor(-np.log(h)/lq).astype(int),r)-K0_
    pb=l-K0_+1+np.clip(np.floor((t+1-q4)/(2*(1-q4)/NB_)).astype(int),0,NB_-1); out=np.where(g<=q4,pl,np.where(h<=q4,pr,pb)); L=LEV[st]; i=np.nonzero(L>0)[0]
    if len(i): ps=out[i]; b_=ubas(st[i],ps,np.arange(len(i))); out[i]=(ps<<L[i])+np.clip(np.floor((t[i]-BLO[b_])/BWD[b_]*(1<<L[i])).astype(int),0,(1<<L[i])-1)
    return out
# =====================================================================================================================
# PART 3. Edges: E(t')=H(P_s(A(t')))-P_c(t') is bounded on the cells of the child c (A affine or piecewise polynomial)
# =====================================================================================================================
p,c,al,be,kind=[v.copy() for v in T.e]; m=len(p); rep=np.zeros(m,bool); rep[np.unique(c,return_index=True)[1]]=True; rep[c==0]=False
o=np.argsort(c,kind='stable'); p,c,al,be,kind,rep=p[o],c[o],al[o],be[o],kind[o],rep[o]; abe=np.abs(be)*(1+1e-15)
E0=np.zeros(m);Er=np.zeros(m); dgs=ND-1-np.argmax((aX+aG)[:,::-1]>0,1); DGE=np.maximum(np.maximum(2*dgs[p],dgs[c]),2); X0=X.copy();G0=G.copy();X0[:,0]=0;G0[:,0]=0
def evr(C,t,K):                                 # Clenshaw (degree K, no constant term) and a running bound of its rounding error: every step errs by <=U(4|b_{j+1}|+|b_{j+2}|+|b_j|), |T_j|<=1
    t2=2*t; u=np.zeros(np.broadcast_shapes(C[:,:1].shape,t.shape)); v=u.copy(); s_=u.copy()
    for j in range(K,0,-1): w=t2*v; w-=u; w+=C[:,j:j+1]; u=v; v=w; s_+=np.abs(v)
    return t*v-u,6.5*U*s_
F=np.nonzero(rep)[0]; F=F[np.argsort(DGE[F],kind='stable')]; z=0
while z<len(F):                                 # first-parent edges: A(t)=al+be*t, E is a polynomial of degree DGE; |E|<=E0+Er on [-1,1], Er: the part that grows off [-1,1]
    N_=int(DGE[F[min(z+2000,len(F)-1)]]); f=F[z:z+max(100,min(2000,120000//(2*N_)))]; z+=len(f); N_=int(DGE[f].max()); NE=2*N_; tq=np.cos(np.pi*(np.arange(NE)+.5)/NE)[None,:]; LEB=1.416              # sup over [-1,1] <= max over NE Chebyshev nodes / cos(pi N_/(2 NE))
    P,C=p[f],c[f]; tt=al[f][:,None]+be[f][:,None]*tq; Kp,Kc=int(dgs[P].max()),int(dgs[C].max()); xv,ex=evr(X0[P],tt,Kp);yv,ey=evr(G0[P],tt,Kp); cx,cy=ev(X0[P],al[f]),ev(G0[P],al[f])
    xv-=cx[:,None];yv-=cy[:,None]; xc=X[P,0]+cx;yc=G[P,0]+cy; q0,f0=evr(X0[C],tq,Kc);q1,f1=evr(G0[C],tq,Kc); e0=-a*(2*xc[:,None]+xv)*xv+b*yv-q0; e1=xv-q1; HP=2*a*(np.abs(xc)+np.abs(xv).max(1))+1+b
    k0=1-a*xc*xc+b*yc-X[C,0];k1=xc-G[C,0]; m0=e0.mean(1);m1=e1.mean(1); E0[f]=np.abs(k0+m0)+np.abs(k1+m1)+4e-15; e0-=m0[:,None];e1-=m1[:,None]; wx=2*a*(np.abs(xc)[:,None]+np.abs(xv))+1
    Er[f]=LEB*((np.sqrt(e0**2+e1**2)+wx*ex+b*ey+f0+f1+4e-15*np.abs(xv)+1e-15*np.abs(yv)).max(1)+HP*2.5*U*np.where((al[f]!=0)|(np.abs(be[f])!=1),PM[P],0)+2*U*PM[C])
del X0,G0; DGE=DGE.astype(float); log('first-parent edges',len(F),'E0/W0',np.quantile(E0[F]/W0,[.5,.99,1]),'Er',np.quantile(Er[F],[.5,.9,.99,1]),'deg',dgs.mean())
MG=np.nonzero(~rep)[0]; MG=MG[np.argsort(np.maximum(dgs[p[MG]],dgs[c[MG]]),kind='stable')]; mcnt=cnt[c[MG]]; moff=np.concatenate([[0],np.cumsum(mcnt)]); NMP=int(moff[-1])
kdeg=lambda P_,C_: max(int(max(dgs[P_].max(),dgs[C_].max())),2)+1          # number of coefficients needed for these states
def march(E):                                   # roots A(u) at the centres of the base cells, for the merging edges E
    P,C=p[E],c[E]; M=len(E); l,r=kL[C],kR[C]; out=np.zeros((M,int(cnt0[C].max()))); K_=kdeg(P,C); x1,y1,x2,y2=X[P][:,:K_],G[P][:,:K_],X_[P][:,:K_],G_[P][:,:K_]; XC,GC=X[C][:,:K_],G[C][:,:K_]; A=al[E]+be[E]; u0=np.ones(M)
    def step(mask,uid,pos,A,u0,dA):
        i=np.nonzero(mask)[0]
        if len(i)==0: return
        ui=uid[i]; u=UC[ui]; Px=(XC[i]*VT[0][:K_,ui].T).sum(1);Py=(GC[i]*VT[0][:K_,ui].T).sum(1); Dx=(XC[i]*VT[1][:K_,ui].T).sum(1);Dy=(GC[i]*VT[1][:K_,ui].T).sum(1); n0,n1=nval(C[i],u); z=A[i]+dA[i]*(u-u0[i]); D=Dx*n1-Dy*n0; lim=.5*np.abs(dA[i]*(u-u0[i]))+1e-9
        for it in range(4):
            x,y,dx,dy=ev(x1[i],z),ev(y1[i],z),ev(x2[i],z),ev(y2[i],z); ff=(1-a*x*x+b*y-Px)*n1-(x-Py)*n0; gg=(-2*a*x*dx+b*dy)*n1-dx*n0; z=z-np.clip(ff/gg,-lim,lim)
        A[i]=z;dA[i]=D/gg;u0[i]=u; out[i,pos[i]]=z
    Dx=X_[C].sum(1);Dy=G_[C].sum(1); n0=nB[C][:,0];n1=nB[C][:,1]; x,y,dx,dy=ev(x1,A),ev(y1,A),ev(x2,A),ev(y2,A); dA=(Dx*n1-Dy*n0)/((-2*a*x*dx+b*dy)*n1-dx*n0)
    for k in range(KM,K0_-1,-1):
        step(r==k,np.where(r==k,Rend[np.minimum(r,KM)],0),l+r-2*K0_+NB_+1,A,u0,dA)
        if k<KM: step(r>k,np.full(M,Rgr[k]),l-K0_+1+NB_+k-K0_,A,u0,dA)
    for j in range(NB_-1,-1,-1): step(np.ones(M,bool),np.full(M,BK[j]),l-K0_+1+j,A,u0,dA)
    for k in range(K0_,KM+1):
        if k<KM: step(l>k,np.full(M,Lgr[k]),l-k,A,u0,dA)
        step(l==k,np.where(l==k,Lend[np.minimum(l,KM)],0),0*l,A,u0,dA)
    return out
def smul(A,B,q):                                # product of truncated series (arrays [...,q+1])
    R=np.zeros(np.broadcast_shapes(A.shape,B.shape))
    for i in range(q+1): R[...,i:]+=A[...,i:i+1]*B[...,:q+1-i]
    return R
def ptay(C,t,rh,q):                             # Taylor coefficients of the Chebyshev series C at t, variable (x-t)/rh
    N=len(t); u=np.zeros((N,q+1));v=np.zeros((N,q+1)); t2=(2*t)[:,None]; r2=(2*rh)[:,None]
    for j in range(C.shape[1]-1,0,-1): w=t2*v-u; w[:,1:]+=r2*v[:,:-1]; w[:,0]+=C[:,j]; u,v=v,w
    R=t[:,None]*v-u; R[:,1:]+=rh[:,None]*v[:,:-1]; R[:,0]+=C[:,0]; return R
NA_=5; NB2=8                                    # A is a polynomial of degree NA_-1 (small discs) or NB2-1
MU0=np.array([1.005,1.02,1.05,1.1,1.2,1.3,1.45,1.62,1.8,2.,2.3,2.62,3.]); MUV=MU0[None,:]**np.arange(ND)[:,None]; TBL=(aX[:,1:]+aG[:,1:])@MUV[1:]; TBR=40*U*((aX+aG)[:,1:]@(MUV*(kq_[:,None]+2)**2)[1:]); TE=(aX+aG)@eV[:QM].T
def rhoE(c_,r_):                                # Bernstein parameter of an ellipse with foci +-1 that contains B(c_,r_), c_ real
    s_=np.minimum(np.abs(c_),1.)+0.; q_=np.maximum(np.abs(c_)-1,0)+r_; w=np.sqrt((1-s_)**2+q_**2); A_=(np.sqrt((s_+1)**2+q_**2)+w+q_*(1-(1-s_)/np.maximum(w,1e-300)))/2*(1+1e-15); return (A_+np.sqrt(np.maximum(A_*A_-1,0)))*(1+1e-12)
IM=len(MU0)-1
# a first-parent edge with small |be|: E=(Chebyshev sum up to degree QE)+(rest); the coefficients of the rest are <=2 M RE^-k; the rest and its derivative are <=TE0, TE1 on the ellipse of parameter SE
SE=1.35; QE=DGE.copy(); TE0=np.zeros(m);TE1=np.zeros(m)
for ro in (2.,3.,4.,6.,9.,14.,22.,35.,60.):
    P,C=p[F],c[F]; i1=np.searchsorted(MU0,rhoE(al[F],abe[F]*(ro+1/ro)/2)); Mp=TBL[P,np.minimum(i1,IM)]; xa=np.abs(ev(X[P],al[F]))+1e-12; M=(a*(2*xa+2*Mp)+b+1)*2*Mp; sr_=SE/ro
    for q in (3,4,5,6,8,10,12,14,17,20,24,28,34,40,50):
        t0=2*M*sr_**(q+1)/(1-sr_); t1=t0*(q+1)**2*4/(1-sr_)**2; ok=(i1<=IM)&(q>=dgs[C])&(t1<1e-17)&(q<QE[F]); i=F[ok]; QE[i]=q; TE0[i]=t0[ok]; TE1[i]=t1[ok]
def smul2(As,B,q,na):
    R=np.zeros_like(B)
    for i in range(1,min(na,q+1)): R[:,i:]+=As[:,i:i+1]*B[:,:q+1-i]
    return R
def comp(S,As,q,na):
    R=np.zeros_like(S); R[:,0]=S[:,q]
    for k in range(q-1,-1,-1): R=smul2(As,R,q,na); R[:,0]+=S[:,k]
    return R
def high(Aa,Ba,q):                              # sum_{i+j>q} Aa_i Ba_j  (the part of a product that smul drops)
    cs=np.cumsum(Ba[:,::-1],1); return (Aa[:,1:]*cs[:,:q]).sum(1)
NR=13                                           # rows of a merge record:
I_as,I_ai,I_a2,I_e0,I_et,I_en,I_e1,I_e1n,I_tl,I_Rh,I_jm,I_Dc,I_L=range(NR)
def rser(s_,t_,r_):                             # rounding errors of ptay(C_s,t,r): (constant coefficient, sum of the others); the d-th one scales like r^d
    f=lambda q: (lambda i1: np.where(i1<=IM,TBR[s_,np.minimum(i1,IM)],np.inf))(np.searchsorted(MU0,rhoE(t_,2*q))); e0=f(r_); e1=e0.copy()
    for q in (.001,.003,.01,.03,.1): e1=np.minimum(e1,np.where(q>r_,r_/q*f(q),np.inf))
    return e0,e1
def ev_merge(C_,P_,uid,u,Rh,z0,q):              # local map A(u+Rh*zeta)=z0+rh*(zeta+a2 zeta^2+..) on B(u,Rh) and bounds of E there; returns rows, coefficients, rh
    N=len(C_); na=4 if q<8 else NA_ if q<12 else NB2; K_=kdeg(P_,C_)
    if uid is not None:
        px=np.empty((N,q+1));py=px.copy(); Rk=Rh[:,None]**np.arange(q+1)
        for s_ in range(0,N,8000): sl=slice(s_,s_+8000); w=VT[:q+1,:K_][:,:,uid[sl]]; px[sl]=np.einsum('ik,dki->id',X[C_[sl],:K_],w)*Rk[sl];py[sl]=np.einsum('ik,dki->id',G[C_[sl],:K_],w)*Rk[sl]
        ec0=TE[C_,0]; ec=(TE[C_][:,1:q+1]*Rk[:,1:]).sum(1)
    else: px=ptay(X[C_,:K_],u,Rh,q);py=ptay(G[C_,:K_],u,Rh,q); ec0,ec=rser(C_,u,Rh)
    n0=np.zeros_like(px);n1=np.zeros_like(px); o_=nT(C_,u)
    for d_ in range(min(5,q+1)): n0[:,d_]=o_[d_][:,0]*Rh**d_;n1[:,d_]=o_[d_][:,1]*Rh**d_
    D=(px[:,1]*n1[:,0]-py[:,1]*n0[:,0]); XP,GP=X[P_,:K_],G[P_,:K_]; x=ptay(XP,z0,np.ones(N),1);y=ptay(GP,z0,np.ones(N),1); rh=D/((-2*a*x[:,0]*x[:,1]+b*y[:,1])*n1[:,0]-x[:,1]*n0[:,0])
    x=ptay(XP,z0,rh,q);y=ptay(GP,z0,rh,q); h=-a*smul(x,x,q)+b*y; h[:,0]+=1
    As=np.zeros((N,q+1)); As[:,1]=1.; lin=(h[:,1]*n1[:,0]-x[:,1]*n0[:,0])
    for d in range(1,na): w_=d+1; f=smul(comp(h[:,:w_],As[:,:w_],d,na)-px[:,:w_],n1[:,:w_],d)-smul(comp(x[:,:w_],As[:,:w_],d,na)-py[:,:w_],n0[:,:w_],d); As[:,d]-=f[:,d]/lin; As[:,d]=np.where((d>1)&(np.abs(As[:,d]*lin)<2e-15),0,As[:,d])
    a1=np.abs(As); ar=np.abs(rh)/Rh; sd=sum(d*a1[:,d] for d in range(2,na)); sup1=ar*(a1[:,1]+sd); inf1=ar*(a1[:,1]-sd); sup2=ar/Rh*sum(d*(d-1)*a1[:,d] for d in range(2,na)); alf=a1[:,1:na].sum(1)
    H0=comp(h,As,q,na)-px;H1=comp(x,As,q,na)-py; f=smul(H0,n1,q)-smul(H1,n0,q); k=np.arange(1,q+1); dx=np.zeros_like(px);dy=np.zeros_like(py); dx[:,:-1]=px[:,1:]*k;dy[:,:-1]=py[:,1:]*k; nn=smul(dx,H1,q)-smul(dy,H0,q)
    ep0,ep=rser(P_,z0,alf*np.abs(rh)); ak=alf[:,None]**np.arange(q+1)          # rounding errors: pc (constant term), pr (the others)
    pc=4e-15+ec0+8*ep0; pr=8*ep+ec+300*U*(((np.abs(h)+np.abs(x))*ak)[:,1:]*(k+1)).sum(1)
    En=np.sqrt(H0**2+H1**2); tl=np.full(N,np.inf) # Cauchy estimate of the dropped terms: E is analytic on |w|<=R0
    for R0 in (.01,.03,.1,.2,.3,.45,.6,Rh*8,Rh*16,Rh*40,Rh*120):
        lm=R0/Rh; ok=(lm>1.5)&(R0<1); ra=np.abs(rh)*sum(a1[:,d]*lm**d for d in range(1,na)); i1=np.searchsorted(MU0,rhoE(z0,ra));i2=np.searchsorted(MU0,rhoE(u,R0)); ok&=(i1<=IM)&(i2<=IM)
        Mp=TBL[P_,np.minimum(i1,IM)];Mc=TBL[C_,np.minimum(i2,IM)]; B=(a*(2*np.abs(x[:,0])+2*Mp)+b+1)*2*Mp+2*Mc+En[:,0]+1e-12; tl=np.minimum(tl,np.where(ok,B*lm**-(q+1.)/(1-1/lm),np.inf))
    nn_=np.sqrt(n0**2+n1**2); N0=nn_.sum(1); dn=np.sqrt(dx**2+dy**2); kq=np.arange(q+1); T_=tl+pr; t1=(tl*2+pr)*(q+2)/Rh; e0=En.sum(1); dEn=En*kq; w0=np.zeros_like(H0);w1=w0.copy();w0[:,:-1]=H0[:,1:]*k;w1[:,:-1]=H1[:,1:]*k; dE=np.sqrt(w0**2+w1**2)
    e_0=e0+T_+pc; e_t=np.abs(f).sum(1)+high(En,nn_,q)+(T_+pc)*N0; e_n=(np.abs(nn).sum(1)+high(dn,En,q)+(dn.sum(1)+t1*Rh)*(T_+pc))/Rh+t1*e0; e_1=dEn.sum(1)/Rh+t1; e_1n=(np.abs(smul(w0,n1,q)-smul(w1,n0,q)).sum(1)+high(dE,nn_,q))/Rh+t1*N0
    return np.stack([sup1,inf1,sup2,e_0,e_t,e_n,e_1,e_1n,tl,Rh,0*Rh,np.abs(D)/Rh,0*Rh])*1.00001,As,rh
def atz(As,rh,z0,z,na): return z0+rh*sum(As[:,d]*z**d for d in range(1,na))
MZ=np.zeros((3,NMP)); MR=np.zeros((NR-1,NMP),np.float32); nsub=0       # MZ: A at the centre, at the left and at the right end of the cell
def put(ix,z0,zl,zr,r_): r_=r_[:NR-1].copy(); r_[I_ai]*=1-2e-5; r_*=1+2e-7; r_[I_ai]*=1-4e-7;r_[I_Rh]*=1-1.1e-5; r_[I_Dc]*=1-2e-5; MZ[0,ix]=z0;MZ[1,ix]=zl;MZ[2,ix]=zr;MR[:,ix]=r_
def newt(C_,P_,u,z,it=3):
    o1=np.ones(len(u)); K_=kdeg(P_,C_) if len(u) else 3; Px,Py=ptay(X[C_,:K_],u,o1,1),ptay(G[C_,:K_],u,o1,1); n0,n1=nval(C_,u); XP,GP=X[P_,:K_],G[P_,:K_]
    for i in range(it): x,y=ptay(XP,z,o1,1),ptay(GP,z,o1,1); z=z-((1-a*x[:,0]**2+b*y[:,0]-Px[:,0])*n1-(x[:,0]-Py[:,0])*n0)/((-2*a*x[:,0]*x[:,1]+b*y[:,1])*n1-x[:,1]*n0)
    return z
def dAc(C_,P_,u,z):
    o1=np.ones(len(u)); Px,Py,x,y=ptay(X[C_],u,o1,1),ptay(G[C_],u,o1,1),ptay(X[P_],z,o1,1),ptay(G[P_],z,o1,1); n0,n1=nval(C_,u); return (Px[:,1]*n1-Py[:,1]*n0)/((-2*a*x[:,0]*x[:,1]+b*y[:,1])*n1-x[:,1]*n0)
def subcells(C_,P_,u,z0,zs,Rw,nd,it):           # nd sub-cells of the cells u, each with its own polynomial; worst case of all rows, mismatch at the inner junctions
    N=len(u); h_=np.repeat(UR[u],nd); k=np.tile((2*np.arange(nd)+1-nd)/nd,N); us=np.repeat(UC[u],nd)+k*h_; Cn,Pn=np.repeat(C_,nd),np.repeat(P_,nd); zs=newt(Cn,Pn,us,zs,it); Rs=h_/nd*(1+1e-9)+1e-15+np.repeat(Rw,nd); out=[];zl=[];zr=[]
    for w in range(0,len(us),15000): sl=slice(w,w+15000); r_,As,rh=ev_merge(Cn[sl],Pn[sl],None,us[sl],Rs[sl],zs[sl],12); e_=h_[sl]/nd/Rs[sl]; out.append(r_); zl.append(atz(As,rh,zs[sl],-e_,NB2)); zr.append(atz(As,rh,zs[sl],e_,NB2))
    r2=np.concatenate(out,1).reshape(NR,N,nd); zl=np.concatenate(zl).reshape(N,nd);zr=np.concatenate(zr).reshape(N,nd); new=r2.max(2); new[I_ai]=r2[I_ai].min(1);new[I_Dc]=r2[I_Dc].min(1);new[I_Rh]=UR[u]+Rw
    jm=np.abs(zr[:,:-1]-zl[:,1:]).max(1) if nd>1 else 0*z0; jm=np.maximum(jm,np.abs(zs.reshape(N,nd)[:,nd//2]-z0) if nd%2 else np.abs(zr[:,nd//2-1]-z0)); jm=np.where(((zr-zl)*np.sign(zr[:,-1:]-zl[:,:1])>2*jm[:,None]).all(1),jm,np.inf); new[I_jm]=jm+5e-16+5e-16*new[I_as]; return new,zl[:,0],zr[:,-1]
def merge_block(ix):
    global nsub
    E=MG[ix]; C,P=c[E],p[E]; cen=march(E); sid,pos,u=uids(C); C_,P_=C[sid],P[sid]; L_=LEV[C_]; z0=cen[sid,pos>>L_]; i=np.nonzero(L_>0)[0]
    if len(i): u_=ubas(C,pos>>L_,sid)[i]; z0[i]=newt(C_[i],P_[i],UC[u[i]],z0[i]+dAc(C_[i],P_[i],UC[u_],z0[i])*(UC[u[i]]-UC[u_]),5)
    fl=moff[ix[0]]+np.arange(len(sid)); gs=g_u[u]+np.where(UC[u]<0,T.s[C_,0],T.s[C_,1]); Rh=UR[u]+np.minimum(.2*gs,.03)
    again=np.zeros(len(Rh),bool)
    for sel,q in ((Rh<3e-5,5),((Rh>=3e-5)&(Rh<3e-4),8),((Rh>=3e-4)&(Rh<.015),12),(Rh>=.015,16)):
        i=np.nonzero(sel|again if q==8 else sel)[0]
        if len(i)==0: continue
        na=4 if q<8 else NA_ if q<12 else NB2; r_,As,rh=ev_merge(C_[i],P_[i],u[i],UC[u[i]],Rh[i],z0[i],q); z=UR[u[i]]/Rh[i]
        if q==5: k=(r_[I_tl]<np.minimum(.01*W0,.003*r_[I_Dc]*gs[i]))&(r_[I_ai]>.3*r_[I_as]); again[i[~k]]=True; i=i[k]; r_=r_[:,k];As=As[k];rh=rh[k];z=z[k]
        put(fl[i],z0[i],atz(As,rh,z0[i],-z,na),atz(As,rh,z0[i],z,na),r_)
        for nd in (4,16):                        # difficult cells are subdivided
            j=np.nonzero(MR[I_tl,fl[i]]>np.minimum(.03*W0,.01*MR[I_Dc,fl[i]]*gs[i]))[0]
            if len(j)==0: break
            nsub+=len(j)*nd; jj=np.repeat(j,nd); ii=i[j]; kz=np.tile((2*np.arange(nd)+1-nd)/nd,len(j))*UR[u[i[jj]]]/Rh[i[jj]]; zs=atz(As[jj],rh[jj],z0[i[jj]],kz,na); new,zl,zr=subcells(C_[ii],P_[ii],u[ii],z0[ii],zs,np.minimum(.05*gs[ii],.0075),nd,3); put(fl[ii],z0[ii],zl,zr,new)
def pinfo(j): e_=np.searchsorted(moff,j,side='right')-1; C_=c[MG[e_]]; u=uidp(C_,j-moff[e_]); return e_,C_,u,g_u[u]+np.where(UC[u]<0,T.s[C_,0],T.s[C_,1])
def bad_pair(r,gs): D=r[I_Dc]; return ~np.isfinite(r[I_en])|(r[I_ai]<.3*r[I_as])|(r[I_e1n]>.1*D)|(r[I_et]>.02*D*gs)|(r[I_et]/D*(r[I_e0]+r[I_et]/D)>.05*W0)
def remerge(j,Rw):                              # recompute the pairs j on discs of radius UR+Rw, subdividing as long as needed
    e_,C_,u,gs=pinfo(j); P_=p[MG[e_]]; z0=MZ[0,j].copy(); todo=np.arange(len(j))
    for nd in (1,3,9,27,81):
        t_=todo; zs=np.repeat(z0[t_],nd)
        if nd>1: zs=zs+np.repeat(dAc(C_[t_],P_[t_],UC[u[t_]],z0[t_])*UR[u[t_]],nd)*np.tile((2*np.arange(nd)+1-nd)/nd,len(t_))
        new,zl,zr=subcells(C_[t_],P_[t_],u[t_],z0[t_],zs,Rw[t_],nd,0 if nd==1 else 6); put(j[t_],z0[t_],zl,zr,new); todo=t_[bad_pair(new,gs[t_])|(new[I_tl]>np.minimum(.03*W0,.01*new[I_Dc]*gs[t_]))]
        if len(todo)==0: break
    return len(todo)
for z in range(0,len(MG),100): merge_block(np.arange(z,min(z+100,len(MG))))
log('merging edges',len(MG),'pairs',NMP,'sub-cells',nsub)
bd=[]
for z in range(0,NMP,500000): j=np.arange(z,min(z+500000,NMP)); r_=MR[:,j]; bd.append(j[bad_pair(r_,pinfo(j)[3])|(r_[I_en]>3*W0)])
bd=np.concatenate(bd); nl_=0
for z in range(0,len(bd),4000): j=bd[z:z+4000]; nl_+=remerge(j,.03*pinfo(j)[3])
log('recomputed',len(bd),'left',nl_)
VT=VT[:3].copy(); del X_,G_
# =====================================================================================================================
# PART 4. The inequalities for all pairs (edge, cell of the child), and the fold edges
# =====================================================================================================================
ebeg=np.searchsorted(c,np.arange(n)); eend=np.searchsorted(c,np.arange(n),side='right'); midx=np.full(m,-1); midx[MG]=np.arange(len(MG)); loc=np.zeros(n,int); sgb=np.sign(be)
hyp=lambda q,r: np.sqrt(q*q+r*r)
def pairs(S_ch,TH,MU,DLg):                      # all incoming edges of the states S_ch (one level); see README section 4 for the notation
    ix,sid,u,R,Q=cells(S_ch,TH); loc[S_ch]=np.cumsum(cnt[S_ch])-cnt[S_ch]; THc=TH[ix]; ne_=eend[S_ch]-ebeg[S_ch]; e=np.repeat(ebeg[S_ch]-np.cumsum(ne_)+ne_,ne_)+np.arange(ne_.sum())
    if len(e)==0: return None
    C=c[e]; cn=cnt[C]; eid=np.repeat(np.arange(len(e)),cn); k=np.arange(cn.sum())-np.repeat(np.cumsum(cn)-cn,cn); f=loc[C][eid]+k; E=e[eid]; uu=u[f]; R=R[f]; Th=THc[f]; x1,y1,g0,n0,n1,nl,ns,P1,DL,P2,C2,CV,nm,nu0,nu1,nw,rlim,TL,RT=[v[f] for v in Q]; P=p[E]
    mg=midx[E]>=0; j=moff[midx[E[mg]]]+k[mg]; cc=al[E]+be[E]*UC[uu]; zl=cc-be[E]*UR[uu]; zr=cc+be[E]*UR[uu]; as_=abe[E].copy(); ai=abe[E]*(1-1e-14); a2=0*cc; jm=0*cc
    cc[mg],zl[mg],zr[mg]=MZ[:,j]; M_=MR[:,j].astype(float); as_[mg]=M_[I_as];ai[mg]=M_[I_ai];a2[mg]=M_[I_a2];jm[mg]=M_[I_jm]; lo=np.minimum(zl,zr);hi=np.maximum(zl,zr); ex=np.maximum(np.maximum(-1-lo,hi-1),0)+1e-15
    g1_=(1+np.clip(lo,-1,1))*1e-9;g2_=(1-np.clip(hi,-1,1))*1e-9; lo=np.clip(lo,-1,1)+g1_;hi=np.clip(hi,-1,1)-g2_; ex=ex+1.1*np.maximum(g1_,g2_); i_lo=off[P]+locate(P,lo);i_hi=off[P]+locate(P,hi); w=int((i_hi-i_lo).max()); DP=DLg[i_lo].copy()
    for z in range(1,w+1): DP=np.minimum(DP,DLg[np.minimum(i_lo+z,i_hi)])
    muD=MU[P]/DP; o_=nT(P,cc); np0,np1=o_[0].T; pn=PN[P]; js=50*jm; N1s,N2s=nsup(o_,as_*RT+js);      # js: sum of the jumps between the centre and any point (<=81 pieces)
    N1s=N1s+pn; sA=np.sign(be[E])*as_; d0,d1=o_[1].T*sA; npd=as_*N1s; nd2=as_*as_*N2s+a2*N1s
    n0p=np.abs(np0)+RT*npd+js*N1s+pn; n1c=np.abs(n1)+R*nl; y1b=np.abs(y1)+PE1[C][eid]+RT*P2; gb=np.abs(g0)+RT*y1b
    v0=-2*a*g0*np0+b*np1; w0=-2*a*(y1*np0+g0*d0)+b*d1; V1=hyp(2*a*(y1b*n0p+gb*npd)+b*npd,npd); V2=2*a*(P2*n0p+2*y1b*npd+gb*nd2)+(b+1)*nd2; V0=hyp(v0,np0)+RT*V1+4*pn
    K0=np.abs(v0*n1-np0*n0)+(4*js*N1s+9*pn+2.9*PE0[C][eid]*n0p)*ns+4*PN[C][eid]*V0; dK=np.abs(w0*n1-d0*n0)+4*((as_-ai)*N1s+as_*js*N2s+as_*pn)*ns+2.9*(PE1[C][eid]*n0p+PE0[C][eid]*npd)*ns; K1=np.abs(w0*n1-d0*n0+v0*nu1-np0*nu0)+(dK-np.abs(w0*n1-d0*n0))+V0*2*PN[C][eid]
    K=K0+R*K1+.5*R*R*(V2*ns+2*V1*nl+V0*nw); Kt=dK+RT*(V2*ns+V1*nl)
    xm=np.abs(UC[uu])+UR[uu]
    def grow(q): y_=1-(xm+q)**2; return np.minimum(np.sqrt(2*q),q/np.sqrt(np.where(y_>1e-300,y_,1e-300)))*(1+1e-9)+1e-15           # log of the Bernstein parameter of the points at distance <=q from the cell
    def erb(q): w=grow(q); z_=w<np.log(SE); d_=np.where(z_,QE[E],DGE[E]); v=(Er[E]+TE0[E])*np.exp(d_*w); return v+TE0[E]*z_,v*d_*d_+TE1[E]*z_   # the non-constant part of E and E' there
    tc=1.7*((E0[E]+erb(Th)[0])*ns+muD*K+muD*muD*a*n0p*n0p*n1c)/np.abs(DL)+1.2e-5*Th; er,e1=erb(Th+tc); tc[mg]=np.inf
    e0=E0[E]+er; et=e0*ns; en=e0*(P1+TL*P2); e1n=e1*ns
    e0[mg]=M_[I_e0];et[mg]=M_[I_et];en[mg]=M_[I_en];e1[mg]=M_[I_e1];e1n[mg]=M_[I_e1n]; Rm=np.full(len(E),np.inf); Rm[mg]=M_[I_Rh]
    KK=K+2*a*e0*n0p*n1c; s_=et+muD*KK+muD*muD*a*n0p*n0p*n1c; den=DL-e1n-muD*Kt; C2e=C2+nl*e1; tau=2.2*s_/(den+np.sqrt(np.maximum(den*den-2.2*C2e*s_,0)))+1e-30;      # the smaller root of den tau-C2e tau^2/2=1.1 s
    tau=np.where(mg,np.maximum(tau,3.4*as_/ai*et/den+1.3*jm/ai),tau); tau=np.maximum(tau,1e-5*Th)
    r=as_*tau; ET=et+e1n*tau+.5*nl*e1*tau*tau; E1N=e1n+nl*tau*e1; sg=V0+2*a*e0*n0p
    mn=en+tau*(C2*e0+P2*ET)/nm+.5*CV*tau*tau+MU[P]*b*as_+muD*((E1N+tau*C2)*sg+(e1+tau*P2)*(KK+tau*Kt))/nm+muD*muD*a*n0p*n0p*y1b
    sl=np.where(k==0,-1.,np.where(k==cn[eid]-1,1.,0.)); q=sgb[E]*sl; kd=kind[E]; ret=(sl!=0)&((kd==0)|(kd==1)&(q<0)|(kd==2)&(q>0)); xe=np.where(sl<0,zl,zr); need=as_*Th+r+ex+jm+np.where(ret,np.abs(xe-q)+1e-15,0)       # ret: an end of the child that lies over an end of the parent
    return dict(ue=e,E=E,k=k,eid=eid,C=C[eid],P=P,mg=mg,j=j,uu=uu,Th=Th,R=R,i_lo=i_lo,i_hi=i_hi,w=w,lo=lo,hi=hi,zl=zl,zr=zr,as_=as_,ai=ai,jm=jm,tau=tau,tc=tc,Rm=Rm,den=den,DP=DP,nm=nm,C2e=C2e,s=s_,TL=TL,rlim=rlim,mn=mn,need=need,et=et,e1n=e1n,DL=DL,ret=ret,sl=sl,q=q,nn=need-ex)
# ---------- fold edges cs[i]->cv[i]: two solutions in B(c,r)
cut=T.cut; ncut=len(cut); cs=np.array([v[0] for v in cut]);ct=np.array([v[1] for v in cut]);ctm=np.array([v[2] for v in cut]);ctp=np.array([v[3] for v in cut]); cv=T.v; ccell=off[cs]+locate(cs,ct); QV=14; rdd=np.minimum(ct-ctm,ctp-ct)
def vseries(rv):                                # H(P_s(c+w))=sum h_k (w/rv)^k + O(tl)
    x=ptay(X[cs],ct,rv,QV);y=ptay(G[cs],ct,rv,QV); h=-a*smul(x,x,QV)+b*y; h[:,0]+=1; i1=np.searchsorted(MU0,rhoE(ct,2*rv)); ep=np.where(i1<=IM,TBR[cs,np.minimum(i1,IM)],np.inf); hh=hyp(h,x); tl=np.full(ncut,np.inf)
    for lm in (1.6,2.,2.5,3.,4.,6.,9.,15.,30.,100.): i1=np.searchsorted(MU0,rhoE(ct,lm*rv)); Mp=TBL[cs,np.minimum(i1,IM)]; tl=np.minimum(tl,np.where(i1<=IM,((a*(2*np.abs(x[:,0])+2*Mp)+b+1)*2*Mp)*lm**-(QV+1.)/(1-1/lm),np.inf))
    return h,x,hh,tl+8*ep+300*U*(hh[:,1:]*(np.arange(QV)+2)).sum(1)+4e-15
rv=np.minimum(3*rdd,.4); VS=vseries(rv)
Vp=np.repeat(np.arange(ncut),cnt[cv]); Vk=np.arange(len(Vp))-np.repeat(np.cumsum(cnt[cv])-cnt[cv],cnt[cv]); Vix=off[cv][Vp]+Vk; VU=uidp(cv[Vp],Vk).astype(np.int32); Vix=Vix.astype(np.int32); Vp=Vp.astype(np.int32); del Vk; Vb=np.searchsorted(Vp,np.append(np.arange(0,ncut,2500),ncut)); Xv1,Xv0,Gv0=X[cv,1],X[cv,0],G[cv,0]; N0v,N1v=NCF[cv,0],NCF[cv,1]; nvs=nrm(N0v)+1.5*nrm(N1v)+1e-14
assert_v=(np.abs(X[cv,2:]).max()==0)&(np.abs(G[cv,1:]).max()==0)&(np.abs(NCF[cv,2:]).max()==0)
def det2(p0,p1,q0,q1): return p0*q1-p1*q0
def fold(MU,TH,DL,r):                           # the bounds for given radii r (r<=rv)
    h,x,hh,tl=VS; s_=(r/rv)[:,None]**np.arange(QV+1); n1n=nrm(N1v); S3=((hh*s_)[:,3:].sum(1)+tl)*nvs
    o_=nT(cs,ct); z0,z1=o_[0].T; N1s,N2s=nsup(o_,r); pn=PN[cs]; N1s=N1s+pn; n0s=np.abs(z0)+r*N1s+pn; kq=np.arange(QV+1); ax=np.abs(x); x1s=(ax[:,1:]*kq[1:]*s_[:,:-1]).sum(1)/rv+tl*(QV+3)/rv; xb=np.abs(x[:,0])+r*x1s
    V1=hyp(2*a*(x1s*n0s+xb*N1s)+b*N1s,N1s); vx,vy=-2*a*x[:,0]*z0+b*z1,z0; q0,q1,q2,k1=[np.full(ncut,-np.inf) for _ in range(4)]
    for l,g in zip(Vb[:-1],Vb[1:]):              # maxima over the cells of the target state
        i=Vp[l:g]; uc=UC[VU[l:g]]; R=UR[VU[l:g]]+TH[Vix[l:g]]; a0=N0v[i,0]+uc*N1v[i,0];a1=N0v[i,1]+uc*N1v[i,1]; d0,d1=(h[:,0]-Xv0)[i]-Xv1[i]*uc,(x[:,0]-Gv0)[i]
        np.maximum.at(q0,i,np.abs(det2(d0,d1,a0,a1))+R*(np.abs(Xv1[i]*a1)+hyp(d0,d1)*n1n[i])+R*R*np.abs(Xv1*N1v[:,1])[i]); np.maximum.at(q1,i,np.abs(det2(h[:,1][i],x[:,1][i],a0,a1))+R*(hh[:,1]*n1n)[i])
        np.maximum.at(q2,i,-np.abs(det2(h[:,2][i],x[:,2][i],a0,a1))+R*(hh[:,2]*n1n)[i]); np.maximum.at(k1,i,np.abs(det2(vx[i],vy[i],a0,a1))+R*(hyp(vx,vy)*n1n)[i])
    q0=q0+1e-14; q1=q1/rv; q2=-q2/rv**2; k1=k1+r*V1*nvs+10*pn*nvs; mD=MU[cs]/DL[ccell]
    rhs=q0+mD*k1+mD**2*a*n0s**2*nvs; mnew=np.abs(Xv1)*(np.abs(x[:,0]-Gv0)+(ax*s_)[:,1:].sum(1)+tl+mD*n0s)*(1+1e-9)
    return rhs,q1,q2,S3,mnew,dict(mD=mD,V1=V1,vx=vx,vy=vy,n0s=n0s,hh=hh,s_=s_,tl=tl,pn=pn)
def radius(MU,TH,DL,r,nit=12):
    global rv,VS
    for it in range(nit):
        rhs,q1,q2,S3,mnew,_=fold(MU,TH,DL,r); r=np.sqrt(1.1*(rhs+q1*r+S3)/np.maximum(q2,1e-300))
        if (r>.95*rv).any(): rv=np.maximum(rv,np.minimum(1.4*r,.9)); VS=vseries(rv); r=np.minimum(r,rv)
    return r*1.002
# =====================================================================================================================
# PART 5. Search for the radii TH (cells) and mu (states): monotone iteration, children first.  Nothing here has to be right.
# =====================================================================================================================
GST=T.gst; ST=np.repeat(ORD,cnt[ORD]).astype(np.int32)
def chunks(S,CH=100000):                         # blocks of states of one level with about CH pairs (edge, cell)
    out=[]; wt=np.maximum(eend-ebeg,1)*cnt
    for l in range(LMAX+1):
        q_=S[LEV[S]==l]
        if len(q_): k_=(np.cumsum(wt[q_])-wt[q_])//CH; out+=np.split(q_,np.nonzero(np.diff(k_))[0]+1)
    return out
def gchunks(S):
    out=[]; g_=np.searchsorted(GST,S,side='right')-1
    for g1 in np.unique(g_)[::-1]: out+=chunks(S[g_==g1])
    return out
def up_th(ix,v): k=v>TH[ix]*(1+3e-3); ix=ix[k]; np.maximum.at(TH,ix,v[k]); iT[ix]=True
def up_mu(ix,v): k=v*1.02>MU[ix]*(1+1e-3); ix=ix[k]; np.maximum.at(MU,ix,v[k]*1.02); iM[ix]=True
def Dpass(S):
    for S_ch in chunks(S): ix,sid,u,R,Q=cells(S_ch,TH); DL[ix]=Q[8]; jac[S_ch]=0; np.maximum.at(jac,S_ch[sid],MU[S_ch][sid]*Q[5]*Q[6]/np.minimum(Q[8],1e9)**2)
TH=np.full(NC,1e-14); MU=np.full(n,1e-18); DL=np.empty(NC);jac=np.zeros(n); ALL=np.arange(n); cT=ALL; cM=ALL; rf=.5*rv; BM=np.zeros(m); AS=np.zeros(m)
for it in range(80):
    Dpass(np.union1d(cT,cM)); rf=radius(MU,TH,DL,rf,12 if it<2 else 3); mv=fold(MU,TH,DL,rf)[4]; iT=np.zeros(NC,bool);iM=np.zeros(n,bool); iF=np.zeros(n,bool); ovj=[];ovr=[]
    act=np.zeros(n,bool); act[cT]=True; ch2=act.copy(); ch2[cM]=True; act[c[ch2[p]]]=True; S=np.nonzero(act)[0]
    for S_ch in gchunks(S):
        q=pairs(S_ch,TH,MU,DL)
        if q is None: continue
        ov=(q['R']+.01*q['Th']+1.02*q['tau']>q['Rm'])[q['mg']]; ovj.append(q['j'][ov]);ovr.append(1.3*(q['Th']+q['tau'])[q['mg']][ov]); nd_=q['need']*1.005
        bt=np.nonzero(q['tau']>.95*q['TL'])[0]; Cb=q['C'][bt]; ub=UC[q['uu'][bt]]; np.maximum.at(TF,Cb,np.minimum(1.3*q['tau'][bt]/(1-np.abs(ub)+np.where(ub<0,T.s[Cb,0],T.s[Cb,1])),.35)); iF[Cb]=True; u_=q['ue']; BM[u_]=0;AS[u_]=0; np.maximum.at(BM,q['E'],q['mn']-b*q['as_']*MU[q['P']]); np.maximum.at(AS,q['E'],q['as_'])
        for z in range(0,q['w']+1): up_th(np.minimum(q['i_lo']+z,q['i_hi']),nd_)
    up_mu(cv,mv)
    for z in range(200):                        # mu_child >= BM + b sup|A'| mu_parent
        v=BM+b*AS*MU[p]; o_=MU.copy(); up_mu(c,v)
        if (MU==o_).all(): break
    up_th(ccell,1.005*rf); oj=np.concatenate(ovj); ovr=np.concatenate(ovr); nl_=0
    if it>0:
        for z in range(0,len(oj),4000): nl_+=remerge(oj[z:z+4000],ovr[z:z+4000])
    cT=iF.copy(); cT[ST[iT]]=True; cT=np.nonzero(cT)[0]; cM=np.nonzero(iM)[0]
    if len(oj): cT=np.union1d(cT,c[MG[np.searchsorted(moff,oj,side='right')-1]])
    log('pass',it,'states',len(S),'redo',len(oj),nl_,int(iF.sum()),'changed',int(iT.sum()),int(iM.sum()),'mu %.2e Th %.3f'%(MU.max(),TH.max()),'r/dd %.2f'%(rf/rdd).max(),'DL>0',(DL>0).all(),'jac %.1e'%jac.max())
    if not np.isfinite(TH).all() or TH.max()>3 or len(cT)+len(cM)==0: break
# =====================================================================================================================
# PART 6. THE CHECK.  From here on everything counts.  TH, MU, rf are now just given numbers.
# =====================================================================================================================
TH=TH*1.002; MU=MU*1.002; rf=rf*1.0005; ok_all=True; SL=1+1e-9
def req(name,v,info=''):                        # a condition that has to hold for every entry
    global ok_all
    v=np.asarray(v); tot,bad=v if v.dtype==int else (v.size,int(v.size-np.count_nonzero(v))); log('CHECK %-62s %9d %s %s'%(name,tot,'ok' if bad==0 else 'FAILED %d'%bad,info)); ok_all=ok_all and bad==0 and tot>0
VS=vseries(rv)
# --- (A) the lists: every state has its edges: one edge over both ends (no fold), or a left leg, a right leg and a fold edge
isc=np.full(n,-1); isc[cs]=np.arange(ncut); ec=np.zeros((n,3),int); np.add.at(ec,(p,kind),1); req('edges: uncut states have 1 edge, cut states 2 legs + 1 fold',np.where(isc>=0,(ec==[0,1,1]).all(1),(ec==[1,0,0]).all(1))&(np.bincount(cs,minlength=n)==(isc>=0)))
req('fold targets are straight arcs P=(X0+X1 t,G0), n affine',assert_v&((np.abs(UC[VU])+UR[VU]+TH[Vix]).max()<1.5)); req('all data finite',np.isfinite(X).all()&np.isfinite(G).all()&np.isfinite(NCF).all()&np.isfinite(TH).all()&np.isfinite(MU).all()&(MU>0).all()&(TH>0).all())
# --- (B) charts: D_s>0 on all discs, chart and shadowing maps nonsingular; the cells of a state cover [-1,1]
jac=np.zeros(n); cov=True
for S_ch in chunks(ALL):
    ix,sid,u,R,Q=cells(S_ch,TH); DL[ix]=Q[8]; np.maximum.at(jac,S_ch[sid],MU[S_ch][sid]*Q[5]*Q[6]/np.minimum(Q[8],1e9)**2*SL); cov=cov and bool((R<=Q[16]).all()); c_=cnt[S_ch]; z1=np.cumsum(c_)-1; z0_=z1-c_+1; l_,r_=UC[u]-UR[u],UC[u]+UR[u]; q=np.ones(len(u),bool); q[z1]=False; i=np.nonzero(q)[0]; cov=cov and bool((l_[z0_]<=-1).all() and (r_[z1]>=1).all() and (l_[i+1]<=r_[i]).all())
req('cells cover [-1,1], discs inside the radius of the bounds',cov); req('D_s>0 on all discs',DL>0,'min %.1e'%DL.min()); req('mu |n||n\'|/D^2<1 (charts are immersions)',jac<1,'max %.1e'%jac.max())
# --- (C) all pairs (ordinary edge, cell of the child)
NMc=['den>0, |A\'|>0, D_parent>0, n!=0','zero in |v|<tau: den tau-C tau^2/2>s','tau within the radii of the bounds','m\' < mu_child','radius at the parent < TH of the parent cells','located cells contain A(cell)','A-pieces belong to the same zero','ends over ends'] ; CN=np.zeros((len(NMc),2),int); reach=np.full((m,2),np.nan); margin=[0.,0.,0.]; end_ok=np.zeros((n,2),int)
legL=np.full(m,-np.inf);legR=np.full(m,np.inf); newend=np.full(m,np.nan); endrec=np.full((m,2,4),np.nan)
def cellrange(P,ix): u=uidp(P,ix-off[P]); return UC[u]-UR[u]-2e-16,UC[u]+UR[u]+2e-16
for S_ch in chunks(ALL):
    q=pairs(S_ch,TH,MU,DL)
    if q is None: continue
    def cn(i,v): CN[i]+=(v.size,v.size-np.count_nonzero(v))
    E,k,eid,P,tau,den=q['E'],q['k'],q['eid'],q['P'],q['tau'],q['den']; cn(0,(den>0)&(q['ai']>0)&(q['DP']>0)&(q['nm']>0)); cn(1,den*tau-.5*q['C2e']*tau*tau>q['s']*SL); cn(2,(tau<=q['TL'])&(q['R']+tau<=q['rlim'])&(q['R']+tau<=q['Rm'])&(tau<=q['tc']))
    cn(3,q['mn']*SL<MU[q['C']]); tm=TH[q['i_lo']].copy()
    for z in range(1,q['w']+1): tm=np.minimum(tm,TH[np.minimum(q['i_lo']+z,q['i_hi'])])
    cn(4,q['need']*SL<tm); la,_=cellrange(P,q['i_lo']);_,hb=cellrange(P,q['i_hi']); cn(5,(la<=q['lo'])&(hb>=q['hi'])&(q['i_lo']<=q['i_hi'])&(q['i_lo']>=off[P])&(q['i_hi']<off[P]+cnt[P]))
    d0=q['DL']-q['e1n']; t0=1.2*q['et']/d0; g0=(d0*t0-.5*q['C2e']*t0*t0>q['et']*SL)&(t0<=q['TL'])&(t0<=tau); i=np.nonzero(eid[1:]==eid[:-1])[0]; jmp=np.abs(q['zr'][i]-q['zl'][i+1])+6e-15*q['as_'][i]+1e-15; mg=q['mg']
    g1=(jmp+q['as_'][i+1]*t0[i+1]*SL<q['ai'][i]*tau[i])|(jmp+q['as_'][i]*t0[i]*SL<q['ai'][i+1]*tau[i+1]); cn(6,((g1&g0[i]&g0[i+1])|~mg[i])); g2=(q['jm']+q['as_']*t0*SL<q['ai']*tau)&g0; cn(6,g2|~mg)
    w_=np.nonzero(q['ret'])[0]; pe=np.where(q['q'][w_]<0,off[P[w_]],off[P[w_]]+cnt[P[w_]]-1); cn(7,q['need'][w_]*SL<TH[pe]); np.add.at(end_ok,(P[w_],(q['q'][w_]>0).astype(int)),1)
    w_=np.nonzero(kind[E]==1)[0]; np.maximum.at(legL,E[w_],(np.maximum(q['zl'],q['zr'])+q['nn'])[w_]); w_=np.nonzero(kind[E]==2)[0]; np.minimum.at(legR,E[w_],(np.minimum(q['zl'],q['zr'])-q['nn'])[w_])
    w_=np.nonzero((q['sl']!=0)&~q['ret'])[0]; newend[E[w_]]=np.where(q['sl'][w_]<0,q['zl'][w_],q['zr'][w_]); reach[E[w_],0]=q['nn'][w_]; reach[E[w_],1]=q['sl'][w_]
    w_=np.nonzero(q['sl']!=0)[0]; endrec[E[w_],(q['sl'][w_]>0).astype(int)]=np.stack([np.where(q['sl']<0,q['zl'],q['zr'])[w_],q['as_'][w_],q['ai'][w_],tau[w_]],1)
    gs=g_u[q['uu']]+np.where(UC[q['uu']]<0,T.s[q['C'],0],T.s[q['C'],1]); margin=[max(margin[0],(tau/gs).max()),max(margin[1],(q['Th']/gs).max()),max(margin[2],(q['mn']/MU[q['C']]).max())]
req('every pair (edge, cell of the child) was visited',(CN[:6,0]==cnt[c].sum())&(CN[7,0]==2*n))
for nm_,v in zip(NMc,CN): req(nm_,v)
req('each end of each state lies over exactly one end',end_ok==1); log('tau/g %.3f  TH/g %.3f  m\'/mu %.4f'%tuple(margin))
# --- (D) fold edges
rhs,q1,q2,S3,mnew,Z=fold(MU,TH,DL,rf); req('fold: two solutions, q2 r^2-q1 r-S r^3>rhs',(q2*rf**2-q1*rf-S3>rhs*SL)&(rf<=rv)&(q2>0)); lc,hc=cellrange(cs,ccell); req('fold: B(c,r) in the domain',(rf*SL<TH[ccell])&(lc<=ct)&(ct<=hc)&(ccell>=off[cs])&(ccell<off[cs]+cnt[cs])); req('fold: |m\'|<mu',mnew*SL<MU[cv])
Sg=np.sign(Xv1); thv=np.maximum(TH[off[cv]],TH[off[cv]+cnt[cv]-1])*(1+1e-6); h,x,hh,tl=VS; s_=Z['s_']; kq=np.arange(QV+1)
def at(tt_): nv=N0v+tt_[:,None]*N1v; Pv=(Xv0+Xv1*tt_,Gv0); mt=Z['mD']*(np.abs(det2(Z['vx'],Z['vy'],nv[:,0],nv[:,1]))+rf*Z['V1']*nvs+10*Z['pn']*nvs)+Z['mD']**2*a*Z['n0s']**2*nvs; return nv,Pv,mt      # functional det(.-P_v(t),n_v(t)); mt: its variation with m
nv,Pv,mt=at(Sg*(1-thv)); A0=Sg*det2(h[:,0]-Pv[0],x[:,0]-Pv[1],nv[:,0],nv[:,1]); A1=det2(h[:,1],x[:,1],nv[:,0],nv[:,1])/rv; A2=Sg*det2(h[:,2],x[:,2],nv[:,0],nv[:,1])/rv**2; up_=A0+A1**2/(4*np.abs(A2))*(1+1e-6)+S3+mt+1e-14
req('fold: the image of the middle part stays left of the far end',(A2<0)&(up_<0),'margin/W0 %.3f'%(-up_.max()/W0))
nv,Pv,mt=at(-Sg*(1-thv)); req('fold: the quadratic part is concave',Sg*det2(h[:,2],x[:,2],nv[:,0],nv[:,1])<0)        # so the functional is >= its minimum at the two ends - 2(S3+mt)
legs=np.full((ncut,2),-1)
for z in (1,2): q=np.nonzero(kind==z)[0]; legs[isc[p[q]],z-1]=q
low=[]; loc_=[]
for z in (0,1):
    e=legs[:,z]; C=c[e]; sl=reach[e,1]; o1=np.ones(ncut); px,py=ptay(X[C],sl,o1,1),ptay(G[C],sl,o1,1); ce=np.where(sl<0,off[C],off[C]+cnt[C]-1); th=TH[ce]; nc=np.stack(nval(C,sl),1); Q=[]
    for l in range(LMAX+1):
        i=np.nonzero(LEV[C]==l)[0]
        if len(i): u=uidp(C[i],(ce-off[C])[i]); w=cells_(C[i],l,np.arange(len(i)),u,(UR[u]+th[i])*(1+1e-12)); Q.append(np.concatenate([i[None].astype(float),np.stack([w[3][9],w[3][5]])]))
    Q=np.concatenate(Q,1); Q=Q[1:,np.argsort(Q[0])]; lb=Sg*det2(px[:,0]-Pv[0],py[:,0]-Pv[1],nv[:,0],nv[:,1])-th*np.abs(det2(px[:,1],py[:,1],nv[:,0],nv[:,1]))-.5*th**2*Q[0]*nvs-MU[C]/DL[ce]*(np.abs(det2(nc[:,0],nc[:,1],nv[:,0],nv[:,1]))+th*Q[1]*nvs)-1e-14-4*PV[C]*(1+th*ND**2)
    low.append(lb-2*mt-2*S3); loc_.append((np.abs(newend[e]-ct)+reach[e,0]*SL+1e-15<rf)&((sgb[e]*sl>0)==(z==0)))
low=np.concatenate(low); req('fold: the middle part starts and ends right of the near end',low>0,'margin/W0 %.3f'%(low.min()/W0)); req('fold: cut points inside B(c,r)',np.concatenate(loc_))
req('legs stay on their sides of c',(legL[legs[:,0]]<ct-1e-15)&(legR[legs[:,1]]>ct+1e-15))
# --- (E) the fixed point p0 lies on the end leaf of a state of the tower
xsi=(-(1-b)+np.sqrt((1-b)**2+4*a))/(2*a); nxt={}; EN=T.ends; isl=[(EN[:,0]==0)&(EN[:,1]==0),(EN[:,2]==0)&(EN[:,3]==0)]; z=np.nonzero(isl[0]|isl[1])[0]; s0=int(z[0]); g0=0 if isl[0][s0] else 1; seen=[]; cur=(s0,g0)
def follow(s,g):                                # the end of the child that lies over the end g of s
    if isc[s]>=0: e=legs[isc[s],g]
    else: e=int(np.nonzero(p==s)[0][0])
    return int(c[e]),int((sgb[e]>0)==(g==1))
while cur not in seen: seen.append(cur); cur=follow(*cur)
cyc=seen[seen.index(cur):]; okp=[]
def p0at(s,g):                                  # coordinate t of p0 in the chart s near the end g, distance of p0 from P_s(t)
    t=np.array([2*g-1.]); st=np.array([s])
    for it in range(8): px,py=ptay(X[st],t,np.ones(1),1),ptay(G[st],t,np.ones(1),1); n0_,n1_=nval(st,t); t=t+np.clip(det2(xsi-px[:,0],xsi-py[:,0],n0_,n1_)/det2(px[:,1],py[:,1],n0_,n1_),-.1,.1)
    px,py=ptay(X[st],t,np.ones(1),1),ptay(G[st],t,np.ones(1),1); return float(t[0]),float(np.hypot(xsi-px[0,0],xsi-py[0,0]))+4e-15+PV[s],float(np.hypot(px[0,1],py[0,1]))+PE1[s]
for i,(s,g) in enumerate(cyc):
    t,d,P1_=p0at(s,g); ce=off[s]+(cnt[s]-1)*g; NN=np.abs(NCF[s]).sum(); eps=4*d*NN/DL[ce]; s1,g1=cyc[(i+1)%len(cyc)]; t1,d1,_=p0at(s1,g1); eps1=4*d1*np.abs(NCF[s1]).sum()/DL[off[s1]+(cnt[s1]-1)*g1]
    e=legs[isc[s],g] if isc[s]>=0 else int(np.nonzero(p==s)[0][0]); xe,as1,ai1,tau1=endrec[e,g1]; miss=abs(xe+sgb[e]*as1*(t1-(2*g1-1))-t)+(as1-ai1)*abs(t1-(2*g1-1))+1e-14+eps+as1*eps1
    okp.append((abs(t-(2*g-1))+eps<.5*TH[ce])and(eps<1e-4*TH[ce])and(DL[ce]>0)and(eps<1e-11)and(4*d*P1_<.4*MU[s])and(miss<ai1*tau1)); log('p0: state',s,'end',g,'t-end %.1e eps %.1e |p0-P(t)| %.1e TH %.1e mu %.1e miss %.1e < %.1e'%(t-(2*g-1),eps,d,TH[ce],MU[s],miss,ai1*tau1))
req('p0 lies on the end leaf of the states of the cycle of p0-ends',okp)
# --- (F) the unstable curve of p0 (README, section 2): x(z)=sum ser_k z^k, x(lam z)=1-a x(z)^2+b x(z/lam); interval arithmetic
iv.prec=90; ia,ib=iv.mpf(7)/5,iv.mpf(3)/10; ixs=(-(1-ib)+iv.sqrt((1-ib)**2+4*ia))/(2*ia); ilam=-ia*ixs-iv.sqrt((ia*ixs)**2+ib); NS=75; sr=[ixs,iv.mpf(1)]
for k in range(2,NS+1): sr.append(-ia*sum(sr[i]*sr[k-i] for i in range(1,k))/(ilam**k+2*ia*ixs-ib/ilam**k))
Acap=max(float(abs(sr[i]).b)*8.**i for i in range(1,NS+1))*1.001; tail_ok=float(a*NS*Acap*1.01)<float((abs(ilam)**(NS+1)).a)-2 and float(abs(ilam).a)>1.9       # then |ser_k|<=Acap 8^-k for all k
def xz(z,d=0):                                  # x, x', x'' on the interval z, |z|<=5
    s=iv.mpf(0)
    for k in range(NS,d-1,-1): s=s*z+sr[k]*[1,k,k*(k-1)][d]
    q=5./8; t=Acap*q**(NS+1-d)*(NS+3)**d*4; return s+iv.mpf([-t,t])
rng=lambda l,h: iv.mpf([l,h])
def zt_():
    l,h=.5,2.2
    if not(xz(iv.mpf(l),1)>0 and xz(iv.mpf(h),1)<0): return None
    for i in range(45):
        q=(l+h)/2; v=xz(iv.mpf(q),1)
        if v>0: l=q
        elif v<0: h=q
        else: break
    return l,h
zl_,zh_=zt_(); dz=.06; gr_=lambda l,h,N: [rng(l+(h-l)*i/N,l+(h-l)*(i+1)/N*(1+1e-15)+1e-15) for i in range(N)]; lm_=float(ilam.a)
req('W^u(p0): x\'>0 before the first fold z_t, x\'\'<0 near it',[tail_ok and zh_-zl_<1e-7]+[xz(z,1)>0 for z in gr_(lm_*zh_-1e-9,zl_-dz,400)]+[xz(z,2)<0 for z in gr_(zl_-dz-1e-9,zh_+dz+1e-9,20)],'z_t=%.9f'%zl_)
xtip=xz(rng(zl_,zh_)); yt_=xz(rng(zl_,zh_)/ilam); xT=xz(rng(zl_,zh_)*ilam)
req('W^u(p0): x(z)<x(z_t) for z_t<z<lam^2 z_t; x_tip, y_t, x_T in the ranges used',[xz(z)<xtip.a for z in gr_(zh_+dz,zh_+.4,400)+gr_(zh_+.4-1e-9,lm_**2*zh_*(1+1e-9),400)]+[xtip>1.26,xtip<1.28,yt_>-.05,yt_<0,xT<-1.2],'x_tip %.6f y_t %.6f x_T %.6f'%tuple(float(v.mid) for v in (xtip,yt_,xT)))
# =====================================================================================================================
# PART 7. Spectral radii of the two graphs (Collatz-Wielandt), result
# =====================================================================================================================
def cw(fw):                                     # min and max of (Mv)_i/v_i, M_ij = number of edges i->j (fold edges with weight fw)
    v=np.ones(n)
    def app(v): w=np.bincount(p,weights=v[c],minlength=n); w[cs]+=fw*v[cv]; return w
    for it in range(500): w=app(v); v=w/w.max()
    w=app(v); q=w/v; return float(q.min())*(1-1e-14),float(q.max())*(1+1e-14),bool((v>1e-200).all())
lo1,hi1,g1=cw(0); lo2,hi2,g2=cw(2); req('positive vectors',[g1,g2]); hL=iv.log(iv.mpf(lo1)).a; hU=iv.log(iv.mpf(hi2)).b
log('log rho(legs) in [%.16f, %.16f], log rho(legs+2 folds) in [%.16f, %.16f]'%(np.log(lo1),np.log(hi1),np.log(lo2),np.log(hi2)))
DG=10**17; H_=int(float(hU)*DG)+100; L_=int(float(hL)*DG)-100
def dec(k): return '0.%017d'%k
if ok_all and iv.mpf(L_)/DG<hL and iv.mpf(H_)/DG>hU: log('all checks passed; width %.3e'%((H_-L_)/DG)); print(json.dumps({"interval":[dec(L_),dec(H_)]}),flush=True)
else: print('CHECKS FAILED, no result'); sys.exit(1)
