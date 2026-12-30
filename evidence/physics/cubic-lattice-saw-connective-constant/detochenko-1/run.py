"""Upper bound for the connective constant mu of self-avoiding walks on Z^3.   Python 3.12, NumPy; no input, no random numbers.

r_M = growth constant of the walks without self-intersection at time separation <= M;  mu <= r_M.  M=24 here.
1. Tree: all states of the memory-16 walk; psi>=0 with T psi <= U psi (U=4.73190920, a bound of r_16).
2. psipass: all pairs (A,B) of arms of rooted polygons of length m=18,20,22,24 (canonical A): exact sums of psi over the polygons.
3. Loss: Lambda = sum over the polygons r^-(m-1) V(polygon) psi(state) >= const - late - kappa.v, where v = probabilities of the last 6 steps
   under the stationary law p of the memory-24 walk (README, sections 3-5).
4. decide: (U-r) p(psi) >= Lambda cannot hold for any r in [RHO,U]; the vector v is only known to lie in a polytope, linear programming duality.
Hence r_24 < RHO.  Quantities that must not be too small are multiplied by 1+EPS, those that must not be too large by 1-EPS."""
import numpy as np, itertools, json, sys, time
M,L,H,RHO=24,16,12,"4.71947"                         # memory, memory of the test vector, arm length, target
EPS=1e-8                                                 # allowance for rounding (sums of at most 3e7 terms of one sign: relative error < 4e-9)
KNOWN={18:108088232,20:1768560270,22:29764630632,24:512705615350}         # polygons per site, literature; only compared
T0=time.time()
def log(*a): print('%6.1fs'%(time.time()-T0),*a,file=sys.stderr,flush=True)
QL=256                                                   # test vector rounded down to multiples of 1/QL
DK=np.array([1,-1,31,-31,961,-961],np.int16); ZERO=15*(1+31+961)          # site (x,y,z) -> x+31y+961z
OP=np.array([1,0,3,2,5,4],np.int8)                       # directions +x,-x,+y,-y,+z,-z ; opposite direction
GP=[(p,s) for p in itertools.permutations(range(3)) for s in itertools.product((0,1),repeat=3)]
GD=np.array([[p[d>>1]*2+((d&1)^s[d>>1]) for d in range(6)] for p,s in GP],np.int8); GI=np.argsort(GD,1).astype(np.int8)
GN={tuple(g):k for k,g in enumerate(GD.tolist())}
GC=np.array([[GN[tuple(GD[a][GD[b]].tolist())] for b in range(48)] for a in range(48)])          # GC[a,b]: b first, then a
NEW=np.zeros((4,6),np.int64)                             # NEW[a][d]: symmetry that fixes the first a axes and takes direction 2a to d (d on an unused axis)
for a in range(3):
    for d in range(2*a,6): NEW[a,d]=next(k for k in range(48) if (GD[k][:2*a]==np.arange(2*a)).all() and GD[k][2*a]==d)
def coord(k): k=int(k)+ZERO; return np.array([k%31-15,k//31%31-15,k//961-15])
def act(g,x):
    p,s=GP[g]; y=[0,0,0]
    for a in range(3): y[p[a]]=-int(x[a]) if s[a] else int(x[a])
    return y
def wkey(x): return int(x[0]+31*x[1]+961*x[2])
XYZ=np.array([coord(k-ZERO) for k in range(29791)]); NORM=np.abs(XYZ).sum(1).astype(np.int16)
def sites(W): return np.cumsum(DK[W],1,dtype=np.int16)
def code(W):
    c=np.zeros(len(W),np.int64)
    for t in range(W.shape[1]): c=c*6+W[:,t]
    return c

class Words:
    """canonical simple n-step words (axes in order of first use, first use positive), lexicographic order"""
    def __init__(s,N):
        W=np.zeros((1,0),np.int8); S=np.zeros((1,1),np.int16); ax=np.zeros(1,np.int8); s.W=[W]; s.ax=[ax]; s.par=[None]; s.end=[None]
        for n in range(N):
            ok=np.zeros((len(W),6),bool); T=S[:,-1:]+DK[None]
            for d in range(6): ok[:,d]=(d>>1<ax)|((d>>1==ax)&(d&1==0))
            for t in range(n): ok&=S[:,t:t+1]!=T
            i,d=np.nonzero(ok); i=i.astype(np.int32); d=d.astype(np.int8); W2=np.empty((len(i),n+1),np.int8); W2[:,:n]=W[i]; W2[:,n]=d
            S2=np.empty((len(i),n+2),np.int16); S2[:,n+1]=T[i,d]; del T,ok
            for t in range(n+1): S2[:,t]=S[:,t][i]
            ax=np.maximum(ax[i],(d>>1)+np.int8(1)); W,S=W2,S2; del W2,S2
            s.W.append(W); s.ax.append(ax); s.par.append(i); e=S[:,-1]; u,inv=np.unique(e,return_inverse=True); X=np.zeros(len(u),np.int32); k=np.zeros(len(u),np.int8)
            for q,v in enumerate(u):                     # normalised end 0<=x<=y<=z and a symmetry that takes the end there
                c=coord(v); t=np.sort(abs(c)).tolist(); k[q]=next(g for g in range(48) if act(g,c)==t); X[q]=wkey(t)
            s.end.append((X[inv],k[inv]))
        s.wt=[np.array([1,6,24,48])[a] for a in s.ax]    # number of images
    def ends(s,h):
        X=s.end[h][0]; o=np.argsort(X,kind='stable'); xs=X[o]; b=np.flatnonzero(np.r_[True,xs[1:]!=xs[:-1]])
        return {int(xs[c0]):o[c0:c1] for c0,c1 in zip(b,np.r_[b[1:],len(xs)])}
    def columns(s,i,x,rows):
        """all i-step words from 0 to x (x normalised): canonical index, symmetry, steps"""
        c=coord(x); st=[g for g in range(48) if act(g,c)==c.tolist()]; k=s.end[i][1][rows]
        I=np.tile(rows,len(st)); K=np.concatenate([GC[g,k] for g in st]); W=GD[K[:,None],s.W[i][I]]; pl=np.tile(s.ax[i][rows]<3,len(st))
        if pl.any():                                     # words with a stabiliser occur several times
            q=np.flatnonzero(pl); _,u=np.unique(code(W[q]),return_index=True); keep=np.ones(len(I),bool); keep[q]=False; keep[q[u]]=True; I,K,W=I[keep],K[keep],W[keep]
        return I,K,W
    def rows(s,h,rows):
        k=s.end[h][1][rows]; W=GD[k[:,None],s.W[h][rows]]; o=np.argsort(code(W)); return rows[o],k[o],W[o]

class Tree:
    """memory-L states: backward words w (from the present into the past) with |w|+|x(w)|<=L ; test vector psi with T psi <= U psi"""
    def __init__(s,L,iters):
        mp=np.zeros((6,6),np.int64)                      # canonical frame of f.w for canonical w
        for f in range(6):
            r=0
            for a in range(3):
                if a==f>>1: mp[f,2*a:2*a+2]=[f&1,1-(f&1)]
                else: r+=1; mp[f,2*a:2*a+2]=[2*r,2*r+1]
        S=np.zeros((1,1),np.int16); ax=np.zeros(1,np.int8); s.off=[0,1]; s.ch=[]; s.par=[None]; T=[]; n=0; par=let=None
        while True:
            N=len(S); ok=np.zeros((N,6),bool); X=S[:,-1:]+DK[None]
            for d in range(6): ok[:,d]=(d>>1<ax)|((d>>1==ax)&(d&1==0))
            for d in range(6): ok[:,d]&=n+1+NORM[X[:,d]+ZERO]<=L
            for t in range(n): ok&=S[:,t:t+1]!=X
            i,d=np.nonzero(ok); i=i.astype(np.int32); d=d.astype(np.int8); st=s.off[n+1]; ch=np.full((N,6),-1,np.int32); ch[i,d]=np.arange(st,st+len(i),dtype=np.int32)
            for a in (1,2): u=ax<a; ch[u,2*a]=ch[u,2*ax[u]]; ch[u,2*a+1]=ch[u,2*a]
            u=ax==0; ch[u,1]=ch[u,0]
            for a in (0,1,2): u=ax==a; ch[u,2*a+1]=ch[u,2*a]
            # transitions: f = first letter of the new backward word, the new present is at -f
            if n==0: D=ch.copy()
            else:
                D=np.empty((N,6),np.int32); up=T[-1]
                for f in range(6):
                    q=up[par,f]; full=q>=s.off[n]; r=q.copy(); m=np.flatnonzero(full); c=ch[q[m]-s.off[n],mp[f,let[m]]]; r[m]=np.where(c>=0,c,q[m]); r[(q<0)|(S[:,-1]==-DK[f])]=-1; D[:,f]=r
            T.append(D)
            if len(i)==0: break
            s.ch.append(ch)
            s.off.append(st+len(i)); s.par.append(i); S2=np.empty((len(i),n+2),np.int16); S2[:,n+1]=X[i,d]; del X,ok,ch
            for t in range(n+1): S2[:,t]=S[:,t][i]
            ax=np.maximum(ax[i],(d>>1)+np.int8(1)); S=S2; del S2,D; par=i; let=d; n+=1
        s.depth=n; del S,X,ok,ch,D; log('memory',L,'states',s.off[-1]); y=np.ones(s.off[-1]); z=np.empty_like(y)
        for k in range(iters):
            hi=0
            for l,D in enumerate(T):
                a=s.off[l]; v=np.zeros(len(D)); 
                for f in range(6): t=y.take(D[:,f],mode='wrap'); t[D[:,f]<0]=0; v+=t
                w=y[a:a+len(D)]; m=w>0; assert not v[~m].any(); hi=max(hi,(v[m]/w[m]).max()); z[a:a+len(D)]=v
            if k==iters-1: break
            z/=4.73; y,z=z,y
        del T,D,t,v,w,m,z,up,q,r,c,full; s.U=hi*(1+1e-13); y/=y.max()*(1+1e-12); s.ch=np.concatenate(s.ch); s.L=L             # psi<=1
        fl=lambda v: np.floor(v*QL).astype(np.int16); s.psi=fl(y); lo=y.copy(); s.top={}              # rounded values of psi and of its minimum over all extensions
        for n in range(s.depth,0,-1): a,b,c=s.off[n-1:n+2]; np.minimum.at(lo[a:b],s.par[n],lo[b:c])
        s.lo=fl(lo); lo[:]=y
        for n in range(s.depth,0,-1): a,b,c=s.off[n-1:n+2]; np.maximum.at(lo[a:b],s.par[n],lo[b:c]); s.top.update({n-1:lo[a:b].copy()} if n<14 else {})      # maximum over all extensions, by level
        s.y=y[:s.off[min(13,s.depth+1)]].copy(); del s.par; log('U %.9f'%s.U)
    def step(s,node,k,d):
        """node of the longest known state of a k-letter word -> after one more (older) letter"""
        if k>=s.depth: return node
        c=s.ch.take(node*6+d); return np.where((node>=s.off[k])&(c>=0),c,node).astype(np.int32)
    def low(s,node,k):
        """QL*psi rounded down, smallest value over the unknown older letters"""
        return np.where(node>=s.off[k],s.lo[node],s.psi[node]).astype(np.int32) if k<=s.depth else s.psi[node].astype(np.int32)
    def high(s,node,k):
        """largest value of psi over the unknown older letters"""
        m=node>=s.off[k] if k<s.depth else node<0; r=s.y[np.minimum(node,s.off[min(k,s.depth+1)]-1)]
        if m.any(): r[m]=s.top[k][node[m]-s.off[k]]
        return r
    def nodes(s,ws,N):
        o=[np.zeros(1,np.int32)]
        for n in range(1,N+1): o.append(s.step(o[-1][ws.par[n]],n-1,ws.W[n][:,-1]))
        return o

class Bits:
    """bit sets over the columns (words from 0 to x), columns grouped by an integer key, each group on whole 64-bit words"""
    def __init__(s,WB): 
        Q=sites(WB[:,:-1]).astype(np.int32)+ZERO; u=np.flatnonzero(np.bincount(Q.ravel(),minlength=29791)) if Q.size else np.zeros(0,int); s.rk=np.full(29791,len(u)); s.rk[u]=np.arange(len(u)); s.ns=len(u); s.Q=s.rk[Q]
    def group(s,key,full=True):
        key=key.astype(np.int16) if key.max()<32768 else key; o=np.argsort(key,kind='stable'); ks=key[o].astype(np.int64); b=np.flatnonzero(np.r_[True,ks[1:]!=ks[:-1]]); c=np.diff(np.r_[b,len(ks)]); pad=(c+63)//64*64 if full else c; st=np.cumsum(pad)-pad; pos=np.empty(len(o),np.int64); pos[o]=np.arange(len(o))+np.repeat(st-b,c)
        n=(int(pad.sum())+63)//64*64; nb=n//8; S=np.zeros((s.ns+1)*nb,np.uint8); bit=(1<<(pos&7)).astype(np.uint8); by=pos>>3
        for j in range(s.Q.shape[1]): np.add.at(S,s.Q[:,j]*nb+by,bit)
        s.S=S.view(np.uint64).reshape(s.ns+1,nb//8); s.keys=ks[b]; s.cnt=c; s.seg=st//64 if full else None; s.st=st; s.pos=pos; s.n=n
    def masks(s,WA,emit,chunk=2e6,kA=None):
        """rows in lexicographic order: emit(slice, map row -> mask, masks) ; mask = set of the columns that share an interior site with the row"""
        S=s.S; nw=S.shape[1]; B=min(len(WA),max(32,min(65536,int(chunk/(nw*8))))); kA=s.rk[sites(WA[:,:-1]).astype(np.int32)+ZERO] if kA is None else kA; b1,b2,b3=np.empty((3,B,nw),np.uint64)
        for u in range(0,len(WA),B):
            ww=WA[u:u+B]; kk=kA[u:u+B]; new=np.zeros(len(ww),bool); new[0]=True; mask=None
            for j in range(kk.shape[1]):
                new[1:]|=ww[1:,j]!=ww[:-1,j]; f=np.flatnonzero(new); r=np.take(S,kk[f,j],axis=0,out=b1[:len(f)],mode='clip')
                if mask is not None:
                    if len(f)>len(mask): mask=np.take(mask,par[f],axis=0,out=b3[:len(f)],mode='clip')
                    r|=mask
                mask=r; par=np.cumsum(new)-1; b1,b2=b2,b1
            emit(slice(u,u+B),par,mask)
    def rows(s,WA,emit,wide=600):
        """emit(slice, map row -> line, P) ; P = bit counts of the masks, one line for each distinct mask"""
        nw=s.S.shape[1]; J=WA.shape[1]-1
        if nw<wide: s.masks(WA,lambda sl,par,m: emit(sl,par,np.bitwise_count(m))); return
        R=list(s.S); kA=s.rk[sites(WA[:,:-1]).astype(np.int32)+ZERO]; d=np.r_[0,(WA[1:]!=WA[:-1]).argmax(1)].tolist(); lev=[None]*J; buf=[np.empty(nw,np.uint64) for _ in range(J)]; bor=np.bitwise_or; bc=np.bitwise_count; B=max(16,min(256,int(1e6/nw))); P=np.empty((B,nw),np.uint8); L=list(P); e=np.arange(B)
        for u in range(0,len(WA),B):               # depth first: one row at a time, partial unions kept
            K=kA[u:u+B].tolist()
            for a,k in enumerate(K):
                for j in range(d[u+a],J): lev[j]=bor(lev[j-1],R[k[j]],buf[j]) if j else R[k[0]]
                bc(lev[-1],L[a])
            emit(slice(u,u+B),e[:len(K)],P[:len(K)])
    def free(s,WA,emit):
        """emit(slice, map row -> line, F) ; F = numbers of columns of each group that are disjoint from the row"""
        if WA.shape[1]==1: emit(slice(None),np.zeros(len(WA),np.int64),s.cnt[None]); return
        s.rows(WA,lambda sl,par,p: emit(sl,par,s.cnt-np.add.reduceat(p,s.seg,axis=1,dtype=np.int32)))
    def sums(s,WA,b,q,emit):
        """emit(slice, map row -> line, V) ; V[line,b,c] = sum of q[g,c] over the disjoint columns of the groups g with first step b (b ascending);
        integers below 2^24 in float32: exact"""
        nw=s.S.shape[1]; e=np.r_[s.seg,nw]; n=np.diff(e); Q=np.repeat(q,n,0).astype(np.float32); bw=np.repeat(b,n); w=64.*Q.max(1); cut=[0]; acc=0.
        for g in range(len(b)):
            for t in range(e[g],e[g+1],200):
                z=min(200,e[g+1]-t)*w[e[g]]
                if acc+z>=2**24 or (t==e[g] and g and b[g]!=b[g-1]): cut.append(t); acc=0.
                acc+=z
        cut=sorted(set(cut))+[nw]; tot=np.stack([np.bincount(b,s.cnt*q[:,c],6) for c in range(q.shape[1])],1)
        def go(sl,par,p):
            f=p.astype(np.float32); V=np.zeros((len(p),6,q.shape[1])); V[:]=tot
            for a,z in zip(cut[:-1],cut[1:]): V[:,bw[a]]-=f[:,a:z]@Q[a:z]
            emit(sl,par,V)
        s.rows(WA,go)
def tails(W,x,h,k,L):
    """the letters (base 8, 1+d) by which a word that ends at x is continued along the reversed words W, as far as the state can depend on them;
    last digit 7: the next letter leaves the range of states, so the state is known exactly"""
    n=len(W); alive=np.ones(n,bool); X=np.full(n,x+ZERO,np.int32); c=np.zeros(n,np.int64)
    for t in range(1,min(k+1,W.shape[1])+1):
        d=OP[W[:,-t]]; X=X+DK[d]; a=alive&(h+t+NORM[X]<=L); c=np.where(alive&~a,c*8+7,c); alive=a
        if t<=k: c=np.where(alive,c*8+d+1,c)
    return c
class Ext:
    """states of the words X.t for the h-letter words X (canonical index, symmetry to the world frame) and tails t of world letters"""
    def __init__(s,ws,tr,node,h,I,K): s.tr=tr; s.h=h; s.memo={0:(node[h][I],K.astype(np.int64),ws.ax[h][I])}
    def get(s,c):
        if c not in s.memo:
            n,K,ax=s.get(c//8); d=GI[K,c%8-1]; q=np.flatnonzero(d>>1>=ax)
            if len(q): K=K.copy(); K[q]=GC[K[q],NEW[ax[q],d[q]]]; ax=ax.copy(); ax[q]+=1; d[q]=GI[K[q],c%8-1]
            s.memo[c]=(s.tr.step(n,s.h+len(oct(c//8)[2:].strip('0')),d),K,ax)
        return s.memo[c]
    def low(s,c): return s.tr.psi[s.get(c//8)[0]].astype(np.int32) if c%8==7 else s.tr.low(s.get(c)[0],s.h+len(oct(c)[2:].strip('0')))
J4=4; C4=np.stack([(np.arange(6**J4)//6**(J4-1-t))%6 for t in range(J4)],1).astype(np.int8); M4=np.stack([code(GI[k][C4]) for k in range(48)])       # M4[k]: codes of J4-letter words, world frame -> canonical frame
def psipass(ws,tr,node,h,k,dense):
    """n[A,b], w[A,b]=sum of psi_lo(B.A') and y[A,b]=sum of psi_lo(A.B') over the arms B with first step b disjoint from A (canonical frame of A); X' = last k letters of the other arm;
    om[p,q] (dense only): sum of wt(A) psi_lo(B.A') over the pairs in which A starts with the 6-letter word p and B with the J4-letter word q"""
    N=len(ws.W[h]); n=np.zeros((N,6),np.int32); w=np.zeros((N,6),np.int32); y=np.zeros((N,6),np.int32); E=ws.ends(h); om=None
    if dense:
        om=np.zeros((len(ws.W[6]),6**J4)); p6=np.arange(N)
        for t in range(h,6,-1): p6=ws.par[t][p6]
    def put(o,r,kr,v): o[r]=np.take_along_axis(v,GD[kr].astype(np.int64),1)
    for x,rows in E.items():
        I,K,WB=ws.columns(h,x,rows); rows,kr,WA=ws.rows(h,rows); bt=Bits(WB); b0=WB[:,0].astype(np.int64); tA=tails(WA,x,h,k,tr.L); tB=tails(WB,x,h,k,tr.L); XB=Ext(ws,tr,node,h,I,K); plain=len(np.unique(tA))==1==len(np.unique(tB)) and not dense
        if not plain:                                    # n and y: columns grouped by first step and tail
            ut,ti=np.unique(tB,return_inverse=True); XA=Ext(ws,tr,node,h,rows,kr); q=np.stack([XA.low(int(c)) for c in ut],1)
            bt.group(b0*len(ut)+ti); gb=bt.keys//len(ut); gt=bt.keys%len(ut); OB=(gb[:,None]==np.arange(6)).astype(float)
            def emit(sl,par,f):
                f=f.astype(float)[par]; r=rows[sl]; put(n,r,kr[sl],f@OB); put(y,r,kr[sl],(f*q[sl][:,gt])@OB)
            bt.free(WA,emit)
        if dense:                                        # few columns: exact products of small integers in float32
            bt.group(code(WB[:,:J4]),False); M=np.empty((len(rows),bt.S.shape[1]),np.uint64)
            def keep(sl,par,mask): M[sl]=mask[par]
            bt.masks(WA,keep); o=np.argsort(tA,kind='stable'); v=np.zeros((len(rows),6)); last=None; st=bt.st; O4=(bt.keys[:,None]//6**(J4-1)==np.arange(6)).astype(float)
            for u in range(0,len(o),256):
                oo=o[u:u+256]; H=np.unpackbits(M[oo].view(np.uint8),axis=1,bitorder='little').astype(np.float32); tt=tA[oo]; cu=np.flatnonzero(np.r_[True,tt[1:]!=tt[:-1]]); V=np.empty((len(oo),len(st)))
                for c0,c1 in zip(cu,np.r_[cu[1:],len(tt)]):
                    c=int(tt[c0])
                    if c!=last: g=np.zeros(bt.n,np.float32); g[bt.pos]=XB.low(c); last=c; tot=np.add.reduceat(g,st); assert tot.max()<2**24
                    H[c0:c1]*=g; V[c0:c1]=tot-np.add.reduceat(H[c0:c1],st,axis=1)
                v[oo]=V@O4; r=rows[oo]; np.add.at(om,(p6[r][:,None],M4[kr[oo]][:,bt.keys]),ws.wt[h][r][:,None]*V)
            put(w,rows,kr,v)
        else:
            for c in np.unique(tA):
                m=np.flatnonzero(tA==c); z=XB.low(int(c)).astype(np.int64); bt.group(b0*(QL+1)+z); gz=bt.keys%(QL+1); r=rows[m]; k0=kr[m]
                def emit(sl,par,V):
                    put(w,r[sl],k0[sl],V[par,:,0])
                    if plain: put(n,r[sl],k0[sl],V[par,:,1])
                bt.sums(WA[m],bt.keys//(QL+1),np.stack([gz,1+0*gz],1)[:,:1+plain],emit)
            if plain: y[rows]=n[rows]*Ext(ws,tr,node,h,rows,kr).low(int(tB[0]))[:,None]
    return n,w,y,om
def count(ws,h,i):
    """n[A,b]: i-step words from 0 to the end of the h-step word A with first step b and no common interior site"""
    n=np.zeros((len(ws.W[h]),6),np.int32); EI=ws.ends(i)
    for x,rows in ws.ends(h).items():
        if x not in EI: continue
        I,K,WB=ws.columns(i,x,EI[x]); r,kr,WA=ws.rows(h,rows); bt=Bits(WB); bt.group(WB[:,0].astype(np.int64)); OB=(bt.keys[:,None]==np.arange(6)).astype(float)
        bt.free(WA,lambda sl,par,f: n.__setitem__(r[sl],np.take_along_axis((f@OB)[par],GD[kr[sl]].astype(np.int64),1)))
    return n
def codes_of(W):
    """code of the canonical form"""
    n=len(W); mp=np.full((n,3),-1,np.int8); sg=np.zeros((n,3),np.int8); k=np.zeros(n,np.int8); c=np.zeros(n,np.int64)
    for j in range(W.shape[1]):
        a=W[:,j]>>1; b=W[:,j]&1; v=np.zeros(n,np.int8)
        for t in range(3):
            m=a==t; q=m&(mp[:,t]<0); mp[q,t]=k[q]; sg[q,t]=b[q]; k[q]+=1; v[m]=mp[m,t]*2+(b[m]^sg[m,t])
        c=c*6+v
    return c
OFF=1-np.eye(6)                                          # sum over the five other directions, no subtraction
class Loss:
    """linear functional  const - kappa.v  of v(q)=P(last 6 steps=q); costs are collected as coefficients of v_l, l<=6"""
    def __init__(s,ws,M,L,rho,H):
        s.ws=ws; s.M=M; s.L=L; s.rho=rho; s.H=H; X=np.stack([(np.arange(6**6)//6**(5-t))%6 for t in range(6)],1).astype(np.int8); c=codes_of(X); q=code(ws.W[6]); j=np.minimum(np.searchsorted(q,c),len(q)-1); s.cls=np.where(q[j]==c,j,-1); s.nc=len(q); s.w6=ws.wt[6].astype(float)
        s.coef=[np.zeros(6**l) for l in range(7)]; s.kap=np.zeros(s.nc); s.dead=0.
        u=np.zeros((1,0),np.int8)                        # all simple 6-step pasts, their sites, the class of the forward word
        for l in range(6):
            w=np.hstack([np.repeat(u,6,0),np.tile(np.arange(6,dtype=np.int8),len(u))[:,None]]); S=np.hstack([np.zeros((len(w),1),np.int16),sites(w)]); u=w[(S[:,:-1]!=S[:,-1:]).all(1)]
        s.u=u; s.P6=sites(u); s.u0=u[:,0].astype(np.int64); s.c6=s.cls[code(OP[u[:,::-1]])]
        Q=sites(ws.W[6]); s.N=np.stack([np.bincount(s.c6,(s.P6[:,:,None]==Q[q][None,None]).any((1,2)),s.nc) for q in range(s.nc)]); s.T=np.zeros((s.nc,s.nc)); c=np.flatnonzero(s.cls>=0); s.id6=np.full(6**6,-1); s.id6[c]=np.arange(len(c)); s.c66=c; s.TJ=[np.zeros((len(ws.W[j]),len(c))) for j in range(7)]
    def agg(s,n,R):
        """sum over all one-letter extensions of the canonical (n-1)-words of a covariant function of (word, first step of the past)"""
        ws=s.ws; w=ws.wt[n]/ws.wt[n-1][ws.par[n]]; N=len(ws.W[n-1]); out=np.stack([np.bincount(ws.par[n],w*R[:,e],N) for e in range(6)],1)
        for a in (1,2): m=ws.ax[n-1]==a; out[m,2*a:]=out[m,2*a:].mean(1)[:,None]
        return out
    def weights(s,passes):
        """adjoint weights: ZA[j][word,e], ZB[m][t][word,e] multiply the costs of the prefixes of the two arms"""
        s.ZA=[None]*(s.H+1); s.ZB={}; s.const=0; s.gain=np.zeros(s.nc); s.cn={}
        for h in range(s.H,0,-1):
            Z=None if h==s.H else s.agg(h+1,s.ZA[h+1])
            if 2*h>s.L:
                n,w,y,om=passes[h]; m=2*h; f=s.rho**-(m-1)/QL; W0=s.ws.W[h][:,0]; a=int((s.ws.wt[h]*w.sum(1,dtype=np.int64)).sum()); assert a==int((s.ws.wt[h]*y.sum(1,dtype=np.int64)).sum()); s.const+=f*4/6*a
                def other(v): r=(v.sum(1,dtype=np.int64)[:,None]-v)*f; r[np.arange(len(r)),W0]=0; return r
                passes[h]=(n,None,None,om); a=other(w); del w; c=other(y); del y; b={h-1:s.agg(h,c)}
                if om is None: s.near(h,[(c,s.M-m)],True)
                del c
                if Z is not None: a+=Z
                Z=a; del a
                for t in range(h-2,0,-1): b[t]=s.agg(t+1,b[t+1])
                s.ZB[m]=b
                if om is not None: s.both(om*f,s.M-m)
            s.ZA[h]=Z
    def Z(s,j,i):
        net=s.ZA[j]; gross=None
        for m,b in s.ZB.items():
            d=s.M-m
            if j in b and i<=j+d-2: net=net+b[j]
            if j in b and i==j+d: gross=b[j]
        return net,gross
    def both(s,om,d):
        """pasts whose first 6 steps meet both arms (6 and J4 first sites, in time) were counted twice"""
        hit=lambda Q,d: np.stack([np.any([(s.P6[:,:min(6,t+1+d)]==q[t]).any(1) for t in range(Q.shape[1])],0) for q in Q])
        A=s.ws.W[6]; HA=hit(sites(A),99)&(s.u0[None]!=A[:,:1]); HB=np.zeros((6**J4,len(s.u))); k=np.flatnonzero(om.any(0)); HB[k]=hit(sites(C4[k]),d)&(s.u0[None]!=C4[k][:,:1]); s.gain+=np.bincount(s.c6,((om@HB)*HA).sum(0),s.nc)
    def near(s,t,parts,back=False):
        """conflicts of the site t with the first 6 steps of the past, no earlier conflict of a site before t: exact. parts: (weights, delta), the site t' counts up to time t'+delta;
        back: the pasts that meet the site t (the common end of the two arms) and in time also a site before it were counted twice"""
        for x,rows in s.ws.ends(t).items():
            if NORM[x+ZERO]>6: continue
            at=s.P6==x; U=np.flatnonzero(at.any(1)); tm=at[U].argmax(1)+1; rows,kr,WA=s.ws.rows(t,rows); G=GI[kr].astype(np.int64); wt=s.ws.wt[t][rows][:,None]; Q=sites(WA[:,:-1]).astype(np.int32)+ZERO
            for Z,d in parts:
                c=np.flatnonzero(tm<=t+d); P=s.P6[U[c]].astype(np.int32)+ZERO; k=len(c)
                if k==0: continue
                y=np.flatnonzero(np.bincount(P.ravel(),minlength=29791)); rk=np.full(29791,len(y)); rk[y]=np.arange(len(y)); nb=(k+63)//64*8; S=np.zeros((6,len(y)+1,nb),np.uint8); o=np.arange(k)
                for i in range(6):
                    for K in range(i,6): np.add.at(S[K],(rk[P[:,i]],o>>3),(1<<(o&7)).astype(np.uint8))
                bt=Bits.__new__(Bits); bt.S=S.view(np.uint64).reshape(-1,nb//8); kA=rk[Q]+(len(y)+1)*np.minimum(5,np.arange(1,t)+d-1)[None]; z=np.take_along_axis(Z[rows],G,1)*wt; acc=np.zeros((6,k))
                def emit(sl,par,mask): f=np.unpackbits(mask.view(np.uint8),axis=1,bitorder='little')[:,:k].astype(float); acc[:]+=z[sl].T@(f if back else 1-f)[par]
                if t>1: bt.masks(WA,emit,2e5,kA)
                else: acc[:]=z.sum(0)[:,None]
                (s.gain if back else s.kap)[:]+=np.bincount(s.c6[U[c]],acc[s.u0[U[c]],o],s.nc)
    def arms(s,n,h,cnt):
        """polygons of length n, h-letter words C and n-h steps on the other side: conflicts (j,i=n-j), j<=h, i>=j"""
        ws=s.ws
        if n<=s.M-6:
            R=cnt.astype(float)
            for j in range(h-1,0,-1):
                R=s.agg(j+1,R)
                if n-j>=j+2: s.cn[j,n-j]=R
        if n<8: return
        C=ws.W[h]; p=np.arange(len(C)); tot=cnt.sum(1,dtype=np.int64); wt=ws.wt[h].astype(float)
        for j in range(h,0,-1):
            if j<h: p=ws.par[j+1][p]
            i=n-j
            if i<max(j,7) or j>s.H or i>s.M-j: continue
            l=min(5,h-j); c=code(C[:,j-1:j+l]); net,gross=s.Z(j,i); r=s.rho**-(i-l)
            def val(Z): 
                v=np.zeros(len(C))
                for e in range(6): v+=Z[:,e][p]*cnt[:,e]
                return v*wt
            t=np.bincount(c,val(net),6**(l+1)).reshape(6,-1); s.coef[l+1]+=r*(OFF@t).ravel()
            if gross is not None: l6=min(6,h-j); s.coef[l6]+=s.rho**-(i-l6)*np.bincount(code(C[:,j:j+l6]),val(gross),6**l6)
            if j<=6:
                assert l==5; w=wt/ws.wt[j][p]*tot; q=len(s.c66); t=np.bincount(p*np.int64(q)+s.id6[c],w,len(ws.W[j])*q).reshape(-1,q); t*=r; s.TJ[j]+=t; del t,w
    def ends(s,j,i,l):
        """conflicts (j,i) with 7<=i<j: words A of j letters, paths of i steps to its end, last l letters of the path known"""
        ws=s.ws; net,gross=s.Z(j,i); assert gross is None; EI=ws.ends(i); r=s.rho**-(i-l); T=np.zeros((6,6**l))
        for x,rows in ws.ends(j).items():
            if x not in EI: continue
            I,K,WB=ws.columns(i,x,EI[x]); rr,kr,WA=ws.rows(j,rows); bt=Bits(WB); bt.group(WB[:,0].astype(np.int64)*6**l+code(OP[WB[:,::-1][:,:l]])); ge=bt.keys//6**l; gc=bt.keys%6**l
            z=np.take_along_axis(net[rr],GI[kr].astype(np.int64),1)*ws.wt[j][rr][:,None]; last=WA[:,-1].astype(np.int64)
            def emit(sl,par,f):
                f=f.astype(float); k=par*6+last[sl]
                for e in range(6):
                    g=np.flatnonzero(ge==e)
                    if len(g): D=np.bincount(k,z[sl][:,e],len(f)*6).reshape(-1,6); np.add.at(T,(slice(None),gc[g]),D.T@f[:,g])
            bt.free(WA,emit)
        s.coef[l+1]+=r*(OFF@T).ravel()
    def late(s):
        """paths that visit the site t1 of the second arm after its time limit (smallest such t1) and reach the site t>t1 in time; paths to the last site of the longest arm"""
        ws=s.ws; H=s.H; Zs={}; T=np.zeros((29791,6)); X=sites(ws.W[H])[:,-1].astype(np.int32)+ZERO
        for i in range(1,H):                             # T[x,e]: number of simple i-step paths from 0 to x with first step e
            T[:]=0; e,k=np.unique(sites(ws.W[i])[:,-1],return_inverse=True); w=np.bincount(k,ws.wt[i])/48; Y=XYZ[e.astype(int)+ZERO]
            for g in range(48):
                pm,sg=GP[g]; G=np.zeros_like(Y)
                for a in range(3): G[:,pm[a]]=-Y[:,a] if sg[a] else Y[:,a]
                np.add.at(T[:,GD[g][0]],G@np.array([1,31,961])+ZERO,w)
            Zs[i]=T.sum(1)
            if i>=7 and (H-i)%2==0: s.dead+=float((ws.wt[H]*(s.ZA[H]*T[X]).sum(1)).sum())*s.rho**-i*5/6
        for m,b in s.ZB.items():
            dl=s.M-m
            for t in range(4,m//2):
                Z=b[t]; S=sites(ws.W[t]).astype(np.int32); wt=ws.wt[t]; p=np.arange(len(S))
                for t1 in range(t-1,0,-1):
                    p=ws.par[t1+1][p]
                    if t1>t-3: continue
                    df=S[:,t-1]-S[:,t1-1]; nm=NORM[df+ZERO]
                    for i1 in range(t1+dl+2,t+dl,2):
                        for st in range(1+(t-t1+1)%2,t+dl-i1+1,2):
                            q=np.flatnonzero(nm<=st)
                            if i1+st>6 and len(q): s.dead+=float((wt[q]*(Z[q]*s.cn[t1,i1][p[q]]).sum(1)*Zs[st][df[q]+ZERO]).sum())*s.rho**-(i1+st-1)/6
    def finish(s):
        log("costs of paths without a known step (i=j=11, m=24): %.6e"%s.coef[0][0])
        # Independently sum the suffix costs, including the empty suffix.
        words = np.arange(6**6)
        expected = sum(c[words % len(c)] for c in s.coef)
        for l in range(6):
            s.coef[l+1] = (s.coef[l+1].reshape(6,-1) + s.coef[l]).ravel()
        if not np.array_equal(expected, s.coef[6]):
            raise ArithmeticError("inconsistent suffix costs")
        v=s.cls>=0; s.kap=(s.kap+np.bincount(s.cls[v],s.coef[6][v],s.nc))*(1+EPS)-s.gain*(1-EPS); s.low=s.const*(1-EPS)-s.dead*(1+EPS); p=np.arange(s.nc)
        X=np.zeros((len(s.c66),s.nc)); o=np.arange(len(s.c66))
        for g in range(6): c=s.cls[g*6**5+s.c66%6**5]; m=(c>=0)&(s.c66//6**5!=g); X[o[m],c[m]]+=1       # the older step g, not back to the site before
        for j in range(6,0,-1):
            if j<6: p=s.ws.par[j+1][p]
            s.T+=(s.TJ[j]@X)[p]
        s.T*=1+EPS
    def value(s,tr,node,D,v):
        """C(v)=p(psi) <= c0.v : words of D letters, psi at its largest extension; v: a guess that only selects the constants"""
        ws=s.ws; W=ws.W[D]; ps=tr.high(node[D],D); wt=ws.wt[D].astype(float); new=s.cls[code(OP[W[:,5::-1]])]; old=s.cls[code(OP[W[:,::-1][:,:6]])]; b=wt*s.rho**-(D-6)
        gi=code(W[:,:6]); u,gi=np.unique(gi,return_inverse=True); B=b*v[old]; first=np.unique(gi,return_index=True)[1]; o=np.lexsort((-ps,gi)); cs=np.cumsum(B[o]); st=np.flatnonzero(np.r_[True,gi[o][1:]!=gi[o][:-1]]); base=np.r_[0,cs[st[1:]-1]]
        w6=ws.wt[6][np.searchsorted(code(ws.W[6]),u)]; lim=w6*v[new[first]]; ov=cs-base[gi[o]]>=lim[gi[o]]; cw=ps[o][[a+int(np.argmax(ov[a:b_])) if ov[a:b_].any() else b_-1 for a,b_ in zip(st,np.r_[st[1:],len(o)])]]
        c0=np.bincount(new[first],w6*cw,s.nc)+np.bincount(old,b*np.maximum(ps-cw[gi],0),s.nc); return c0*(1+EPS)
    def polytope(s,r1,r2):
        """v>=0, w.v=1, K v + tau = 1, 0<=tau<=T v for all r in [r1,r2]"""
        return r1**6*(1-1e-13)*np.eye(s.nc)+s.N, s.T+(r2**6*(1+1e-13)-r1**6*(1-1e-13))*np.eye(s.nc)
    def center(s,K,T):
        a,b=0.,2.
        for _ in range(40):
            t=(a+b)/2; v=np.linalg.solve(K+t*T,np.ones(s.nc)); a,b=(t,b) if s.w6@v>1 else (a,t)
        return v,t
    def maximum(s,K,T,k):
        """upper bound of k.v on the polytope: if g K - g^- T + lam w >= k (g^- = negative part), then k.v <= sum g + lam; the failure of the premise is measured and added (v_c<=1/w_c)"""
        def f(lam):
            neg=np.zeros(s.nc,bool)
            for _ in range(60):
                g=np.linalg.solve((K+neg[:,None]*T).T,k-lam*s.w6); n2=g<0
                if (n2==neg).all(): break
                neg=n2
            res=k-(g@K-np.maximum(-g,0)@T+lam*s.w6)+1e-12*(np.abs(k)+np.abs(g)@(K+T)+abs(lam)*s.w6); return g.sum()+lam+max(0,(res/s.w6).max())+1e-12*(np.abs(g).sum()+abs(lam))
        b=abs(k).sum(); a=-b; G=(5**.5-1)/2; x=b-G*(b-a); y=a+G*(b-a); fx,fy=f(x),f(y); best=min(fx,fy)
        for _ in range(70):                              # f is convex in lam
            if fx<fy: b,y,fy=y,x,fx; x=b-G*(b-a); fx=f(x)
            else: a,x,fx=x,y,fy; y=a+G*(b-a); fy=f(y)
            best=min(best,fx,fy)
        return best
def HN(n,H):
    """row length used for the polygons of length n: at least 5 letters beyond the first min(6,n-7) sites"""
    return min(H,max(n//2,min(6,n-7)+5,2))
def passes(ws,tr,node,M,L):
    ps={}
    for h in range(L//2+1,M//2+1):
        ps[h]=psipass(ws,tr,node,h,L-1-h,h<=10); a=int((ws.wt[h]*ps[h][0].sum(1,dtype=np.int64)).sum()); assert int(ps[h][0].max())*QL<2**31 and a%(4*h)==0 and KNOWN.get(2*h,a//(4*h))==a//(4*h); log('polygons of length',2*h,':',a//(4*h))
    return ps
def costs(ws,ps,M,L,H,rho):
    s=Loss(ws,M,L,rho,M//2); s.weights(ps); log('weights')
    for t in range(1,M//2+1):                            # limits t+delta with delta>=4 do not matter during the first 6 steps
        full=s.ZA[t]; pt=[]
        for m,b in s.ZB.items():
            if t in b:
                if M-m>=4: full=full+b[t]
                else: pt.append((b[t],M-m))
        s.near(t,[(full,99)]+pt)
    log('first 6 steps of the past')
    for n in range(4,M+1,2): h=HN(n,H); s.arms(n,h,ps[h][0] if 2*h==n and h in ps else count(ws,h,n-h))
    for j in range(8,M//2):
        for i in range(8-j%2,j,2): s.ends(j,i,2)
    s.late(); s.finish(); log('later steps; const %.8f late %.8f'%(s.const,s.dead)); return s
def decide(s,tr,node,D,rho,cuts=(1e-4,4e-4,1.2e-3,3e-3)):
    """True if (U-r) p(psi) >= Lambda is impossible for all r in [rho,U]"""
    U=tr.U; ok=True; ed=[rho]+[rho*(1+c) for c in cuts if rho*(1+c)<U]+[U]; assert (s.M-1)*(U-rho)<rho
    for a,b in zip(ed[:-1],ed[1:]):
        K,T=s.polytope(a,b); v,t=s.center(K,T)
        if a==rho: c0=s.value(tr,node,D,v); log('at the centre of the polytope: p(psi) %.6f, U-Lambda/p(psi) %.6f'%(c0@v,U-(s.low-s.kap@v)/(c0@v)))
        g=s.maximum(K,T,(a/rho)**(s.M-1)*(1+1e-12)*(U-a)*c0+s.kap)-s.low; log('r in [%.6f,%.6f]: max of (U-r)p(psi)-Lambda <= %.3e'%(a,b,g)); ok&=bool(g<0)
    return ok
if __name__=='__main__':
    ws=Words(H); tr=Tree(L,30); node=tr.nodes(ws,H); ps=passes(ws,tr,node,M,L); rho=float(RHO)*(1-1e-13); s=costs(ws,ps,M,L,H,rho); ok=decide(s,tr,node,H,rho)
    if not ok:
        raise ArithmeticError("interval verification failed")
    log('proved: mu <= r_%d < %s'%(M,RHO))
    print(json.dumps({"interval":["3",RHO]}))
