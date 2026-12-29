# the five missing finding tricks, each on known answers first (the 42 confirmed lashes): T6 hold direction+bend through a gap, T13 one-to-one tip links, T12 cut weak joins, T11 grow ends, T15/14 charge for unexplained lines. lines of both finders together. then the real list
import sys,numpy as np,pickle,time
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor
def rs(x,n=3.):x=np.asarray(x,float);d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1]+1e-6,n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
Da=pickle.load(open("detect/lash_frames_60.pkl","rb"));Db=pickle.load(open("detect/lash_frames_n3.pkl","rb"));assert (np.asarray(Da["H"])==np.asarray(Db["H"])).all();FL=[list(a)+list(b) for a,b in zip(Da["FL"],Db["FL"])];ep=np.asarray(Da["ep"]);ue=np.unique(ep);PK={e:np.nonzero(ep==e)[0][np.unique(np.linspace(0,(ep==e).sum()-1,3).round().astype(int))] for e in ue}
al=[rs(c) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))]
def sh(e,on):g=np.random.default_rng(700+int(e));return g.choice([-1,1],2)*g.uniform(14,46,2) if on else np.zeros(2)
def sup(a):   # share of openings in which one traced line covers the piece
    on,S,vot=a;global _B
    if "_B" not in globals():_B={}
    if on not in _B:_B[on]={i:[(l.min(0)-3,l.max(0)+3,cKDTree(l)) for l in(rs(x,1.5)+sh(e,on) for x in FL[i] if len(x)>=8)] for e in ue for i in PK[e]}
    B=_B[on];o=[]
    for x in S:lo,hi=x.min(0),x.max(0);o.append(np.mean([any((b0<=hi).all() and (b1>=lo).all() and (t.query(x,distance_upper_bound=1.8)[0]<1.8).mean()>=.85 for f in PK[e] for b0,b1,t in B[f]) for e in vot]))
    return o
def endfit(x,bend,skip=1,n=12):   # x ordered towards the end; returns point, direction, curvature held before the end
    y=x[-(n+skip):len(x)-skip];s=np.r_[0,np.cumsum(np.hypot(*np.diff(y,axis=0).T))];s-=s[-1];d=2 if bend and len(y)>=7 else 1;px,py=np.polyfit(s,y[:,0],d),np.polyfit(s,y[:,1],d);f=lambda q:np.stack([np.polyval(px,q),np.polyval(py,q)],-1);return f,skip*3.
def cost(a,b,bend):   # end of a -> start of b (both ordered a->b)
    gap=np.hypot(*(b[0]-a[-1]))
    if gap>40:return 9e3
    fa,ka=endfit(a,bend);fb,kb=endfit(b[::-1],bend);m=gap/2;ta=fa(ka+m+1)-fa(ka+m-1);tb=fb(kb+m-1)-fb(kb+m+1);an=np.degrees(np.arccos(np.clip(ta@tb/np.hypot(*ta)/np.hypot(*tb),-1,1)));p=fa(ka+m);q=fb(kb+m);return np.hypot(*(p-q))/(1.5+.12*gap)+an/12
def links(P,bend,one,lim):
    E=[(i,s) for i in range(len(P)) for s in(0,1)];get=lambda i,s:P[i] if s else P[i][::-1];n=len(E);C=np.full((n,n),9e3)
    for u in range(n):
        for v in range(u+1,n):
            if E[u][0]!=E[v][0] and np.hypot(*(get(*E[u])[-1]-get(*E[v])[-1]))<40:C[u,v]=C[v,u]=cost(get(*E[u]),get(*E[v])[::-1],bend)
    if one:
        r,c=linear_sum_assignment(np.minimum(C,lim)+np.eye(n)*0);L=[(u,v) for u,v in zip(r,c) if u<v and c[v]==u and C[u,v]<lim]
    else:L=[(u,int(C[u].argmin())) for u in range(n) if C[u].min()<lim];L=list({tuple(sorted(l)) for l in L})
    return [(E[u],E[v],C[u,v]) for u,v in L]
def plant(seed,bend,one,lim):
    r=np.random.default_rng(seed);P=[];own=[]
    for i,x in enumerate(al):
        a=0;k=0
        while len(x)-a>=6:
            m=int(r.integers(6,16));m=m if len(x)-a-m>=6 else len(x)-a;p=x[a:a+m]+r.normal(0,.35,2)+np.cumsum(r.normal(0,.12,(m,2)),0);
            if r.random()>.12:P.append(p);own.append((i,k,a,a+m))
            a+=m+int(r.integers(1,7));k+=1
    for _ in range(12):c=al[r.integers(42)].mean(0)+r.normal(0,30,2);t=r.uniform(0,np.pi);m=r.integers(6,14);P.append(c+np.arange(m)[:,None]*3*np.array([np.cos(t),np.sin(t)]));own.append((-1-len(P),0,0,0))
    T=set()
    for a in range(len(P)):
        for b in range(len(P)):
            if own[a][0]==own[b][0] and own[b][1]>own[a][1] and not any(o[0]==own[a][0] and own[a][1]<o[1]<own[b][1] for o in own) and (own[b][2]-own[a][3])*3<36:T.add(frozenset([(a,1),(b,0)]))
    L=links(P,bend,one,lim);ok=sum(frozenset([u,v]) in T for u,v,_ in L);return ok,len(L),len(T)
def _pl(a):return plant(*a)
def piece(x,k):return x[max(0,k-4):max(0,k-4)+9]
def arcs(x):   # nine continuations of 12 px beyond the end, held bend
    f,k=endfit(x,True);b=f(k+3*np.arange(1,5));t=b[-1]-x[-1];h0=x[-1];o=[]
    f1,k1=endfit(x,False)
    for base in(b,f1(k1+3*np.arange(1,5))):
        for a in np.deg2rad([-15,-10,-5,0,5,10,15]):R=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]);o.append(np.vstack([x[-5:],(base-h0)@R+h0]))
    return o
if __name__=="__main__":
    t0=time.time();A,B=ue[::2],ue[1::2]
    with ProcessPoolExecutor(13) as ex:
        go=lambda on,P,v:np.array([q for r in ex.map(sup,[(on,P[i:i+40],v) for i in range(0,len(P),40)]) for q in r]) if len(P) else np.zeros(0)
        print("== T6 + T13 on planted cuts (42 lashes cut in pieces, gaps 6-21 px, 12 % missing, 12 false pieces)");best=None
        for bend in(0,1):
            for one in(0,1):
                for lim in(1.,1.5,2.2,3.):
                    q=np.array(list(ex.map(_pl,[(s,bend,one,lim) for s in range(24)]))).sum(0);f=2*q[0]/(q[1]+q[2])
                    if best is None or f>best[0]:best=(f,bend,one,lim)
                    if lim in(1.5,2.2):print("   %s, %s, limit %.1f: right joins found %.2f, joins that are right %.2f"%("bend held" if bend else "straight","one-to-one" if one else "nearest",lim,q[0]/q[2],q[0]/q[1]))
        q=np.array(list(ex.map(_pl,[(s,)+best[1:] for s in range(100,140)]))).sum(0);print("   chosen bend %d one-to-one %d limit %.1f; other cuts: found %.2f, right %.2f"%(*best[1:],q[0]/q[2],q[0]/q[1]),flush=True)
        r=np.random.default_rng(1);good=[];bad=[];
        for i,x in enumerate(al):
            for k in range(5,len(x)-5,3):good.append(piece(x,k))
        for _ in range(400):
            i,j=r.integers(42,size=2)
            if i==j:continue
            d,k=cKDTree(al[j]).query(al[i]);u=int(d.argmin())
            if d.min()<4 and 5<=u<len(al[i])-5 and 5<=k[u]<len(al[j])-5:
                for sj in(1,-1):y=al[j][k[u]:][:5] if sj==1 else al[j][:k[u]+1][::-1][:5];z=np.vstack([al[i][u-4:u+1],y[1:]]);bad.append(z)
        g,b,sc=go(0,good,ue),go(0,bad,ue),go(1,good,ue);tg=np.array([abs(np.degrees(np.arctan2(*(np.cross(z[4]-z[0],z[-1]-z[4]),(z[4]-z[0])@(z[-1]-z[4]))))) for z in bad]);h=tg>12;print("== T12 joint support, openings with one line across the joint: inside real lashes %.2f, wrong joins at crossings %.2f (turn > 12 deg: %.2f), scrambled %.2f"%(np.median(g),np.median(b),np.median(b[h]) if h.any() else np.nan,np.median(sc)))
        for th in(.03,.05,.08,.12):print("   cut below %.2f: wrong joins cut %.2f (turn > 12 deg %.2f), real lash cut %.2f"%(th,(b<th).mean(),(b[h]<th).mean(),(g<th).mean()))
        print("%.0f s"%(time.time()-t0),flush=True)
        def grow(X,vot,th,steps=8,on=0):   # X ordered towards the free end
            X=[x.copy() for x in X];live=list(range(len(X)));n0=[len(x) for x in X]
            for _ in range(steps):
                Q=[];w=[]
                for i in live:a=arcs(X[i]);Q+=a;w+=[i]*len(a)
                v=go(on,Q,vot);w=np.array(w);nl=[]
                for i in live:
                    k=np.nonzero(w==i)[0];j=k[v[k].argmax()]
                    if v[j]>=th and v[j]*len(vot)>=3:X[i]=rs(np.vstack([X[i],Q[j][5:]]));nl.append(i)
                live=nl
                if not live:break
            return X,n0
        S1=[a for x in al for a in arcs(x)];vs=go(1,S1,ue).reshape(len(al),-1).max(1);thg=max(np.quantile(vs,.99),3/len(ue));print("== T11 growing, limit from scrambled openings %.3f"%thg)
        for cutpx in(24,45):
            m=cutpx//3;K=[(i,s) for i,x in enumerate(al) for s in(0,1) if len(x)-m>=10];X=[(al[i] if s else al[i][::-1])[:-m] for i,s in K];Y,n0=grow(X,ue,thg);hit=[];wr=[];tot=0
            for (i,s),y,n in zip(K,Y,n0):
                nw=y[n:];tr=(al[i] if s else al[i][::-1])[-m:];T=cKDTree(rs(al[i],1.));tot+=m
                if len(nw):
                    f,k=endfit(al[i] if s else al[i][::-1],False);full=np.vstack([rs(al[i],1.),f(k+np.arange(0,60.))]);ds=cKDTree(full).query(nw)[0];wr.append((ds>3).mean());hit.append((cKDTree(nw).query(tr)[0]<3).sum())
            print("   %d px cut off the end: %.2f of the removed part found again, %.2f of what was added is off the lash (> 3 px)"%(cutpx,np.sum(hit)/tot,np.mean(wr) if wr else 0),flush=True)
        # ---- real list
        Pc=[pickle.load(open(f"detect/lash_pieces_{n}.pkl","rb")) for n in("60","n3")];L=[]
        for x in sorted([rs(l) for p in Pc for h_ in("half 1","half 2") for l in p[h_,.999]],key=lambda x:-len(x)):
            n=np.ones(len(x),bool) if not L else cKDTree(np.concatenate([rs(l,1.5) for l in L])).query(x)[0]>3.;e_=np.flatnonzero(np.diff(np.r_[0,n.astype(int),0]))
            for a,b_ in zip(e_[::2],e_[1::2]):
                if b_-a>=6:L.append(x[max(0,a-2):b_+2])
        def rate(nm,L):   # T14/15: explained traced length, charged for the list's own length without support
            T=cKDTree(np.concatenate([rs(l,1.) for l in L]));A_=cKDTree(np.concatenate([rs(a,1.) for a in al]));ex_=[];
            for e in ue:
                for f in PK[e][:1]:Z=np.concatenate([rs(x,3.) for x in FL[f] if len(x)>=8]);ex_.append((T.query(Z)[0]<2.5).mean())
            r=np.random.default_rng(0);sh_=np.mean([[(cKDTree(np.concatenate([rs(l,1.) for l in L])+r.choice([-1,1],2)*r.uniform(8,20,2)).query(np.concatenate([rs(x,3.) for x in FL[PK[e][0]] if len(x)>=8]))[0]<2.5).mean() for e in ue[::5]] for _ in range(4)]);cov=np.mean([(T.query(a)[0]<3).mean() for a in al]);wh=np.mean([max((cKDTree(rs(l,1.)).query(a)[0]<3).mean() for l in L) for a in al]);new=sum(3*(A_.query(l)[0]>5).sum() for l in L);print("   %-34s lines %3d, length %5d px | explains %.2f of the traced lines (moved aside %.2f) | the 42: covered %.2f, by ONE line %.2f | beyond the 42: %d px"%(nm,len(L),sum(3*len(l) for l in L),np.mean(ex_),sh_,cov,wh,new),flush=True)
        print("== REAL");rate("the 42 alone",al);rate("pieces of both finders, no doubles",L)
        def chain(L,K):
            nx={};[nx.update({u:v,v:u}) for u,v,_ in K];used=set();o=[]
            for s in range(len(L)):
                if s in used or ((s,0) in nx and (s,1) in nx):continue
                st=(s,0) if (s,0) not in nx else (s,1);y=[];c=st;J=[]
                while c is not None and c[0] not in used:
                    i,d=c;used.add(i);p=L[i] if d==0 else L[i][::-1];
                    if y:J.append((y[-1][-1],p[0]))
                    y.append(p);c=nx.get((i,1-d))
                o.append(rs(np.vstack(y)))
            for s in range(len(L)):
                if s not in used:o.append(L[s])
            return o
        K=links(L,*best[1:]);jp=[]
        for (i,s),(j,t),_ in K:a=L[i] if s else L[i][::-1];b_=L[j] if not t else L[j][::-1];y=rs(np.vstack([a[-7:],b_[:7]]));c=int(cKDTree(y).query((a[-1]+b_[0])/2)[1]);jp.append(piece(y,min(max(c,4),len(y)-5)))
        v=go(0,jp,ue);v1=go(1,jp,ue);print("   joins proposed %d; support across the join median %.2f (scrambled %.2f)"%(len(K),np.median(v),np.median(v1)));tc=.05;K2=[k for k,q in zip(K,v) if q>=tc];print("   joins kept after the cut rule: %d"%len(K2));L2=chain(L,K2);rate("joined",L2)
        ends=[(x if s else x[::-1]) for x in L2 for s in(0,1)]
        Y,n0=grow(ends,A,thg);add=[y[n-5:] for y,n in zip(Y,n0) if len(y)>n];ck=[p for a in add for p in [a[:9]] if len(a)>=9];vv,v0=go(0,ck,B),go(1,ck,B);print("   grown on half the openings: %d of %d ends, %d px; on the OTHER half those steps have support %.2f (scrambled %.2f), above the limit %.2f"%(len(add),len(ends),sum(3*(len(a)-5) for a in add),np.median(vv),np.median(v0),(vv>=thg).mean()))
        Y,n0=grow(ends,ue,thg);L3=[]
        for i in range(len(L2)):a,b_=Y[2*i],Y[2*i+1];na=len(a)-n0[2*i];L3.append(np.vstack([a[len(a)-na:][::-1],b_]) if na else b_)
        F_=[];
        for x in sorted(L3,key=lambda x:-len(x)):
            n=np.ones(len(x),bool) if not F_ else cKDTree(np.concatenate([rs(l,1.5) for l in F_])).query(x)[0]>2.5
            if n.mean()>.35 and n.sum()>=6:F_.append(x)
        rate("joined + grown, doubles out",F_);pickle.dump(dict(pieces=L,joined=L2,grown=F_,best=best,thg=thg),open("detect/five_tricks.pkl","wb"));print("FIVEDONE %.0f s"%(time.time()-t0))
