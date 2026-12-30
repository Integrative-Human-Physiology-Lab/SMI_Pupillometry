# lashes fade in and out (Valentin, #164): support per short piece (24 px, every 12 px), not per whole line. a piece counts in an opening when one line there covers >= .85 of it within 1.6 px. pieces confirmed on the other half; then chained when they overlap along one seen line. control = openings scrambled
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from lash_mergen3 import *
def job2(a):
    on,seeds,vot=a;global _B
    if "_B" not in globals():_B={}
    if on not in _B:_B[on]={i:[(l.min(0)-3,l.max(0)+3,cKDTree(l)) for l in(rs(x,1.5)+sh(e,on) for x in FL[i] if len(x)>=8)] for e in ue for i in PK[e]}
    B=_B[on];o=[]
    for x in seeds:
        lo,hi=x.min(0),x.max(0);o.append(np.mean([any((b0<=hi).all() and (b1>=lo).all() and (t.query(x,distance_upper_bound=1.6)[0]<1.6).mean()>=.85 for f in PK[e] for b0,b1,t in B[f]) for e in vot]))
    return o
def cut(X):
    P=[];O=[]
    for i,x in enumerate(X):
        for a in range(0,len(x)-8,4):P.append(x[a:a+9]);O.append((i,a))
    return P,O
if __name__=="__main__":
    al=[rs(c) for c in pickle.load(open("detect/_al_tmp.pkl","rb"))];AT=cKDTree(np.concatenate([rs(a,1.) for a in al]));A,B=ue[::2],ue[1::2];res={}
    with ProcessPoolExecutor(12) as ex:
        go=lambda on,P,v:np.array([q for r in ex.map(job2,[(on,P[i:i+60],v) for i in range(0,len(P),60)]) for q in r])
        for nme,fi,co in(("half 1",A,B),("half 2",B,A)):
            Q={}
            for on in(0,1):X=[rs(x,3.)+sh(e,on) for e in fi for x in FL[PK[e][0]] if len(x)>=8];P,O=cut(X);Q[on]=(X,P,O,go(on,P,fi))
            for qn in(.99,.999):
                th=np.quantile(Q[1][3],qn);m="%s, control %.1f %% -> threshold %.2f"%(nme,qn*100,th)
                for on in(0,1):
                    X,P,O,v=Q[on];K=np.nonzero(v>th)[0];c=go(on,[P[k] for k in K],co) if len(K) else np.zeros(0);G=K[c>th];byl={}
                    for k in G:byl.setdefault(O[k][0],[]).append(O[k][1])
                    ch=[]   # runs of confirmed neighbouring pieces on one seen line
                    for i,s in byl.items():
                        s=sorted(s);r=[s[0],s[0]]
                        for a in s[1:]:
                            if a-r[1]<=8:r[1]=a
                            else:ch.append(X[i][r[0]:r[1]+9]);r=[a,a]
                        ch.append(X[i][r[0]:r[1]+9])
                    ch.sort(key=lambda x:-len(x));L=[]
                    for x in ch:
                        n=np.ones(len(x),bool) if not L else cKDTree(np.concatenate([rs(l,1.5) for l in L])).query(x)[0]>3.
                        e_=np.flatnonzero(np.diff(np.r_[0,n.astype(int),0]))
                        for a,b in zip(e_[::2],e_[1::2]):
                            if b-a>=6:L.append(x[max(0,a-2):b+2])
                    tot=sum(3*len(l) for l in L);m+=" | %s pieces %d, confirmed %d (%.0f %%), lines %d, length %d px"%("SCRAMBLED" if on else "real",len(K),len(G),100*len(G)/max(len(K),1),len(L),tot)
                    if not on:
                        T=cKDTree(np.concatenate([rs(l,1.) for l in L]));u=np.array([(T.query(a)[0]<3).mean() for a in al]);new=sum(3*(AT.query(l)[0]>5).sum() for l in L);m+=", the 42 covered %.2f (lashes under .5: %d), NEW length %d px"%(u.mean(),(u<.5).sum(),new);res[nme,qn]=L
                    else:res[nme,qn,"scr"]=tot
                print(m,flush=True)
    pickle.dump(res,open("detect/lash_pieces_n3.pkl","wb"));print("PIECESDONE")
