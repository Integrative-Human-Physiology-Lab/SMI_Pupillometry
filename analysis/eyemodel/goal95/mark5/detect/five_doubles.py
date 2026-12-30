# two list lines close together: one lash or two? in the SAME frame, is there one traced line on each (two different traced lines side by side, >= 2.5 px apart), or only ever one of them? each finder on its own (two finders draw the same lash twice)
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/five_tricks.py").read();exec(s.split('\nif __name__=="__main__":')[0])
def pairs(X):
    o=[]
    for i in range(len(X)):
        for j in range(len(X)):
            if len(X[i])<=len(X[j]) and i!=j and (len(X[i])<len(X[j]) or i<j):
                d,k=cKDTree(rs(X[j],1.)).query(X[i]);m=d<8
                if m.mean()>.5:o.append((i,j,float(np.median(d[m]))))
    return o
def both(a):
    x,y=a;d=cKDTree(rs(y,1.)).query(x)[0];m=d<8;c=x[m];cy=y[cKDTree(rs(x,1.)).query(y)[0]<8];w=[c[a:a+9] for a in range(0,max(1,len(c)-8),6)];n2=n1=0
    for D in(Da,Db):
        for e in ue:
            for f in PK[e]:
                Ls=[l for l in D["FL"][f] if len(l)>=10]
                for p in w:
                    q=[]
                    for l in Ls:
                        l=rs(l,1.5)
                        if (l.max(0)<p.min(0)-6).any() or (l.min(0)>p.max(0)+6).any():continue
                        d_,k=cKDTree(l).query(p)
                        if (d_<7).mean()>.8:t=np.gradient(p,axis=0);t/=np.hypot(*t.T)[:,None];q.append(np.median(((l[k]-p)*np.c_[-t[:,1],t[:,0]]).sum(1)))
                    if q:
                        near=[v for v in q if abs(v)<7];n1+=1;n2+=len(near)>1 and np.ptp(near)>=2.5
    return n2/max(n1,1),n1
if __name__=="__main__":
    R=pickle.load(open("detect/five_tricks.pkl","rb"));F_=R["grown"];P=pairs(F_);print("close pairs in the list:",len(P))
    Pk=[p for p in pairs(al)];r=np.random.default_rng(0);single=[(F_[i],F_[i]+0) for i in range(len(F_)) if not any(i in p[:2] for p in P)]
    with ProcessPoolExecutor(13) as ex:a=list(ex.map(both,[(F_[i],F_[j]) for i,j,_ in P]));b=list(ex.map(both,[(al[i],al[j]) for i,j,_ in Pk]));c=list(ex.map(both,single))
    print("share of frames with TWO lines side by side: lone lines median %s | your confirmed neighbours (%d pairs) %s"%(np.round(np.median([q[0] for q in c]),2) if c else "-",len(b),[(round(p[2],1),round(q[0],2)) for p,q in zip(Pk,b)]))
    for p,q in sorted(zip(P,a),key=lambda z:-z[1][0]):print("  G%d-G%d, %.1f px apart: %.2f (n %d)"%(*p,*q))
    pickle.dump(dict(P=P,a=a,Pk=Pk,b=b,c=c),open("detect/five_doubles.pkl","wb"))
