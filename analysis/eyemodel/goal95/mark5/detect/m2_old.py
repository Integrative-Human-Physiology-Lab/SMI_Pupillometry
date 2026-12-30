# the old 22-lash places in the same test as m2_error.py
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2_error.py").read();exec(s.split('\nif __name__=="__main__":')[0])
O=pickle.load(open("detect/strand_all.pkl","rb"));C=[np.asarray(c,float) for c in O["C"]];al=[rs(c,2.) for c in C];N=22;DIR=np.array([(x[-1]-x[0])/np.hypot(*(x[-1]-x[0])) for x in al]);NO=np.c_[-DIR[:,1],DIR[:,0]];P0=np.array([six(x) for x in al]);MU=P0.reshape(-1,2).mean(0);XA=np.concatenate([np.stack([NO[i,a]*np.c_[(P0[i]-MU)/100,np.ones(6)] for i in range(N)]) for a in(0,1)],-1);touch=np.array([[i==j or (cKDTree(al[i]).query(al[j])[0]<4).mean()>.15 for j in range(N)] for i in range(N)])
Cc=np.concatenate(C);co={}
for f,o in O["OUT"].items():
    if o["corr"]<.7:continue
    X=np.concatenate([np.asarray(x,float) for x in o["X"]]);A=np.c_[X,np.ones(len(X))];w=np.ones(len(X))
    for _ in range(6):c=np.linalg.lstsq(A*w[:,None],Cc*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(Cc-A@c).T)/.7))
    r=np.split(A@c,np.cumsum([len(q) for q in C])[:-1]);co[int(f)]=np.array([((six(r[i])-six(C[i]))@NO[i]) for i in range(N)])
def go(E_,nm):
    Y=[];h=[];n=[]
    for e in E_:
        q=[co[int(f)] for f in H[ep==e] if int(f) in co]
        if len(q)<2:continue
        q=np.array(q);n.append(len(q));Y.append(q.mean(0));m=len(q)//2;h.append(np.abs(q[:m].mean(0)-q[m:].mean(0)))
    Y=np.array(Y);h=np.array(h);print(nm,"openings",len(Y),"frames",sum(n),"| halves differ %.2f/%.2f px"%(h.mean(),np.median(h)));say("OLD places",Y,np.ones(Y.shape[:2]),np.ones(Y.shape[:2],bool))
if __name__=="__main__":go(Lg,"8 long");go(np.unique(ep),"all with 2+")
