# is the model's tracked place (strand_all X, basis of the 1.05 / .67 px scores) the same lash as the one found by shape in the traced lines? first 22 lashes, 4 long openings, common lash coordinates
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/inside_known.py").read();exec(s[:s.index("for e in(55625")])
S=pickle.load(open("detect/strand_all.pkl","rb"));C=[np.asarray(c,float) for c in S["C"]];CA=np.concatenate(C);P=pickle.load(open("detect/inside_known.pkl","rb"));A_=[]
for e in P:
    F=[int(np.nonzero(H==h)[0][0]) for h in R[e]["F"]];T=dens(F[1::2]);Y=[]
    for h in R[e]["F"]:
        X=np.concatenate([np.asarray(x,float) for x in S["OUT"][int(h)]["X"]]);Q=np.c_[X,np.ones(len(X))];w=np.ones(len(X))
        for _ in range(6):c=np.linalg.lstsq(Q*w[:,None],CA*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(CA-Q@c).T)/.7))
        Y.append(Q@c)
    Y=np.median(Y,0);k=0;r=[]
    for i,c in enumerate(C):
        y=rs(Y[k:k+len(c)],2.);k+=len(c);x=al[i];p=P[e]["place"][i];cr=lambda a,b:np.median(cKDTree(rs(b,.5)).query(a)[0]);r.append((on(x,T),on(y,T),P[e]["s1"][i],cr(y,x),cr(p,x),cr(y,p),P[e]["sure"][i]))
    r=np.array(r,float);u=r[:,6]>0;A_.append(r);print("opening %d | on traced lines (unseen frames): flat %.2f, model's tracked place %.2f, shape place %.2f | distance from flat, px: model %.1f, shape %.1f | model to shape place %.1f px (clearly placed lashes: %.1f, n %d; closer than 1.5 px: %d)"%(e,*r[:,:3].mean(0),*np.median(r[:,3:5],0),np.median(r[:,5]),np.median(r[u,5]),u.sum(),(r[u,5]<1.5).sum()),flush=True)
a=np.concatenate(A_);u=a[:,6]>0;b=u&(a[:,5]>=1.5);print("where they disagree (n %d): model's place on traced lines %.2f, shape place %.2f"%(b.sum(),a[b,1].mean(),a[b,2].mean()));print("where they agree (n %d): %.2f, %.2f"%((u&~b).sum(),a[u&~b,1].mean(),a[u&~b,2].mean()))
