import numpy as np,cv2,json
T=json.load(open("../../physics/data/partly.json"));LN=["K1","K2","K3","N4","N5"];OFF=np.array([820-235,60.])  # partly.json is in picture px (raw x - 235)
RUN=[("b",49960,50009,49996,50018),("b2",49960,50041,50030,50049),("d",42560,42616,42613,42619),("d2",42560,42642,42640,42649),("e",42560,42955,42949,42957)]
def rs(p,n=14):
    p=np.array(p,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];q=np.linspace(0,s[-1],n);return np.stack([np.interp(q,s,p[:,k]) for k in(0,1)],1)
out={}
for n,b,g,f0,f1 in RUN:
    if str(g) not in T:continue
    V=np.load(f"../phone_streak/vid/w{b}.npy",mmap_mode="r")
    I={f:cv2.GaussianBlur(np.array(V[f-b]),(0,0),1.0).astype(np.float32) for f in range(f0,f1+1)}
    out[n]={g:{k:rs(T[str(g)][k])-OFF for k in LN}}
    for d in(1,-1):
        cur=out[n][g];vel={k:np.zeros(2) for k in LN}
        for f in range(g+d,(f1 if d>0 else f0)+d,d):
            new={}
            for k in LN:
                P=cur[k];best=None
                # rigid search: shift + rotation, score = patch NCC along the lash (31 px wide)
                u=np.gradient(P,axis=0);u/=np.linalg.norm(u,axis=1)[:,None];N=np.stack([-u[:,1],u[:,0]],1);w=np.arange(-15,16)
                S=lambda im,Q,M:cv2.remap(im,(Q[:,None,0]+w*M[:,None,0]).astype(np.float32),(Q[:,None,1]+w*M[:,None,1]).astype(np.float32),1)
                A=S(I[f-d],P,N);A=(A-A.mean())/A.std();c=P[0]
                def sc(p):
                    a=p[2];R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]);Q=(P-c)@R.T+c+p[:2];B=S(I[f],Q,N@R.T);return (A*(B-B.mean())/(B.std()+1e-6)).mean(),Q
                cand=[(sc((vel[k][0]+x,vel[k][1]+y,0))[0],(vel[k][0]+x,vel[k][1]+y,0)) for x in range(-8,9,2) for y in range(-24,25,2)]
                s0,p=max(cand);st=np.array([1.,1.,.02])
                while st[0]>.1:
                    q=max(((sc(np.array(p)+st*e)[0],tuple(np.array(p)+st*e)) for e in np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])))
                    if q[0]>s0:s0,p=q
                    else:st=st/2
                new[k]=sc(p)[1];vel[k]=np.array(p[:2]);out.setdefault("score",{})[(n,f,k)]=s0
            out[n][f]=new;cur=new
sc=out.pop("score");J={n:{str(f):{k:(q+OFF).round(1).tolist() for k,q in r.items()} for f,r in sorted(v.items())} for n,v in out.items()};json.dump({n:{f:{k:[[x+235,y] for x,y in q] for k,q in r.items()} for f,r in v.items()} for n,v in J.items()},open("tracks.json","w"))
for n in J:print(n,{f:round(min(sc.get((n,int(f),k),1) for k in LN),2) for f in J[n]})
C=[(60,200,60),(60,60,255),(255,160,0),(0,220,255),(255,80,255)];rows=[]
for n,b,g,f0,f1 in RUN:
    if n not in J:continue
    V=np.load(f"../phone_streak/vid/w{b}.npy",mmap_mode="r");r=[]
    for f in np.linspace(f0,f1,4).astype(int):
        im=cv2.createCLAHE(3.,(5,5)).apply(np.clip((np.minimum(np.array(V[f-b]).astype(float),190)-15)/175*255,0,255).astype(np.uint8));z=1.5;h=J[n][str(f)];y0=int(min(p[0][1] for p in h.values()))-60-40;y0=max(0,y0);c=cv2.cvtColor(im[y0:y0+330,260:740],cv2.COLOR_GRAY2BGR);c=cv2.resize(c,None,fx=z,fy=z)
        for i,k in enumerate(LN):cv2.polylines(c,[((np.array(h[k])-OFF-(260,y0)+.5)*z).astype(int)],False,C[i],1,16)
        cv2.putText(c,str(f),(5,20),0,.6,(255,255,255),2);r.append(cv2.copyMakeBorder(c,0,495-c.shape[0],0,0,0) if c.shape[0]<495 else c)
    rows.append(np.hstack(r[:2]));rows.append(np.hstack(r[2:]))
cv2.imwrite("tracks.png",np.vstack(rows))
