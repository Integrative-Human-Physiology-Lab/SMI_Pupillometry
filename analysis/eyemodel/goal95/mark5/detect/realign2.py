from realign import *
FR=[g for c,g in V.L if c==4 and V.G["state"][I[g]]==2];ok=[i for i,t in enumerate(T) if not(t["view"]=="clip5" and t["line"] in(3,10,20))];rows={}
B0=[];AT={};R=[];CL=[i for i in ok if T[i]["view"]=="clip5" and T[i]["line"] in(8,26,7,15,24,11,17,14,1,2,6,16,102,103,18,12,22,19,21,5)]
def clump(P,q,c):return [np.c_[p[:,0]+q[0]+q[2]*(p[:,1]-c[1])/100+q[4]*(p[:,0]-c[0])/100,p[:,1]+q[1]+q[3]*(p[:,1]-c[1])/100+q[5]*(p[:,0]-c[0])/100] for p in P]
for f in FR:
    P=[carry(t,f) for t in T];A=pic(f);S_=[P[i] for i in CL];s0=val(S_,A).mean();rows[f]=s0
base=np.median([rows[f] for f in FR if 42709<=f<=42723]);print("right side score per frame",{f:round(float(s),2) for f,s in rows.items()},"middle",round(float(base),2))
FX=[f for f in FR if rows[f]<base-.08];print("frames to correct",FX)
for f in FX:
    P=[carry(t,f) for t in T];A=pic(f);S_=[P[i] for i in CL];c=np.concatenate(S_).mean(0)
    r=DE(lambda q:-val(clump(S_,q,c),A).mean()+.00002*(q[0]**2+q[1]**2)+.00004*np.sum(np.square(q[2:])),[(-25,25),(-30,50),(-15,15),(-10,40),(-15,15),(-10,25)],maxiter=60,popsize=10,seed=1,polish=False)
    N=clump(S_,r.x,c);s1=val(N,A).mean();N2=[]
    for p in N:
        k=p.mean(0);e=DE(lambda q:-val([p+[q[0],q[1]]+np.c_[q[2]*(p[:,1]-k[1])/60,0*p[:,1]]],A).mean()+.002*(q[0]**2+q[1]**2+q[2]**2)/4,[(-6,6),(-6,6),(-5,5)],maxiter=12,popsize=6,seed=0,polish=False).x;N2.append(p+[e[0],e[1]]+np.c_[e[2]*(p[:,1]-k[1])/60,0*p[:,1]])
    s2=val(N2,A).mean();print(f,"%.2f -> %.2f -> %.2f"%(rows[f],s1,s2),r.x.round().tolist(),flush=True)
    if s2>rows[f]+.05:
        for i,p in zip(CL,N2):AT.setdefault(i,{})[f]=p
    R.append((f,S_,N2))
json.dump({str(i):{str(f):(p+[900,0]).round(1).tolist() for f,p in d.items()} for i,d in AT.items()},open("detect/at5.json","w"))
W_=[]
for f,a_,b_ in R[:4] if len(R)<5 else [R[0],R[1],R[len(R)//2],R[-1]]:
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);y0=int(np.concatenate(b_)[:,1].min())-30;z=2.4;b=cv2.resize(a[y0:y0+280,340:787],None,fx=z,fy=z);o=[b.copy(),b.copy()]
    for g,X in zip(o,(a_,b_)):
        for p in X:cv2.polylines(g,[((p-[340,y0]+.5)*z).astype(np.int32)],0,(60,160,255),2,16)
    cv2.putText(o[0],str(f),(8,26),0,.8,(255,255,255),2);W_.append(np.hstack(o))
if W_:cv2.imwrite("nets/chk.png",np.vstack(W_))
