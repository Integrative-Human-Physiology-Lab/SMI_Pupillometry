import numpy as np,cv2,json
LN=["K1","K2","K3","N4","N5"];T=json.load(open("tracks.json"));Z=np.load("full.npz");w=np.arange(-15,16)
CL=[(49993,50049),(42609,42650),(42943,43008),(63444,63530),(42700,42738)]
G={a+i:cv2.GaussianBlur(im,(0,0),1.).astype(np.float32) for a,b in CL for i,im in enumerate(Z[str(a)])}
OK={"b":(49996,50016),"b2":(50036,50049),"d":(42613,42619),"e":(42951,42957)}
L={f:{} for f in G}
for n,(a,b) in OK.items():
    for f in range(a,b+1):L[f]={k:np.array(T[n][str(f)][k]) for k in LN}
nrm=lambda A:(A-A.mean())/(A.std()+1e-6)
def patch(im,P):
    u=np.gradient(P,axis=0);u/=np.linalg.norm(u,axis=1)[:,None];N=np.stack([-u[:,1],u[:,0]],1);return nrm(cv2.remap(im,(P[:,None,0]+w*N[:,None,0]).astype(np.float32),(P[:,None,1]+w*N[:,None,1]).astype(np.float32),1))
def mv(P,p):
    a=p[2];return (P-P[0])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).T+P[0]+p[:2]
def refine(A,P,im,p,r=(6,16)):
    s=lambda p:(A*patch(im,mv(P,p))).mean();s0,p=max((s((p[0]+x,p[1]+y,p[2])),(p[0]+x,p[1]+y,p[2])) for x in range(-r[0],r[0]+1,2) for y in range(-r[1],r[1]+1,2));st=np.array([1.,1.,.02])
    while st[0]>.1:
        q=max((s(tuple(np.array(p)+st*e)),tuple(np.array(p)+st*e)) for e in np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]))
        if q[0]>s0:s0,p=q
        else:st=st/2
    return s0,mv(P,p),p
SD={g:({k:patch(G[g],L[g][k]) for k in LN},L[g]) for g in(50009,50041,42616,42955)}
def place(f):
    best=(-1,)
    for g,(A,P) in SD.items():
        for y in range(-330,200,5):
            for x in range(-60,61,6):
                m=np.mean([(A[k]*patch(G[f],P[k]+[x,y])).mean() for k in LN])
                if m>best[0]:best=(m,g,x,y)
    m,g,x,y=best;R={k:refine(SD[g][0][k],SD[g][1][k],G[f],(x,y,0),(8,12)) for k in LN};return g,x,y,{k:(round(float(R[k][0]),2),R[k][1]) for k in LN}
seeds={}
for f in(63460,63475,63500,63525,42640,42648,42705,42714,42722,42970,42992,42962):
    g,x,y,R=place(f);sc={k:v[0] for k,v in R.items()};print(f,"from",g,x,y,sc,flush=True);seeds[f]={k:v[1] for k,v in R.items() if v[0]>.6}
json.dump({str(f):{k:v.tolist() for k,v in r.items()} for f,r in seeds.items()},open("seeds2.json","w"))
C=[(60,200,60),(60,60,255),(255,160,0),(0,220,255),(255,80,255)];O=[]
for f,r in seeds.items():
    im=cv2.createCLAHE(3.,(8,8)).apply(np.clip((np.minimum(G[f],190)-15)/175*255,0,255).astype(np.uint8));y0=max(0,int(np.median([p[0,1] for p in r.values()]))-150) if r else 300;c=cv2.cvtColor(im[y0:y0+400,1040:1680],cv2.COLOR_GRAY2BGR)
    for i,k in enumerate(LN):
        if k in r:cv2.polylines(c,[(r[k]-[1040,y0]).astype(int)],False,C[i],1,16)
    cv2.putText(c,str(f),(5,20),0,.6,(255,255,255),2);O.append(cv2.resize(c,(640,400)))
cv2.imwrite("seeds2.png",np.vstack([np.hstack(O[i:i+3]) for i in range(0,12,3)]))
