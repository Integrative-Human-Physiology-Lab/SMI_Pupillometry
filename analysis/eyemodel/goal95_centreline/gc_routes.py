"""CARRY POINTS 42957 -> 42966 THROUGH OTHER PASSAGES (PREREG_slow.json). hop = band affine from a full search + smooth residual flow; there-and-back per point. -> routes.pkl"""
from gc_tie import *
from multiprocessing import Pool
dis=None
def flow(Ta,Ib,A,sm=9.):
    """residual displacement field in the coordinates of a: Ta(p) ~ Ib(A(p + d(p)))"""
    global dis
    if dis is None: dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(1)
    J=cv2.warpAffine(Ib,A.astype(np.float32),(Ta.shape[1],Ta.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); u=lambda h:np.clip(128+42*cv2.GaussianBlur(h,(0,0),1.),0,255).astype(np.uint8); f=dis.calc(u(Ta),u(J),None); f=np.clip(f,-14,14); return cv2.GaussianBlur(f,(0,0),sm)
def smp(F,p):
    x=np.clip(p[:,0],0,F.shape[1]-1.001); y=np.clip(p[:,1],0,F.shape[0]-1.001); i=x.astype(int); j=y.astype(int); u=(x-i)[:,None]; v=(y-j)[:,None]; return F[j,i]*(1-u)*(1-v)+F[j,i+1]*u*(1-v)+F[j+1,i]*(1-u)*v+F[j+1,i+1]*u*v
def hop(a,b,pol,rng):
    m,v=match(H_(a),H_(b),pol,rng,14); A=m[1]; F=flow(H_(a),H_(b),A); pb=ap(A,pol); m2,_=match(H_(b),H_(a),pb,(-int(m[2][0])-15,-int(m[2][0])+15,-int(m[2][1])-15,-int(m[2][1])+15),4); B=m2[1]; G=flow(H_(b),H_(a),B)
    f=lambda p:ap(A,p+smp(F,p)); g=lambda p:ap(B,p+smp(G,p)); x,y=np.meshgrid(np.arange(pol[:,0].min(),pol[:,0].max(),12),np.arange(pol[:,1].min(),pol[:,1].max(),12)); q=np.stack([x.ravel(),y.ravel()],1); q=q[[cv2.pointPolygonTest(pol.astype(np.float32),tuple(map(float,t)),False)>=0 for t in q]]; tb=np.linalg.norm(g(f(q))-q,axis=1)
    return dict(a=a,b=b,A=A,F=F.astype(np.float16),B=B,G=G.astype(np.float16),score=m[0],rival=v[0] if v else 0.,shift=m[2],tb=float(np.median(tb)),tb90=float(np.percentile(tb,90)),res=float(np.median(np.linalg.norm(smp(F,q),axis=1))),pol=pb)
R={"R1":[42957,62399,62400,62401,62402,62403,42960,42961,42962,42963,42964,42966],"R1b":[42957,62401,42960,42962,42966],"R2":[42957,56625,56626,56627,56628,56629,56630,42966],"R2b":[42957,56625,56626,56627,56628,42960,42962,42966],"R3":[42957,43413,43412,43411,43408,43404,43400,43399,43398,42966],"R4":[42957,18162,18163,18164,18165,18166,18167,18168,18169,18171,18172,42966],"direct":[42957,42959,42960,42962,42966]}
def carry(P,hs,back=False):
    for h in (hs[::-1] if back else hs):
        A,F=(h["B"],h["G"]) if back else (h["A"],h["F"]); P=ap(A,P+smp(F,P))
    return P
def run(n):
    pol=BD[42957]; out=[]; r=R[n]
    for a,b in zip(r[:-1],r[1:]): cross=abs(a-b)>40; h=hop(a,b,pol,(-70,70,-75,75)); out.append(h); pol=h["pol"]
    return n,out
if __name__=="__main__":
    with Pool(3) as p: Z=dict(p.imap_unordered(run,list(R)))
    pickle.dump(Z,open(OUT+"routes.pkl","wb"))
    for n in R:
        print(n)
        for h in Z[n]: print(f"   {h['a']} -> {h['b']}: score {h['score']:.2f} rival {h['rival']:.2f} shift {h['shift'].round(0)} residual {h['res']:.1f} there-and-back {h['tb']:.2f} (p90 {h['tb90']:.1f})")
