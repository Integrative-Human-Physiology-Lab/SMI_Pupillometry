# full lashes traced in frame 1 (eye shut), followed into frames 2..11. Step 1->2 and 2->3: affine then a gentle quadratic bend. Compared with the independent set traced in frame 3
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from chain2 import *
O=[np.array(q) for q in json.load(open("detect/f42609.json"))];g_=lambda n:O[n-1]
SRC={"61":g_(1)[1:],"62":g_(2),"63":g_(3)[1:],"64":np.vstack([g_(12)[1:],g_(13)]),"65":g_(14),"66":g_(20)[1:],"67":g_(24)[1:],"68":g_(22),"69":g_(30)[1:]}
V=[]
for q in SRC.values():s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(0,s[-1],2.);V.append(gf(np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])],6,axis=0,mode="nearest"))
def W(p,L,C):
    M=mv(p[:6],L,C)
    if len(p)==6:return M
    o=[]
    for q,m in zip(L,M):u=(q-C)/120;b=np.c_[u[:,0]**2,u[:,0]*u[:,1],u[:,1]**2];o.append(m+np.c_[b@p[6:9],b@p[9:12]])
    return o
def st(L,g,B,seed,bend=True):
    N=net(g);C=np.vstack(L).mean(0);r=DE(lambda p:-sc(N,W(p,L,C)),B,maxiter=140,popsize=14,seed=seed,tol=1e-7)
    if not bend:return W(r.x,L,C),-r.fun
    from scipy.optimize import minimize
    f=lambda p:-sc(N,W(p,L,C))+2e-5*np.sum(np.square(p[6:]));x=np.r_[r.x,np.zeros(6)];D_=[(a-.02*(b-a)*0-abs(b-a)*.1,b+abs(b-a)*.1) for a,b in B]+[(-14,14)]*6
    r2=DE(f,[(x[i]-w,x[i]+w) for i,w in enumerate((12,12,.12,.08,.12,.12))]+[(-14,14)]*6,maxiter=120,popsize=10,seed=seed,tol=1e-7,x0=x);return W(r2.x,L,C),sc(N,W(r2.x,L,C))
B1=[(-90,90),(-150,150),(-.5,.5),(.75,1.3),(.45,1.4),(-.5,.5)];B2=[(-110,110),(-220,30),(-.5,.5),(.75,1.3),(.45,1.4),(-.5,.5)]
def go(L,seed,F=range(42610,42620)):
    o={42609:(L,sc(net(42609),L))}
    for g in F:L,s=st(L,g,B1 if g==42610 else B2 if g in(42611,42612) else SM,seed,g<=42612);o[g]=(L,s)
    return o
if __name__=="__main__":
    S=[go(V,s) for s in(0,1,2)];cx=np.vstack(V).mean(0)[0];M=[go([np.c_[2*cx-q[:,0],q[:,1]] for q in V],s) for s in(0,1)]
    d=lambda a,b:np.hypot(*(np.vstack(a)-np.vstack(b)).T).mean();S.sort(key=lambda o:-np.mean([o[f][1] for f in o]))
    for f in S[0]:print("frame %2d score %s  mirrored %s  apart %s px"%(f-42608,[round(s[f][1],3) for s in S],[round(m[f][1],3) for m in M],[round(float(d(S[0][f][0],s[f][0])),1) for s in S[1:]]))
    P=json.load(open("detect/chain2.json"));print("nearest frame-3 lash to each frame-1 lash, in frames 3 / 7 / 10 (px):")
    for i,n in enumerate(SRC):
        r=[]
        for f in(42611,42615,42618):
            q=S[0][f][0][i];e=[np.median(np.hypot(*(np.array(p)[:,None]-q[None]).transpose(2,0,1)).min(1)) for p in P[str(f)]];r.append("%d: %.1f"%(51+int(np.argmin(e)),min(e)))
        print("  ",n,r)
    json.dump({str(f):{n:q[::4].round(2).tolist() for n,q in zip(SRC,S[0][f][0])} for f in S[0]},open("detect/chain1.json","w"));R=[];z=1.3
    for f in(42609,42610,42611,42612,42615,42618):
        y0={42609:640,42610:600,42611:480}.get(f,320);p=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[y0:y0+380,160:787],None,fx=z,fy=z,interpolation=2);g=p.copy()
        for i,(n,q) in enumerate(zip(SRC,S[0][f][0])):
            k=((q-[160,y0]+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*20,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(g,[k],0,co,1,16);cv2.putText(g,n,tuple(int(v) for v in k[-1]),0,.5,co,1,16)
        cv2.putText(p,"frame %d"%(f-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack([p,g]))
    cv2.imwrite("nets/chk.png",np.vstack(R[:3]));cv2.imwrite("nets/chk2.png",np.vstack(R[3:]))
