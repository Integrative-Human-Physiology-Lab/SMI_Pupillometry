import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
from f2c import *
f=42648;a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),1.3)
G={"80":[(463,635),(478,660),(492,682),(502,700),(512,718)],"81":[(512,620),(518,645),(530,665),(545,685),(562,702),(585,716),(605,726)],"82":[(541,622),(546,645),(555,665),(568,685),(585,703),(602,717),(622,727),(645,740),(668,750),(695,760),(725,767)],"83":[(575,642),(590,662),(605,688),(620,707),(638,723),(655,738),(672,750)],
"84":[(593,625),(607,645),(622,668),(637,688),(652,703),(668,722),(685,738)],"85":[(635,645),(650,662),(665,685),(680,705),(697,724),(712,742),(728,758)],"86":[(657,620),(672,640),(687,662),(702,683),(718,703),(733,720),(748,738)]}
F={n:settle(q,a-.8*nt(f)) for n,q in G.items()};json.dump({n:q[::3].round(2).tolist() for n,q in F.items()},open("detect/f40.json","w"))
z=2.6;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[560:800,420:787],None,fx=z,fy=z,interpolation=2);e=u.copy()
for n,q in F.items():
    c=(80,220,255) if n in("81","82","83") else (255,150,60) if n!="80" else (200,200,200);k=((q-[420,560]+.5)*z).astype(np.int32);cv2.polylines(e,[k],0,c,2,16);cv2.putText(e,n,tuple(int(v) for v in k[-1]+[4,10]),0,.6,c,2,16)
cv2.imwrite("nets/chk.png",np.vstack([u,e]))
# same lashes as 64..72? carry the frame 3 set here with a 6-number flat move, for every order-preserving assignment of 7 names onto 7 traces with a shift; judge by leaving one lash out
from rigid import rs,LS
O=json.load(open("detect/f3c.json"));A=O["42619"];B0=O["42611"];nm=["64","65","66","67","68","71","72"];tr=list(F)
def loo(S,pairs):
    e=[]
    for k in range(len(pairs)):
        T_=[p for i,p in enumerate(pairs) if i!=k];c=np.vstack([S[p[0]] for p in pairs]).mean(0)
        mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T
        def d(P,Q):D=P[:,None]-Q[None];return D[np.arange(len(P)),(D**2).sum(2).argmin(1)]
        fn=lambda m:np.concatenate([np.r_[d(mv(m,rs(S[a_])),rs(F[b],200)).ravel(),.5*d(rs(F[b]),mv(m,rs(S[a_],100))).ravel()] for a_,b in T_])
        q0=np.r_[(np.vstack([F[p[1]] for p in T_]).mean(0)-np.vstack([S[p[0]] for p in T_]).mean(0))/10,0,0,0,0];s=LS(fn,q0,loss="soft_l1",f_scale=3);e.append(np.hypot(*d(mv(s.x,rs(S[pairs[k][0]])),rs(F[pairs[k][1]],200)).T).mean())
    return np.mean(e),np.round(e,1).tolist()
for src,S in(("frame 3",B0),("frame 11",A)):
    for sh in(-2,-1,0,1,2):
        p=[(nm[i],tr[i+sh]) for i in range(7) if 0<=i+sh<7];r=loo(S,p);print(src,"shift",sh,"left-out lash %.1f px"%r[0],r[1])
    p=[(nm[i],tr[6-i]) for i in range(7)];r=loo(S,p);print(src,"reversed","%.1f"%r[0])
