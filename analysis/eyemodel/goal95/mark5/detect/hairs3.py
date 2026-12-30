# the hairs B, C, D (+ its end below K), E after the blink, followed frame to frame on lash network + curve network + dark lines. Names given later. Check: there and back again
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/through.py").read().split("for n,H,tail in")[0];exec(s)
def maps(n):
    M=0
    for k,w in(("ucs",1.),("lashnet",.7)):v=cv2.imread("v/%s/%d.png"%(k,42608+n),0).astype(np.float32)/255;M=M+w*cv2.GaussianBlur(v,(0,0),1.5)
    return M+.7*np.clip(ridge(n)[:,900:1860]/1.5,0,1)
Ms={n:maps(n) for n in range(29,42)}
G0={"C":((584,642),(657,725)),"D":((612,606),(716,750)),"tail":((734,776),(775,811)),"E":((654,627),(744,740))}
def snap(M,q,w):          # follow along a curved guide
    q=rs(q,60);t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None];nn=np.c_[-t[:,1],t[:,0]];O=np.arange(-w,w+.1,.5);P=q[:,None]+O[None,:,None]*nn[:,None];V=cv2.remap(M,P[...,0].astype(np.float32),P[...,1].astype(np.float32),1);C=-V.copy();B=np.zeros(C.shape,int)
    for i in range(1,60):
        for j in range(len(O)):k=np.arange(max(0,j-1),min(len(O),j+2));c=C[i-1,k]+.05*abs(k-j);m=c.argmin();B[i,j]=k[m];C[i,j]+=c[m]
    j=[int(C[-1].argmin())]
    for i in range(59,0,-1):j.append(B[i,j[-1]])
    j=np.array(j[::-1]);r=P[np.arange(60),j];r=np.c_[[np.convolve(np.pad(r[:,i],4,"edge"),np.ones(9)/9,"valid") for i in(0,1)]].T;return r,float(at(M,r).mean())
def d2(P,Q):return P-Q[np.hypot(*(P[:,None]-Q[None]).transpose(2,0,1)).argmin(1)]
def rot(z,q,c):a=z[2]/20;return (q-c)@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])+c+z[:2]
def step(A,m,n,z0=(0,0,0),near=False):         # stiff: shift + turn only, from frame m's full lines
    c=np.vstack(list(A.values())).mean(0);MM=cv2.GaussianBlur(Ms[n],(0,0),2);best=None
    for dx in(-9,0,9):
        for dy in(-12,0,12):
            z=LS(lambda z:np.concatenate([2.2-at(MM,rot(z,q,c)) for q in A.values()]+[.3*z[2:],(.5*(z[:2]-np.array(z0[:2])) if near else np.zeros(2))]),[z0[0]+dx,z0[1]+dy,z0[2]],diff_step=1e-2,x_scale=[5,5,1]);best=z if best is None or z.cost<best.cost else best
    return {k:snap(Ms[n],rot(best.x,q,c),4)[0] for k,q in A.items()},best.x
T0={30:{k:snap(Ms[30],np.array(v,float),7)[0] for k,v in G0.items()}};T0[29],_=step(T0[30],30,29);Z={30:np.zeros(3)};
for n in range(31,42):T0[n],Z[n]=step(T0[30],30,n,Z[n-1])
for n in(33,32):T0[n],Z[n]=step(T0[30],30,n,(Z[31]+Z[34])/2,True)      # these two slid along the hairs when free
print("shift, turn (deg) from frame 30:",{n:[*z[:2].round(1).tolist(),round(float(np.degrees(z[2]/20)),1)] for n,z in Z.items()})
bk={n:step(T0[n],n,30,-Z[n])[0] for n in range(31,42)};print("and back to 30, px:",{n:{k:round(float(np.hypot(*d2(b[k],T0[30][k]).T).mean()),1) for k in b} for n,b in bk.items()})
for n in sorted(T0):print(n,{k:(round(float(at(Ms[n],q).mean()),2),q[-1].round(0).tolist()) for k,q in T0[n].items()})
json.dump({str(42608+n):{k:(q+[900,0]).round(1).tolist() for k,q in d.items()} for n,d in T0.items()},open("detect/hairs3.json","w"))
W=[]
for n in(31,32,33,34,36,39):
    g=cv2.cvtColor(cv2.resize(cv2.createCLAHE(3,(4,4)).apply(np.minimum(I[n-1],190))[570:840,1450:1687],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC),8);h=g.copy()
    for k,q in T0[n].items():cv2.polylines(h,[((q-[550,570])*2.6).astype(int)],False,{"C":(120,255,120),"D":(80,220,255),"tail":(80,220,255),"E":(255,160,120)}[k],2,cv2.LINE_AA)
    cv2.putText(g,"frame %d"%n,(8,26),0,.8,(80,255,255),2);W.append(np.hstack([g,h]))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(W[i:i+2]) for i in(0,2,4)]))
