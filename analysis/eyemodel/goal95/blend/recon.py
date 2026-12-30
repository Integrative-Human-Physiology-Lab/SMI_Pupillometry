"""RECONSTRUCTOR, first joined version: mix of all tools (maps/) + lash line + movement (move.py) + LASH MEMORY v6 (its own code: predict, snake, surest first, doubles, grow ends). every lash keeps its number through the clip.
walks per clip: forward, backward. usage: recon.py [clips]   -> recon_{clip}_{walk}.pkl
exam: traced frames, same judge as before; and 'hidden': the traced frame's own picture is never shown to the memory, only the remembered places are judged (control: 8 px beside)"""
import sys,os,json,pickle,time,numpy as np,cv2
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/blend/";M="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/";sys.path[:0]=[LD.CODE+"blend"]
OFFS=float(os.environ.get("OFFS",".5"));FR=json.load(open(M+"frames.json"));CL={50006:0,50040:0,42616:1,42954:2,42966:2,42716:4}
def setup():
    os.chdir(M);sys.argv=[sys.argv[0]];sys.path.insert(0,LD.CODE+"mark5/detect");import lash_memory6 as W,move as V;cv2.setNumThreads(1)
    def look(E,P,T_):   # mix maps: every direction bin is complete, so only between the two nearest bins
        H,Wd=E.shape[1:];x=np.clip((P[...,0]+.5)*.6-.5,0,Wd-1.01);y=np.clip((P[...,1]+.5)*.6-.5,0,H-1.01);b=(np.arctan2(T_[...,1],T_[...,0])%np.pi)/np.pi*12%12;b0=np.floor(b).astype(int);w=b-b0;xi=x.astype(int);yi=y.astype(int);fx=x-xi;fy=y-yi;g=lambda q:E[q,yi,xi]*(1-fx)*(1-fy)+E[q,yi,xi+1]*fx*(1-fy)+E[q,yi+1,xi]*(1-fx)*fy+E[q,yi+1,xi+1]*fx*fy;return g(b0%12)*(1-w)+g((b0+1)%12)*w
    W.look=look;return W,V
def emap(f):L=np.load(f"{B}maps/{f}.npy").astype(np.float32);p=1/(1+np.exp(-(L-OFFS)));p[:,:,469:]=0;return p
def lin(f):
    from tracer import trace
    return f,trace(emap(f))
def go(a):
    c,name,hide=a;W,V=setup();fr=[f for k,f in FR if k==c and f!=hide and os.path.exists(f"{B}maps/{f}.npy")];LN=pickle.load(open(B+f"lines_{OFFS}.pkl","rb"));z={f:float(V.TOP[f][:787].mean()) for f in fr};ep={};e=0
    for i,f in enumerate(fr):
        if i and abs(z[f]-z[fr[i-1]])>60:e+=1
        ep[f]=e
    W.EP,W.Z=ep,z;K={}
    def fld(a,b):
        if (a,b) not in K:
            if len(K)>40:K.clear()
            K[a,b]=(np.array([[1.,0,0],[0,1,0]]),V.field(a,b))
        return K[a,b]
    o=fr if name=="forward" else fr[::-1];t=time.time();L,R=W.walk4(o,emap,LN,fld=fld);H=None
    if hide:            # remembered places only, from the frames nearest in time and those most alike
        zz=float(V.TOP[hide][:787].mean());src=sorted(fr,key=lambda f:abs(f-hide))[:2]+[f for f in sorted(fr,key=lambda f:abs(V.TOP[f][:787].mean()-zz)) if abs(f-hide)>2][:3];S=[(a,np.array([[1.,0,0],[0,1,0]]),V.field(a,hide)) for a in src];H=[]
        for q in L:
            h=type("H",(),{})();h.at=q[6];x,_=W.predict_(h,S)
            if x is not None and q[1]>=5:H.append((q[0],q[1]/q[2],x))
    return a,L,R,H,time.time()-t
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor;C=[int(x) for x in sys.argv[1:]] or [0,1,2,4];p=B+f"lines_{OFFS}.pkl";LN=pickle.load(open(p,"rb")) if os.path.exists(p) else {};from tracer import judge
    Q=json.load(open(M+"lines.json"))["lines"];T={f:[__import__("tracer").rs(np.array(q["pts"],float)-[900,0]) for q in Q if q["frame"]==f] for f in CL}
    with ProcessPoolExecutor(8) as ex:
        LN.update(dict(ex.map(lin,[f for k,f in FR if k in C and f not in LN and os.path.exists(f"{B}maps/{f}.npy")])));pickle.dump(LN,open(p,"wb"));print("lines per frame, middle",np.median([len(v) for v in LN.values()]),flush=True)
        J=[(c,w,None) for c in C for w in("forward","backward")]+[(CL[f],"forward",f) for f in CL if CL[f] in C];f1=lambda r:2*r[0]*r[1]/(r[0]+r[1]+1e-9)
        for a,L,R,H,t in ex.map(go,J):
            c,w,h=a
            if h is None:
                pickle.dump((L,R),open(B+f"recon_{c}_{w}.pkl","wb"));tr={q[0] for q in L if q[1]/q[2]>=.4};print("clip %d %-8s lashes %d, seen in 40 %% of looks %d | seen per frame %.0f | %.0f s"%(c,w,len(L),len(tr),np.mean([len(v) for v in R.values()]),t),flush=True)
                for f in [f for f in CL if CL[f]==c]:
                    A=judge(T[f],LN[f]);D=judge(T[f],[g[0] for i,g in R[f].items()]);E=judge(T[f],[g[0] for i,g in R[f].items() if i in tr]);say=lambda n,r:"%s covered %.2f right %.2f both %.2f whole %.2f (%d)"%(n,r[0],r[1],f1(r),r[2],r[4]);print("   ",f,say("single frame",A),"|",say("memory",D),"|",say("memory, trusted",E),flush=True)
            else:
                P=[x for _,_,x in H];P4=[x for _,q,x in H if q>=.4];n=lambda x:np.c_[-np.gradient(x[:,1]),np.gradient(x[:,0])]/np.hypot(np.gradient(x[:,0]),np.gradient(x[:,1]))[:,None];b=judge(T[h],[x+8*n(x) for x in P4]);r=judge(T[h],P);s=judge(T[h],P4);print("   HIDDEN frame %d: remembered covered %.2f right %.2f both %.2f whole %.2f (%d) | trusted %.2f %.2f %.2f whole %.2f (%d) | 8 px beside %.2f %.2f"%(h,r[0],r[1],f1(r),r[2],r[4],s[0],s[1],f1(s),s[2],s[4],b[0],b[1]),flush=True)
    print("RECONDONE")
