import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from real_fix import *
L=json.load(open("../../lashview/lines_with_tracked.json"));D=pickle.load(open(T+"real_fix.pkl","rb"));K=22;nm=L["names"];col={"known":(255,190,90),"new":(60,235,255),"two":(40,140,255),"open":(168,168,168)}
C=[np.mean([np.mean([((D[t][f][k]-G[f][k])*nrm(G[f][k])).sum(1) for f in good[::12]],0) for t in(0,1)],0) for k in range(K)]
print("steady offset per lash, mean and largest px:"," ".join("%s %.1f/%.1f"%(nm[k],C[k].mean(),np.abs(C[k]).max()) for k in range(K)));dd=[np.abs(np.mean([((D[0][f][k]-D[1][f][k])*nrm(G[f][k])).sum(1) for f in good[::12]],0)).max() for k in range(K)];print("two halves disagree by up to px:"," ".join("%s %.1f"%(nm[k],dd[k]) for k in range(K)))
def own(x,E,lam=1.):
    o=[]
    for q,S in zip(x,prof(x,E)):
        v=np.linspace(-1,1,len(q));b=(-1e9,0,0);i=np.arange(len(q))
        for t in(-2,-1,0,1,2):
            for s in np.arange(-5,5.01,.5):z=S[i,np.clip(np.round((s+t*v+8)/.5).astype(int),0,32)].mean()-lam*(s*s+2*t*t);b=max(b,(z,s,t))
        o.append(q+(b[1]+b[2]*v)[:,None]*nrm(q))
    return o
if __name__=="__main__":
    out=[]
    for f in(51842,50631,good[60]):
        x=[np.array(l) for l in L["frames"][str(f)]];c=[np.interp(np.linspace(0,1,len(q)),np.linspace(0,1,len(C[k])),C[k]) for k,q in enumerate(x)];y=own([q+e[:,None]*nrm(q) for q,e in zip(x,c)],cv2.imread(T+f"m{f}.png",0).astype(np.float32));I=np.load(T+f"p{f}.npy") if os.path.exists(T+f"p{f}.npy") else None;P=np.concatenate(x);x0,y0=np.maximum(P.min(0)-25,0).astype(int);x1,y1=np.minimum(P.max(0)+25,[960,1080]).astype(int);a=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(I),cv2.COLOR_GRAY2BGR)[y0:y1,x0:x1],None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC);r=[a]
        for Z in(x,y):
            b=a.copy()
            for k,l in enumerate(Z):cv2.polylines(b,[((l-[x0,y0])*1.6).round().astype(np.int32)],False,col[L["kind"][k]],1,cv2.LINE_AA)
            r.append(b)
        r=np.hstack(r);out.append(cv2.resize(r,(2100,int(r.shape[0]*2100/r.shape[1])),interpolation=cv2.INTER_AREA))
    cv2.imwrite("nets/fix_show.png",np.vstack(out))
