# frame 31: three evidence maps (lash network, curve network, dark-line filter). Score trident placement A and B in each, over frames 30-39; then the WHOLE traced pattern slid across the hairs
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from tridfit import *
def emap(n,k):
    if k=="dark":R=ridge(n)
    else:
        v=cv2.imread("v/%s/%d.png"%(k,42608+n),0).astype(np.float32)/255;R=np.zeros((1080,1920),np.float32);R[:,900:900+v.shape[1]]=v[:,:min(v.shape[1],1020)];R=cv2.GaussianBlur(R,(0,0),1.5)
    w=R[560:800,1400:1685];return (R-w.mean())/(w.std()+1e-6)
K3=("lashnet","ucs","dark");U=json.load(open("detect/tridfit31.json"));E={k:emap(31,k) for k in K3}
for nm,z in(("A",U[0][1]),("B",U[1][1])):print(nm,{k:{l:round(float(at(E[k],q).mean()),2) for l,q in mv(np.array(z)).items()} for k in K3})
TR=[q for q in json.load(open("lines.json"))["lines"] if q["view"]=="clip2"];C0={k:rs(v[3]) for k,v in ((q[0],q) for q in o["42639"]["l"])}
# carry: affine from frame 8 to 31 measured on the five lines the page carried
P=np.vstack([rs(q["pts"]) for q in TR if q["line"] in C0]);Q=np.vstack([C0[q["line"]] for q in TR if q["line"] in C0]);M=np.linalg.lstsq(np.c_[P,np.ones(len(P))],Q,rcond=None)[0];print("carry residual",np.abs(np.c_[P,np.ones(len(P))]@M-Q).max().round(2))
A_={q["line"]:np.c_[rs(q["pts"]),np.ones(25)]@M for q in TR};nm8=[k for k in A_ if k not in(27,20,5,3)]
def slide(maps,L,rng=range(-45,46,3)):
    c=np.vstack(L).mean(0);out=[]
    for d in rng:
        def f(z):
            G=np.eye(2)+np.reshape(z[2:6],(2,2))/10;return np.concatenate([1.5-sum(at(R,(q-c)@G.T+c+z[:2]) for R in maps)/len(maps)/2 for q in L]+[.6*np.sqrt(len(L))*z[2:6],[.25*np.sqrt(len(L))*max(0,np.hypot(*(z[:2]-d*np.array([.78,-.62])))-5)]])
        z=LS(f,[*(d*np.array([.78,-.62])),0,0,0,0],diff_step=1e-2,x_scale=[5,5,.3,.3,.3,.3]).x;G=np.eye(2)+np.reshape(z[2:6],(2,2))/10
        out.append((float(np.mean([at(R,(q-c)@G.T+c+z[:2]).mean() for R in maps for q in L])),d,z,G,c))
    return out
if __name__=="__main__":
    T=[k for k in nm8 if k in(12,18,19)];ALL=[A_[k] for k in nm8];tm=np.vstack([A_[k] for k in T]).mean(0);keep={}
    for lab,ks in(("trident only",T),("whole pattern (%d lines)"%len(nm8),nm8),("pattern without the trident",[k for k in nm8 if k not in T])):
        for mk,ms in [(k,[E[k]]) for k in K3]+[("all three",list(E.values()))]:
            S=slide(ms,[A_[k] for k in ks]);S.sort(key=lambda t:-t[0]);B=[]
            for v,d,z,G,c in S:
                w=(tm-c)@G.T+c+z[:2]-tm
                if all(np.hypot(*(w-x[1]))>6 for x in B):B.append((v,w))
            print("%-30s %-9s"%(lab,mk),["%.2f @ trident moves %s"%(v,w.round(0).tolist()) for v,w in B[:3]])
            if mk=="all three":keep[lab]=[S[0][2].tolist(),S[0][4].tolist()]
    for n,z in(("A",U[0][1]),("B",U[1][1])):print(n,"moves trident by",(np.vstack(list(mv(np.array(z)).values())).mean(0)-c).round(0).tolist() if False else np.array(z)[:2].round(0).tolist())
    T3=[];g=[cv2.createCLAHE(3,(4,4)).apply(np.minimum(I[30],190))]+[cv2.convertScaleAbs(cv2.GaussianBlur(np.clip(E[k],0,4),(0,0),.5),alpha=62) for k in K3]
    for a,t in zip(g,("raw","lash network","curve network","dark lines")):
        a=cv2.cvtColor(cv2.resize(a[540:800,1390:1690],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC),8)
        for z,cc in((U[0][1],(120,255,120)),(U[1][1],(255,120,255))):
            for q in mv(np.array(z)).values():cv2.polylines(a,[((q-[1390,540])*3).astype(int)],False,cc,1,cv2.LINE_AA)
        cv2.putText(a,"frame 31 "+t+"  green A, pink B",(8,26),0,.75,(80,255,255),2);T3.append(a)
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T3[:2]),np.hstack(T3[2:])]))
