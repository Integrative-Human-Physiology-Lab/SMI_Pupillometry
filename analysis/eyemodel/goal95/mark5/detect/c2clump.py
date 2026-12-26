# Valentin's clump setting in clip 2 (live), drawn on several frames; and how well it lands on dark pixels compared with moved copies
import warnings;warnings.filterwarnings("ignore")
from c2cast import *
GL2=[8,7,11,17,14,2,16,6,1,4,5,15,23,26];K0=[t for t in json.load(open("lines.json"))["lines"] if t["view"]=="clip2" and t["line"] in GL2];al=np.concatenate([np.array(t["pts"]) for t in K0])-[900,0];lo,hi=al.min(0),al.max(0)
st=json.load(open("saved/live_clip2_42615_valentin.json"))["cast"]
def gh(uv,c):return np.maximum(c["top"]+(c["bottom"]-c["top"])*uv[:,1]+4*uv[:,1]*(1-uv[:,1])*c["bulge"]+(uv[:,0]-.5)*c["tilt"],0)
def clump(f):return [(car(p,f),(p-lo)/(hi-lo)) for p in (np.array(t["pts"])-[900,0] for t in K0)]
def shadow(f,c):return [castH(P,gh(uv,c),c["up"],c["lamp"]) for P,uv in clump(f)]
if __name__=="__main__":
    print({k:st[k] for k in("top","bottom","bulge","tilt","up","lamp")});R=[]
    for f in(42615,42620,42625):
        a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);z=2;X=(200,360 if f<42620 else 330,720,760);u=cv2.resize(a[X[1]:X[1]+400,X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy();k=lambda p:((np.asarray(p)-X[:2]+.5)*z).astype(np.int32)
        for P,_ in clump(f):cv2.polylines(e,[k(P)],0,(60,216,255),1,16)
        for s in shadow(f,st):
            s=s[np.isfinite(s).all(1)]
            if len(s)>1:cv2.polylines(e,[k(s)],0,(230,240,95),1,16)
        cv2.putText(u,"%d (frame %d)"%(f,f-42608),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([u,e]))
    cv2.imwrite("nets/chk.png",np.vstack(R))
