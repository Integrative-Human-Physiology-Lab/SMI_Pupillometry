# clip 5: K and the trident are two things (Valentin, 2026-12-28). (1) do they move apart in the blink? (2) trident shadow with Valentin's own K settings (fit_clumpA_42718)
import sys,json,pickle;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,clipset as Q,lash_all as L
GE=json.load(open("_test/geom.json"))
B=pickle.load(open("detect/clipset2.pkl","rb"));b=[v for k,v in B.items() if k[0]==4][0];H=b["H"];V=lambda i,n:min(H[i]["all"],key=lambda a:abs(len(a)-n))
K={"K%d"%i:min(H[i]["all"],key=lambda a:abs(len(a)-n)) for i,n in((5,171),(7,149),(10,145),(14,118),(19,130))};K["tail"]=V(34,32);T={"18":V(18,176),"?":V(0,259)[60:],"19":V(28,129)}
def cast(P,h,up,lamp,c=4):      # port of the page's cast(): P raw px, h mm per point
    g=GE;T_=np.array(g["T"][c],float);l=np.array(g["L"][lamp],float)+[0,up,0];pos,fw,rt,upv=(np.array(g[k],float) for k in("pos","fwd","rt","up"));W,Hh,F,R=g["W"],g["H"],g["F"],g["R"];U=lambda v:v/np.linalg.norm(v)
    def hit(o,d,r):c_=o-T_;q=c_@d;z=q*q-c_@c_+r*r;return -q-np.sqrt(z) if z>0 else np.nan
    o=[]
    for p,e in zip(P,h):
        sx=W-1-(p[0]-235);sy=Hh-p[1];d=U(fw+rt*(sx-W/2)/F+upv*(sy-Hh/2)/F);X=pos+d*hit(pos,d,R+e);r=U(X-l);Y=l+r*hit(l,r,R);c_=Y-pos;z=c_@fw;o.append([W-1-(W/2+F*(c_@rt)/z)+235,Hh-(Hh/2+F*(c_@upv)/z)])
    return np.array(o)
S=dict(h0=.8,h1=8.,hm=-2.5,ht=-3.1,up=-1,lamp="near")
hgt=lambda u:np.maximum(0,S["h0"]+(S["h1"]-S["h0"])*u[:,1]+4*u[:,1]*(1-u[:,1])*S["hm"]+(u[:,0]-.5)*S["ht"])
def box(P):A=np.vstack(list(P));a=A.min(0);r=A.max(0)-a;return lambda p:(p-a)/r
if __name__=="__main__":
    J=json.load(open("marks.json"))["fit_clumpA_42718"];print("saved K shadow lines",len(J["lines"]),"first point",J["lines"][0][0])
    # (1) best small shift of each group in every frame, on that frame alone
    def ev(f):
        g=L.rd(f"f/{f}.png");m=(g<150)&(L.y_>250);n=lambda a:L.nrm(L.ridge(a.astype(np.float32)),m);return cv2.GaussianBlur((n(np.minimum(g,150))+n(150-L.rd(f"v/lashnet2/{f}.png")*150/255)+n(150-L.rd(f"v/ucs/{f}.png")*150/255))/3*m,(0,0),1.5).astype(np.float32)
    def best(E,P,r=16):
        P=np.vstack(P);s=np.arange(-r,r+1,2);o=[(cv2.remap(E,(P[None,:,0]+dx).astype(np.float32),(P[None,:,1]+dy).astype(np.float32),1)[0].mean(),dx,dy) for dx in s for dy in s];m=max(o);z=[q for q in o if q[1]==0==q[2]][0][0];return m,z
    R=[]
    for f in b["frames"]:
        E=ev(f);k=best(E,[Q.back(q[:int(len(q)*.75)],f) for n,q in K.items() if n!="tail"]);t=best(E,[Q.back(q,f) for q in T.values()]);y=Q.back(np.array([[500.,560]]),f)[0,1];R.append((f-42699,y,k[0][1],k[0][2],t[0][1],t[0][2],k[0][0],t[0][0]))
    R=np.array(R);print("frame, lid y, K own shift, trident own shift, scores");[print("%2d %4.0f | K %+3d %+3d | T %+3d %+3d | apart %4.1f | %.2f %.2f"%(*r[:6],np.hypot(r[2]-r[4],r[3]-r[5]),*r[6:])) for r in R]
