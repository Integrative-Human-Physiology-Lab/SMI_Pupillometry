import warnings;warnings.filterwarnings("ignore")
from c2lamp_core import *
from c2move_core import flat
bx=(425,515,590,650);T=np.mean([flat(f) for f in(42622,42623,42624)],0)[bx[1]:bx[3],bx[0]:bx[2]]
def sh(f,r=100):
    a,b=bx[0]-40,bx[1]-r;R=cv2.matchTemplate(flat(f)[b:bx[3]+r,a:bx[2]+40],T,cv2.TM_CCOEFF_NORMED);_,m,_,p=cv2.minMaxLoc(R);return np.array([p[0]-40,p[1]-r]),round(m,2)
B0=sh(42625)[0];FR=[42620,42621,42622,42623];D={f:(sh(f)[0]-B0,sh(f)[1]) for f in FR};print("measured move of the lines from frame 17:",{f-42608:(d.tolist(),m) for f,(d,m) in D.items()})
src={(t["n"] if t["n"]!="?" else "?%d"%t["line"]):np.array(t["pts"])-[900,0] for t in json.load(open("lines.json"))["lines"] if t["view"]=="clip2"}
def Pn(l,f):p=rs(car(src[l],f),16);return p if p[0,1]<=p[-1,1] else p[::-1]
print("lash move from frame 17:",{f-42608:(Pn("18",f)-Pn("18",42625)).mean(0).round().tolist() for f in FR})
for u in(10,15,20,25,30,40):
    for n in NM:
        o=[]
        for l in src:
            P=Pn(l,42625)
            if np.hypot(*np.diff(P,axis=0).T).sum()<30:continue
            r=DE(lambda q:cost(LN[n],P,q,u,"near")+.05*abs(q[2]),[(0,8),(0,10),(-2,2)],maxiter=25,popsize=7,seed=0,polish=False)
            if r.fun>6:continue
            e=[cost(LN[n]+D[f][0],Pn(l,f),r.x,u,"near") for f in FR];o.append((round(float(np.mean(e)),1),l,round(float(r.fun),1),[round(float(v),1) for v in e]))
        print("lamp +%d"%u,n,"fit / unseen:",[(l,a,b) for b,l,a,e in sorted(o)[:4]],flush=True)
