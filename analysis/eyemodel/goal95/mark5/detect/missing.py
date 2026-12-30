# Missing lashes: every dark line of the line graph (wide box) that no tracked lash covers, chained into long smooth lines, then followed through all frames of its block and into the other blocks with the measured lash motion.
# Kept only if it stays darker than its surroundings in the single frames (also in frames that were NOT in the average) and beats the same line moved sideways. -> detect/missing.json
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from hairs import *
import linegraph as G,warnings;warnings.filterwarnings("ignore")
G.BOX={"42617":(290,400,775,760),"42623":(290,290,775,690),"42648":(330,500,775,830)}
HR=json.load(open("detect/hairs.json"));L5J=json.load(open("detect/lash5.json"));ln=lambda q:np.hypot(*np.diff(q,axis=0).T).sum()
def chains(S):                       # join pieces at branch points when the direction goes on (< 35 deg); each piece may be used by several chains
    U=[(s["p"],s["n"]) for s in S if s["L"]>=10];O=[]
    def d(p,end):
        k=min(8,len(p)-1);v=p[-1]-p[-1-k] if end else p[k]-p[0];return v/(np.hypot(*v)+1e-6)
    def grow(q,n,used):
        nx=[(p,m,i) for i,(p,m) in enumerate(U) if i not in used and n and n in m]
        go=False
        for p,m,i in nx:
            if m[0]!=n:p,m=p[::-1],m[::-1]
            if d(q,1)@d(p,0)>np.cos(np.radians(35)) and ln(q)<400:go=True;grow(np.vstack([q,p[1:]]),m[1],used|{i})
        if not go:O.append((q,used))
    for i,(p,m) in enumerate(U):grow(p,m[1],{i});grow(p[::-1],m[0],{i})
    O=[(smooth(q if q[0,1]<q[-1,1] else q[::-1],3),u) for q,u in O if ln(q)>=45];O.sort(key=lambda t:-ln(t[0]));K=[]
    for q,u in O:
        if not any(u<=w for _,w in K):K.append((q,u))
    return [q for q,_ in K]
near=lambda a,b:np.hypot(*(a[:,None]-b[None]).transpose(2,0,1)).min(1)
def carry(ref,f):
    MM=AVG[ref][1]
    if f in MM:return lambda q,M=MM[f]:ap(M,q)
    j=min(MM,key=lambda x:abs(int(x)-int(f)));u=aff(car[j],car[f]);return lambda q,M=MM[j],u=u:u(ap(M,q))
def score(ref,q):                    # per frame: contrast of the line minus the best of the same line moved 9..18 px sideways
    R={}
    for f in map(str,FRM[ref]):
        p=carry(ref,f)(q);ok=(p[:,0]>12)&(p[:,0]<770);p=p[ok]
        if len(p)<10:continue
        g=GF[f];t=np.gradient(p,axis=0);n=np.c_[-t[:,1],t[:,0]]/(np.hypot(*t.T)[:,None]+1e-6)
        s=max(con(g,p+n*e).mean() for e in(-2,-1,0,1,2));c=[max(con(g,p+n*(o+e)).mean() for e in(-2,-1,0,1,2)) for o in(-18,-14,-10,10,14,18)];R[f]=(s,float(np.mean(c)))
    return R
GF={str(f):cv2.GaussianBlur(np.minimum(cv2.imread(f"f/{f}.png",0),150).astype(np.float32),(0,0),1.2) for r in FRM for f in FRM[r]}
if __name__=="__main__":
    C={}
    for ref in G.BOX:
        S,_,_,_=G.graph(ref);tr=np.vstack([np.array(q)-[900,0] for v in HR[ref].values() for q in v]+([np.array(L5J[ref])-[900,0]] if ref in L5J else [])+[rs(q,40) for q in car[ref]]);x0,y0,x1,y1=G.BOX[ref];L=[]
        for q in chains(S):
            fr=near(q,tr)>6
            if fr.mean()<.6 or fr.sum()*2<40:continue
            if AVG[ref][0][np.clip(q[:,1].astype(int),0,1079),q[:,0].astype(int)].mean()>135:continue    # skin glare
            R=score(ref,q);a=np.array(list(R.values()));new=[f for f in R if f not in AVG[ref][1]]
            if len(a)<3:continue
            L.append(dict(p=q,len=ln(q),own=float(a[:,0].mean()),side=float(a[:,1].mean()),win=float((a[:,0]>a[:,1]+.5).mean()),new=float(np.mean([R[f][0]-R[f][1] for f in new])) if new else np.nan,n=len(a)))
        keep=[];
        for l in sorted(L,key=lambda l:-l["len"]*max(l["own"]-l["side"],0)):
            if all((near(l["p"],k["p"])<5).mean()<.6 for k in keep):keep.append(l)
        C[ref]=keep;print("block",int(ref)-42608,"uncovered lines:",len(L),"different:",len(keep))
    # across blocks: does the same line come back where the lash motion puts it?
    rf=list(C)
    for a in rf:
        for l in C[a]:
            l["x"]={}
            for b in rf:
                if b==a:continue
                q=aff(car[a],car[b])(l["p"]);bst=(0,None)
                for j,k in enumerate(C[b]):
                    for dx in range(-14,15,4):
                        for dy in range(-14,15,4):
                            v=(near(q+[dx,dy],k["p"])<5).mean()
                            if v>bst[0]:bst=(v,j)
                l["x"][b]=(round(float(bst[0]),2),bst[1])
    W=[];O={}
    for ref in rf:
        x0,y0,x1,y1=G.BOX[ref];z=2.6;A=AVG[ref][0];g=cv2.createCLAHE(3,(8,8)).apply(np.clip(A,0,170).astype(np.uint8))[y0:y1,x0:x1];r=cv2.resize(cv2.cvtColor(g,8),None,fx=z,fy=z,interpolation=2);d=r.copy();O[ref]=[]
        for v in HR[ref].values():cv2.polylines(d,[((np.array(v[1])-[900+x0,y0])*z).astype(np.int32)],False,(190,190,190),1,16)
        print("\nframe",int(ref)-42608)
        for i,l in enumerate(C[ref]):
            good=l["own"]-l["side"]>1.5 and l["win"]>=.7 and l["new"]>0
            print(" %2d %s %3d px | dark %.1f%% beside %.1f%% | wins %d%% of %d | frames not in average %+.1f | other blocks %s | %s->%s"%(i,"KEEP" if good else "    ",l["len"],l["own"],l["side"],100*l["win"],l["n"],l["new"],{int(k)-42608:v for k,v in l["x"].items()},l["p"][0].round().astype(int).tolist(),l["p"][-1].round().astype(int).tolist()))
            O[ref].append(dict(p=l["p"].round(1).tolist(),keep=bool(good),**{k:l[k] for k in("own","side","win","new")},x=l["x"]))
            if good:q=(l["p"]-[x0,y0])*z;cv2.polylines(d,[q.astype(np.int32)],False,(0,200,255),2,16);m=q[len(q)//3];cv2.putText(d,str(i),(int(m[0])+5,int(m[1])),0,.7,(0,0,0),4,16);cv2.putText(d,str(i),(int(m[0])+5,int(m[1])),0,.7,(80,255,80),2,16)
        cv2.imwrite(f"nets/missing_{int(ref)-42608}.png",np.hstack([r,d]));W.append(np.hstack([r,d]))
    json.dump(O,open("detect/missing.json","w"));w=max(x.shape[1] for x in W);cv2.imwrite("nets/chk.png",np.vstack([np.pad(x,((0,0),(0,w-x.shape[1]),(0,0))) for x in W]))
