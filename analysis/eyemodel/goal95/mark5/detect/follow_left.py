# Follow the clump left of K frame by frame, 9 -> 15 and back, by matching the PICTURE of the clump (patch, not single lines: neighbours ~15 px apart alias), and see which lash lands on which.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
import json,numpy as np,cv2
M=json.load(open("detect/missing.json"));IM={f:cv2.imread(f"f/{f}.png",0).astype(np.float32).clip(0,150) for f in range(42612,42627)}
hp=lambda g:cv2.GaussianBlur(g,(0,0),1.2)-cv2.GaussianBlur(g,(0,0),12)
HP={f:hp(g) for f,g in IM.items()}
near=lambda a,b:np.hypot(*(a[:,None]-b[None]).transpose(2,0,1)).min(1)
def step(a,b,c,w):          # best shifts of the patch round c from frame a to b; returns the peaks (several possibilities)
    x,y=c;X0,X1=int(max(x-w[0],2)),int(min(x+w[0],770));Y0,Y1=int(y-w[1]),int(y+w[1]);T=HP[a][Y0:Y1,X0:X1];rx,ry=34,60
    A=cv2.copyMakeBorder(HP[b],ry,ry,rx,rx,cv2.BORDER_REFLECT)[Y0:Y1+2*ry,X0:X1+2*rx];r=cv2.matchTemplate(A,T,cv2.TM_CCOEFF_NORMED);o=[]
    for _ in range(3):
        j=np.unravel_index(r.argmax(),r.shape);o.append((float(r[j]),j[1]-rx,j[0]-ry));cv2.circle(r,(int(j[1]),int(j[0])),7,-1.,-1)
    return o
def beam(F,c,w,n=12):       # keep many possible paths, pick the best total
    P=[(0.,[np.array(c,float)],[])]
    for a,b in zip(F[:-1],F[1:]):
        Q=[]
        for s,p,v in P:
            for r,dx,dy in step(a,b,p[-1],w):Q.append((s+np.log(max(r,.01)),p+[p[-1]+[dx,dy]],v+[r]))
        Q.sort(key=lambda t:-t[0]);P=[]
        for q in Q:
            if all(np.hypot(*(q[1][-1]-p[1][-1]))>4 for p in P):P.append(q)
            if len(P)>=n:break
    return P
if __name__=="__main__":
    L9=[np.array(l["p"]) for l in M["42617"]];L15=[np.array(l["p"]) for l in M["42623"]];F=list(range(42617,42624))
    for name,w in(("small patch",(38,42)),("larger patch",(55,55))):
        c=np.vstack([L9[2],L9[12]]).mean(0);P=beam(F,c,w);print("\n"+name,"forward from",c.round())
        for s,p,v in P[:3]:
            d=p[-1]-c;bk=beam(F[::-1],p[-1],w)[0][1][-1];print("  total shift",d.round(),"| match per step"," ".join("%.2f"%r for r in v),"| score %.2f"%s,"| back again misses by %.0f px"%np.hypot(*(bk-c)))
            print("     9's line -> 15's line (part within 5 px):"," ; ".join("%d -> %s"%(i,", ".join("%d %.0f%%"%(j,100*(near(L9[i]+d,q)<5).mean()) for j,q in enumerate(L15) if (near(L9[i]+d,q)<5).mean()>.35) or "none") for i in(12,2,3,9,4)))
    c=(330,455)
    P=beam(F,(600,560),(60,50));print("\ncheck on K itself: tool says",(P[0][1][-1]-[600,560]).round());HR=json.load(open("detect/hairs.json"));print("  known, lashes b c 18 at half length:",[(np.array(HR["42623"][h][0])[len(HR["42623"][h][0])//2]-np.array(HR["42617"][h][0])[len(HR["42617"][h][0])//2]).round().tolist() for h in "BCD"])

