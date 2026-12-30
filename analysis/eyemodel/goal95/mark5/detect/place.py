# Put K strands, K hairs and trident on the lined-up averages (Valentin's line-up trick), then carry them back to every frame of the block with the measured motion.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from blocks import *
import all_frames as AF
def ap(M,q):return q@M[:,:2].T+M[:,2]
def comp(A,B):return A[:,:2]@B[:,:2],A[:,:2]@B[:,2]+A[:,2]
def placed(ref,key,q,mx,two=True):
    AF.GG[key]=cv2.GaussianBlur(AVG[ref][0],(0,0),.8);z,a,b=snap(key,q,mx,.12)
    if two and a>2:
        w=centre_on(AF.GG[key],z)
        if np.hypot(*(rs(w,30)-rs(z,30)).T).max()<5:z=w
    C,_=cmap(key,rs(z,24));return z,float(np.clip(C[:,10],-6,20).mean()),b
def centre_on(g,p):
    import lash5
    D=np.arange(-6,6.1,.5);q=rs(p,max(int(np.hypot(*np.diff(p,axis=0).T).sum()/3),12));v,n=prof(g,q,D);v=cv2.GaussianBlur(v.astype(np.float32),(1,7),0);a=v[:,:3].mean(1)[:,None];b=v[:,-3:].mean(1)[:,None];v=v-(a+(b-a)*(D+6)/12);w=np.clip(-v,0,None)*np.exp(-(D/3.5)**2)[None];o=(w*D).sum(1)/(w.sum(1)+1e-6);k=min(11,len(o)//2*2-1);return q+lash5.sg(o,k,2)[:,None]*n
AVG={}
for r_ in BL:
    z=np.load(f"detect/avg_{r_}.npz",allow_pickle=True);AVG[r_]=(z["A"],{str(f):m for f,m in zip(z["F"],z["M"])})
def start(ref):       # K hairs and trident as first guess in the block's reference frame
    if ref=="42648":
        h={q["n"]:c(q["p"]) for q in R[ref]["long"]};return dict(h66=h[66],h65=h[65],h67=h[67],**{k:np.vstack([T["42648"][k],rs(T["42648"][k+"d"],16)[2:]]) for k in("18","?","19")})
    m=aff(car["42619"],car["42620"]);n=aff(car["42620"],car[ref]);h66=c(next(q["p"] for q in R[ref]["long"] if q["n"]==66));return dict(h66=h66,**{k:n(m(T["42619"][k])) for k in("18","?","19")})
if __name__=="__main__":
    OUT=json.load(open("detect/strands_all.json"));W=[]
    for ref in("42623","42648"):
        A,MM=AVG[ref];L={};Q={}
        for i,p in enumerate(car[ref]):
            if i==7 and ref in L5:L["s7"]=c(L5[ref]);Q["s7"]=9.;continue
            L[f"s{i}"],Q[f"s{i}"],b=placed(ref,"avg"+ref,p,5)
        for k,p in start(ref).items():L[k],Q[k],b=placed(ref,"avg"+ref,p,9 if ref=="42623" else 5)
        if ref=="42623":      # upper "?" = the steep hair under Lash 5, seen on the average (the lid turned, so the carried guess was 10 px off)
            y=int(np.mean([q[:,1].mean() for q in car[ref]]));w=np.array([(440,352),(470,425),(497,490),(520,545)])/2.6+[390,y-135];low=L["?"];j=np.hypot(*(low-w[-1]).T).argmin();u=centre_on(AF.GG["avg"+ref],rs(w,24));L["?"]=np.vstack([u,low[min(j+6,len(low)-2):]]);C,_=cmap("avg"+ref,rs(u,20));Q["?"]=float(C[:,10].mean())
        print(int(ref)-42608,{k:round(v,1) for k,v in Q.items()})
        for f in {"42623":[str(x) for x in range(42620,42627)],"42648":[str(x) for x in range(42636,42651)]}[ref]:
            if f in MM:g=lambda q,M=MM[f]:ap(M,q)
            else:
                j=min(MM,key=lambda x:abs(int(x)-int(f)));u=aff(car[j],car[f]);g=lambda q,M=MM[j],u=u:u(ap(M,q))
            OUT[f]=dict(g=[(rs(c(L5[f]) if i==7 and f in L5 else g(L[f"s{i}"]),20)+[900,0]).round(1).tolist() for i in range(14)],q=[round(Q[f"s{i}"],1) for i in range(14)],T={k:(rs(g(L[k]),40)+[900,0]).round(1).tolist() for k in("18","?","19")},H={k:(rs(g(L[k]),40)+[900,0]).round(1).tolist() for k in("h65","h66","h67") if k in L},qT={k:round(Q[k],1) for k in("18","?","19")})
        y=int(np.mean([q[:,1].mean() for q in car[ref]]));x0,y0,x1,y1=390,y-135,787,y+190;a=cv2.createCLAHE(4,(8,8)).apply((np.clip(A,0,170)/170*255).astype(np.uint8))[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(a,8),None,fx=2.6,fy=2.6,interpolation=2);d=a.copy()
        for k,q in L.items():
            col=(217,122,255) if k in("18","?","19") else (120,255,120) if k[0]=="h" else (80,225,255) if Q[k]>=1.5 else (70,120,170);z=(q-[x0,y0])*2.6;cv2.polylines(d,[(z*16).astype(int)],False,col,1,16,4);m=z[len(z)//2];cv2.putText(d,str(int(k[1:])+1) if k[0]=="s" else k,(int(m[0])+3,int(m[1])),0,.5,col,1,16)
        W.append(np.hstack([a,d]))
    json.dump(OUT,open("detect/strands_all.json","w"));cv2.imwrite("nets/chk.png",np.vstack(W))
