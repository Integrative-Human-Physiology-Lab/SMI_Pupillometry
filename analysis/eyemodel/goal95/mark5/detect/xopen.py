# crossings in the wide-open new moments; same junction test and thresholds from the planted crossings (index > 0 paler in front, -.7..0 darker in front, < -.7 add up / see-through)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import xjunc as X
from xjunc import *
import layer
def ld(p):return np.log(cv2.GaussianBlur(np.minimum(cv2.medianBlur(cv2.imread(p,0)[:,:787],3),190).astype(np.float32),(0,0),1)+4)
def cands(g,n):
    dk=cv2.GaussianBlur(g,(0,0),8)-g;loc=(dk>=cv2.dilate(dk,np.ones((5,5)))-1e-6)&(cv2.dilate(n,np.ones((9,9)))>40)&(dk>.06);loc[:25]=loc[-25:]=False;loc[:,:25]=loc[:,-25:]=False;loc[760:]=False;o=[]
    for y,x in zip(*np.nonzero(loc)):
        r=junc(g,x,y)
        if r and all(np.hypot(x-q[0],y-q[1])>8 for q in o):o.append((x,y,*r))
    return o
def go(a):
    dd,name,fr,U,f0=a;i0=fr.index(f0);G_=[ld(f"{dd}/f/{f}.png") for f in fr];S=[]
    for i in sorted({i0,len(fr)//4,3*len(fr)//4}):
        for c in cands(G_[i],cv2.imread(f"{dd}/net/{fr[i]}.png",0)[:,:787]):
            p=np.array(c[:2])-U[i]
            if all(np.hypot(*(p-q[0]))>12 for q in S):S.append((p,c))
    out=[]
    for p,c in S:
        V=[]
        for i,g in enumerate(G_):
            u=p+U[i];b=None
            if not(35<u[0]<750 and 35<u[1]<1040):continue
            for dy in range(-10,11,2):
                for dx in range(-10,11,2):
                    r=junc(g,u[0]+dx,u[1]+dy)
                    if r is None:continue
                    e=[min(abs(r[k]-c[2+k]),180-abs(r[k]-c[2+k])) for k in(0,1)]
                    if max(e)<=30 and (b is None or r[4]<b[0][4]):b=(r,u[0]+dx,u[1]+dy)
            if b:V.append((fr[i],*b[0],*b[1:]))
        if len(V)>=8:out.append((dd,name,f0,tuple(p),V))
    return len(S),out
if __name__=="__main__":
    J=[]
    for dd,p in(("new","detect/newtest_data.pkl"),("new2","detect/newtest2_data.pkl")):
        for n,d in pickle.load(open(p,"rb")).items():
            if n[0]=="n":J.append((dd,n,d["fr"],d["U"]-d["U"][d["fr"].index(d["f0"])] if d["f0"] in d["fr"] else d["U"],d["f0"] if d["f0"] in d["fr"] else d["fr"][int(np.hypot(*d["U"].T).argmin())]))
    with Pool(3) as P:R=P.map(go,J,chunksize=1)
    A=[o for _,q in R for o in q];pickle.dump(A,open("detect/xopen.pkl","wb"));print(len(J),"moments,",sum(r[0] for r in R),"crossing candidates,",len(A),"seen in 8+ frames, moments with any:",len({(a[0],a[1]) for a in A}))
    q=[];kk=[]
    for a in A:
        j=X.judge(a[4])
        if min(abs(j[0][0]),abs(j[1][0]))>.08 and j[0][0]*j[1][0]>0:q.append([z[2]/abs(z[0]) for z in j]);kk.append(a)
    q=np.array(q);lab=lambda v:np.where(v<-.7,2,np.where(v<0,0,1));print("the two lines different enough in brightness:",len(q))
    if len(q)>4:
        a,b=lab(q[:,0]),lab(q[:,1]);rng=np.random.default_rng(0);ch=np.mean([(a==rng.permutation(b)).mean() for _ in range(300)]);print("two frame sets: corr %.2f, same answer %.0f%% (chance %.0f%%)"%(np.corrcoef(q.clip(-3,3).T)[0,1],100*(a==b).mean(),100*ch));print("agreed answers: darker in front %d, paler in front %d, add up %d"%tuple(((a==b)&(a==k)).sum() for k in(0,1,2)));NM=["dark front","pale front","add up"];T=[]
        for k,(s,z) in enumerate(zip(kk,q)):
            if a[k]!=b[k] or len(T)>=24:continue
            v=s[4][len(s[4])//2];g=cv2.imread(f"{s[0]}/f/{v[0]}.png",0)[:,:787];x,y=int(v[7]),int(v[8]);c=g[max(0,y-32):y+33,max(0,x-32):x+33];c=cv2.resize(cv2.normalize(c,None,0,255,32),(260,260),interpolation=2);c=cv2.cvtColor(c,8);cv2.putText(c,"%s %s"%(s[1][4:],NM[a[k]]),(4,18),0,.5,(80,255,255),1,16);T.append(c)
        while len(T)%6:T.append(np.zeros((260,260,3),np.uint8))
        cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]))
