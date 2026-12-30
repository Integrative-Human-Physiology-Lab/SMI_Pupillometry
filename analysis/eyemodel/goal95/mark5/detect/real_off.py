# how far are the lines from the lashes really seen in each frame? lash map (17 still views) searched +-8 px across each 24-px piece; offset where the map is highest, only pieces with a clear peak. control = the same lines pushed 20 px along the band (falls on other lashes or nothing)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from track_write import *
OO=np.arange(-8,8.01,.5)
def off(x,E,push=0.):
    o=[]
    for i,q in enumerate(x):
        q=q+[push,0];n=nrm(q);S=mc(E,[q[:,1,None]+OO*n[:,1:],q[:,0,None]+OO*n[:,:1]],order=1,mode="constant");st=max(1,int(round(24/max(np.median(np.hypot(*np.diff(q,axis=0).T)),.1))))
        for a in range(0,max(1,len(q)-st//2),st):
            s=S[a:a+st].mean(0);k=s.argmax();h=s.max()-np.median(s);o.append((i,a//st,OO[k],h,s[16]))
    return o
def job(a):f,x=a;E=cv2.imread(T+f"m{f}.png",0).astype(np.float32);return f,off(x,E),off(x,E,20.),off(x,E,-20.)
if __name__=="__main__":
    d=pickle.load(open(T+"find.pkl","rb"));t=pickle.load(open(T+"tracked.pkl","rb"));A={f:x for f,c,x,s,_ in d["rest"] if c>=.4 and s<2};B={f:x for f,x in t["out"].items() if f not in A}
    # where both ways gave an answer: do they agree?
    bo=[np.median(dist(t["out"][f],A[f])) for f in A if f in t["out"]];print("search",len(A),"chains only",len(B),"| both: n",len(bo),"apart median %.2f px, within 2 px %.2f"%(np.median(bo),np.mean(np.array(bo)<2)))
    with ProcessPoolExecutor(12) as ex:R={n:list(ex.map(job,D.items(),chunksize=8)) for n,D in(("good frames",G),("search",A),("chains",B))}
    pickle.dump(R,open(T+"real_off.pkl","wb"))
    for n,r in R.items():
        z=[np.array([p for q in r for p in q[k]]) for k in(1,2,3)];c=np.concatenate(z[1:]);g=z[0][z[0][:,3]>40];h=c[c[:,3]>40]
        print("%-12s frames %d | piece has a clear lash within 8 px: %.2f (pushed %.2f) | distance to it: median %.2f px, under 1 px %.2f, under 2 px %.2f (pushed: %.2f, %.2f, %.2f)"%(n,len(r),(z[0][:,3]>40).mean(),(c[:,3]>40).mean(),np.median(abs(g[:,2])),(abs(g[:,2])<1).mean(),(abs(g[:,2])<2).mean(),np.median(abs(h[:,2])),(abs(h[:,2])<1).mean(),(abs(h[:,2])<2).mean()))
    print("OFFDONE")
